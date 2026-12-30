"""阶段十五-B：多任务 MLP 扩容与 5 分钟衍生品时序验证（docs/PHASE15B_MLP_SCALE_AND_5M_SPEC.md）。

覆盖：
一、前置改造：动态输入宽度（28 / 34 / 48 维，参数量闭式 = 实际可训练张量元素总数 = 规格书登记值）、拟合段整列缺失的附加列对全部行
   固定填 0.0 并单列登记、同口径训练曲线（eval 模式）不改任何训练数值、GPU 常驻实现与阶段十四的 eager 实现预测逐位相同；
二、流水线：辅助标签跨种子只算一次（与逐种子重算逐位相同）、按折完成标记按输入指纹命中 / 作废、旧配置的汇总与快照结构不变；
三、第一批四份配置只登记它们的差别，冒烟跑通并在汇总里带曲线与告警；
四、5 分钟 288 槽时间网格：导出的去重 / 整点 / 不跨缺口差分 / 小时屏蔽规则、封存断言、窗口严格是 [t − 24h, t)、窗口首槽屏蔽、
   扰动未来零变化、同小时交换 S1 逐位不变而 S2 变化、折内标准化只看拟合段；
五、双分支因果 TCN：参数量闭式 = 实际张量元素总数且落在锁定区间、整窗全屏蔽硬置零、CPU 上确定性训练、梯度累积；工程提速（研发团队
   2026-12-17）：CUDA 上 bf16 autocast + cudnn.benchmark + 非确定性算法 + 逐微批 pin_memory 送设备且进程级开关用完即恢复、S0 与整批
   空窗短路分钟分支、拟合段曲线只在最优权重上算一次；
   第二批三份配置只登记差别（含执行口径与同口径曲线开关）并冒烟跑通（横向对比见 compare_phase15b 的用例）；
六、横向对比的封口模式（研发团队 2026-12-17 裁定第二批暂缓）：没有入库汇总的第二批不进任何表、不判定、涉及的对照不补算，
   已落盘部分的对照与判定和第二批落全时逐位相同，部分落盘只判已落盘的场次。
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
from landed_paths import write_rule_source
import yaml

import test_phase10_ai_r15 as T10
import test_phase13a_ai_upgrade as T13
import test_phase14_g2 as T14
import test_phase9_indep_ai as T9
from src.config import DEV_SEALED_FROM, REPO_ROOT, load_config
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p9 as cp
from src.indep_ai import dataset as ds
from src.indep_ai import grid_5m as g5
from src.indep_ai import models_mlp as mlp
from src.indep_ai import models_tcn_dual as dual
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.joint import data_ext_adapter as ax

try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:  # 没装 indep_ai extra 时与 CUDA 相关的用例跳过
    torch = None
    CUDA_AVAILABLE = False

needs_torch = pytest.mark.skipif(torch is None, reason="没有安装 torch（可选依赖组 indep_ai）：用到张量的用例跳过")

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
quiet, flat_config = T10.quiet, T10.flat_config
TABLES_WELL_FORMED = T13.tables_are_well_formed

# 规格书 2 的登记值：(输入宽度, hidden1, hidden2) → 多任务 MLP 的精确参数量
SPEC_PARAMS: dict[tuple[int, int, int], int] = {
    (28, 96, 64): 9637, (28, 192, 128): 31557, (28, 384, 256): 112261, (34, 96, 64): 10213, (34, 192, 128): 32709,
}
BATCH1 = {  # 配置文件名 → (代号, 输入宽度, hidden1, hidden2, 参数量)
    "p15_m1_mlp_192": ("M1", 28, 192, 128, 31557),
    "p15_m2_mlp_384": ("M2", 28, 384, 256, 112261),
    "p15_a0_mlp_96_micro": ("A0", 34, 96, 64, 10213),
    "p15_a1_mlp_192_micro": ("A1", 34, 192, 128, 32709),
}
MICRO = ("oi_chg_4h", "oi_chg_24h", "oi_5m_max_drop_24h", "taker_5m_tail_imb_24h", "ls_smart_retail_div_24h", "ls_top_pos_chg_24h")


def _mlp_data(n_fit: int = 600, n_val: int = 200, n_test: int = 150, width: int = 28, seed: int = 3) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_fit + n_val + n_test
    x = rng.normal(size=(n, width)).astype(np.float64)
    x[rng.random(x.shape) < 0.05] = np.nan
    signal = 0.3 * np.nan_to_num(x[:, 0]) - 0.2 * np.nan_to_num(x[:, 1])
    main = signal + rng.normal(scale=0.05, size=n)
    aux = {name: rng.normal(size=n) * 0.2 + signal * 0.1 for name in mlp.AUX_NAMES}
    aux["vol_24h"] = np.abs(aux["vol_24h"])
    idx = np.arange(n)
    return x, main, aux, idx[:n_fit], idx[n_fit:n_fit + n_val], idx[n_fit + n_val:]


def _fit(parts, kind: str = mlp.MLP_MULTITASK, seed: int = 11, device: str = "cpu", **params: Any):
    spec = dataclasses.replace(mlp.MlpParams(), max_epochs=4, patience=4, device=device, **params.pop("model", {}))
    out = mlp.fit_predict_mlp(*parts[:3], *parts[3:], spec, kind, seed, label_clip=0.25, table_clip=5.0, **params)
    return out


# ======================================================================================
# 一、前置改造
# ======================================================================================
@pytest.mark.slow
def test_mlp_input_width_is_read_from_the_data_and_param_counts_match_the_spec():
    import torch

    for (width, hidden1, hidden2), expected in SPEC_PARAMS.items():
        assert mlp.param_count(mlp.MLP_MULTITASK, width, mlp.MlpParams(hidden1=hidden1, hidden2=hidden2)) == expected
        torch.manual_seed(0)
        model = mlp.build_mlp(mlp.MLP_MULTITASK, mlp.MlpParams(hidden1=hidden1, hidden2=hidden2), in_features=width)
        assert mlp.trainable_params(model) == expected  # 闭式 = 实际可训练张量元素总数
        assert model(torch.zeros(3, width)).shape == (3, 5)
    for kind in (mlp.MLP_SINGLE, mlp.MLP_MULTITASK):
        for width in (28, 34, 48):
            out = _fit(_mlp_data(width=width), kind, feature_names=[f"f{i}" for i in range(width)])
            assert out.info["n_features"] == width and out.info["n_params"] == mlp.param_count(kind, width, mlp.MlpParams(hidden1=96, hidden2=64))
            assert out.info["feature_names"] == [f"f{i}" for i in range(width)] and out.pred_test.shape == (150,)
    assert mlp.param_count(mlp.MLP_SINGLE, 34, mlp.MlpParams()) == 9953
    with pytest.raises(ValueError, match="对不上"):
        _fit(_mlp_data(width=34), feature_names=[f"f{i}" for i in range(28)])
    with pytest.raises(ValueError, match=r"\[n, d\]"):
        _fit((np.zeros((10, 2, 28)), np.zeros(10), None, np.arange(5), np.arange(5, 8), np.arange(8, 10)), mlp.MLP_SINGLE)


@needs_torch  # 没装 torch 的环境（Linux 核验）里跳过：用例体里才导入 torch，模块级 try 兜不住
def test_unestimatable_columns_are_zeroed_for_every_row_and_reported():
    x, main, aux, fit, val, test = _mlp_data(width=34, seed=7)
    x[fit, 30] = np.nan  # 第 30 列在拟合段整列缺失，验证 / 测试段却有值
    with warnings.catch_warnings(record=True) as caught:  # 阶段十七-ENG：整列缺失是已登记情形，不再把 numpy 的 All-NaN 告警抛给上层
        warnings.simplefilter("always")
        scaler = ds.TableScaler.fit(x, fit, 5.0, zero_unestimatable=True)
    assert not [item for item in caught if issubclass(item.category, RuntimeWarning)]
    assert scaler.all_nan.tolist() == [False] * 30 + [True] + [False] * 3
    transformed = scaler.transform(x)
    assert np.all(transformed[:, 30] == 0.0) and np.isfinite(transformed).all()
    legacy = ds.TableScaler.fit(x, fit, 5.0)  # 缺省：阶段九 ~ 十四的原行为，一个比特都不变
    assert legacy.all_nan is None and not np.all(legacy.transform(x)[:, 30] == 0.0)
    partial = np.where(np.isnan(x[fit, 5]))[0]  # 部分缺失的列：填补中位数只来自拟合段
    assert partial.size and scaler.median[5] == pytest.approx(float(np.nanmedian(x[fit, 5])), rel=0.0, abs=0.0)
    transformed = scaler.transform(x)
    filled_value = np.clip((scaler.median[5] - scaler.mean[5]) / scaler.std[5], -5, 5)
    assert np.all(transformed[np.isnan(x[:, 5]), 5] == pytest.approx(filled_value))  # 任何一段的缺失都按拟合段中位数填补
    first = _fit((x, main, aux, fit, val, test), feature_names=[f"f{i}" for i in range(34)])
    assert first.info["all_nan_columns"] == [30] and first.info["all_nan_feature_names"] == ["f30"]
    everywhere = x.copy()
    everywhere[:, 30] = np.nan  # 同一列在全部行缺失：变换后与上面逐位相同 → 预测逐位相同
    second = _fit((everywhere, main, aux, fit, val, test), feature_names=[f"f{i}" for i in range(34)])
    assert np.array_equal(first.pred_test, second.pred_test) and second.info["all_nan_feature_names"] == ["f30"]
    assert first.info["all_nan_feature_names"] != [] and _fit(_mlp_data(width=34, seed=7), feature_names=[f"f{i}" for i in range(34)]).info["all_nan_columns"] == []


@needs_torch  # 没装 torch 的环境（Linux 核验）里跳过：用例体里才导入 torch，模块级 try 兜不住
def test_same_basis_curves_are_recorded_in_eval_mode_without_touching_training():
    parts = _mlp_data(seed=9)
    plain = _fit(parts, curves=False)
    curved = _fit(parts, curves=True)
    assert np.array_equal(plain.pred_test, curved.pred_test)  # 曲线开关不改任何训练数值
    assert [(h["epoch"], h["train_loss"], h["val_loss"]) for h in plain.info["history"]] == [(h["epoch"], h["train_loss"], h["val_loss"]) for h in curved.info["history"]]
    assert all(set(h) == {"epoch", "train_loss", "val_loss", "seconds"} for h in plain.info["history"]) and "curve_best" not in plain.info
    history = curved.info["history"]
    assert len(history) == 4 and curved.info["curve_best"]["epoch"] == curved.info["best_epoch"]
    for entry in history:
        fit, val = entry["fit"], entry["val"]
        assert val["main_loss"] == entry["val_loss"] and val["n_main"] == 200 and fit["n_main"] == 600  # 与早停量是同一个数
        assert val["n_main_finite"] == 200 and fit["n_main_finite"] == 600 and np.isfinite(fit["main_loss"]) and fit["main_loss"] > 0.0
        assert list(fit["aux_losses"]) == list(mlp.AUX_NAMES) and all(np.isfinite(value) for value in fit["aux_losses"].values())
        expected = val["main_loss"] + 0.25 * sum(val["aux_losses"][name] for name in mlp.AUX_NAMES)
        assert val["total_loss"] == pytest.approx(expected, rel=1e-12) and fit["total_loss"] == pytest.approx(fit["main_loss"] + 0.25 * sum(fit["aux_losses"].values()), rel=1e-12)
    assert curved.info["curve_best"]["val"]["main_loss"] == curved.info["val_loss"]
    assert history[-1]["fit"]["main_loss"] < history[0]["fit"]["main_loss"]  # 有信号的数据上，eval 模式的拟合段损失逐轮下降
    assert curved.info["resident_mb"] > 0.0 and curved.info["resident_mb"] < 1.0  # 常驻设备的张量：600 × 28 × float32
    nan_aux = {name: np.full_like(value, np.nan) for name, value in parts[2].items()}  # 辅助标签全缺：对应头不计入总损失
    out = _fit((parts[0], parts[1], nan_aux, *parts[3:]), curves=True)
    best = out.info["curve_best"]["fit"]
    assert all(value is None for value in best["aux_losses"].values()) and best["total_loss"] == best["main_loss"]
    assert np.isfinite(out.pred_test).all()
    single = _fit(parts, mlp.MLP_SINGLE, curves=True)
    assert "aux_losses" not in single.info["curve_best"]["val"] and single.info["curve_best"]["val"]["total_loss"] == single.info["curve_best"]["val"]["main_loss"]
# ======================================================================================
# 二、流水线：辅助标签记忆化、按折完成标记、旧配置不变
# ======================================================================================
@pytest.fixture(scope="module")
def p15_world():
    params = ai.smoke_params(ai.load_params(load_config(AI_DIR / "p15_m1_mlp_192.yaml")))
    return ai.build_world(params, smoke=True), params


@pytest.mark.slow
def test_aux_labels_are_computed_once_and_match_the_per_seed_recomputation(p15_world):
    world, params = p15_world
    precomputed = ds.forward_aux_labels(world.dense, world.table.symbol_idx, world.table.hour_idx, window=params.window.hold_hours)
    assert set(precomputed) == set(mlp.AUX_NAMES) and all(value.shape == (world.table.n,) for value in precomputed.values())
    for fold in range(len(world.folds)):
        fresh = ai.fit_fold(world, params, fold, 42)
        reused = ai.fit_fold(world, params, fold, 42, aux_labels=precomputed)
        stable = lambda row: {key: value for key, value in row.items() if key not in ("seconds", "peak_rss_mb")}  # noqa: E731
        assert np.array_equal(fresh[0], reused[0]) and np.array_equal(fresh[1], reused[1]) and stable(fresh[2]) == stable(reused[2])
        assert reused[3] is None and fresh[2]["n_fit"] == reused[2]["n_fit"]


@pytest.mark.slow
def test_fold_cache_round_trip_is_keyed_by_an_input_fingerprint(p15_world, tmp_path: Path):
    world, smoke = p15_world
    params = dataclasses.replace(smoke, run_id="unit_cache")  # 冒烟的 run_id 以 smoke_ 开头：按约定不写完成标记
    assert ai.FoldCache.open(tmp_path, world, smoke) is None
    first = ai.seed_predictions(world, params, 42, con=quiet(), out_dir=tmp_path)
    folder = tmp_path / ai.FOLD_CACHE_DIR
    assert sorted(path.name for path in folder.iterdir()) == [f"seed42_fold{k:02d}.npz" for k in range(len(world.folds))]
    second = ai.seed_predictions(world, params, 42, con=quiet(), out_dir=tmp_path)  # 逐折命中完成标记，不再训练
    assert np.array_equal(first["pred"], second["pred"]) and np.array_equal(first["rows"], second["rows"]) and first["training"] == second["training"]
    cache = ai.FoldCache.open(tmp_path, world, params, False, False)  # 与 seed_predictions 相同的运行期诊断开关
    assert cache.load(42, 0) is not None and cache.load(1042, 0) is None  # 别的种子没有标记
    before = ai.world_fingerprint(world, params)
    original = world.table.y[0]
    world.table.y[0] = original + 1.0  # 标签变了：旧标记一律作废
    moved = tmp_path / "moved"
    shutil.copytree(folder, moved / ai.FOLD_CACHE_DIR)
    assert ai.world_fingerprint(world, params) != before and ai.FoldCache.open(moved, world, params, False, False).load(42, 0) is None  # 在拷贝上读：原件不动
    world.table.y[0] = original
    assert ai.world_fingerprint(world, params) == before
    wider = dataclasses.replace(params, model_params=dataclasses.replace(params.model_params, hidden1=193))
    assert ai.world_fingerprint(world, wider) != before
    assert ai.world_fingerprint(world, dataclasses.replace(params, training_curves=False)) != before
    assert ai.world_fingerprint(world, params, ("telemetry",)) != before
    path = folder / "seed42_fold01.npz"
    path.write_bytes(path.read_bytes()[:64])
    with pytest.raises(ValueError, match="损坏或半截"):  # 阶段二十二-FIX P0-3：半截文件不再静默当作没有，直接拒绝续用
        cache.load(42, 1)
    path.rename(tmp_path / "quarantine.npz")  # 按报错提示移出之后：这一折没有完成标记
    assert cache.load(42, 1) is None
    (folder / "seed42_fold00.writing.npz").write_bytes(b"not an npz")  # 未完成的临时文件不算完成标记
    assert cache.load(42, 0) is not None
    (folder / "seed42_fold02.npz").write_bytes(b"not an npz")
    with pytest.raises(ValueError, match="损坏或半截"):
        cache.load(42, 2)
    (folder / "seed42_fold02.npz").unlink()
    assert cache.load(42, 2) is None
    off = dataclasses.replace(params, fold_cache=False)
    assert ai.FoldCache.open(tmp_path, world, off) is None
    third = ai.seed_predictions(world, off, 42, con=quiet(), out_dir=tmp_path / "off")
    assert not (tmp_path / "off" / ai.FOLD_CACHE_DIR).exists() and np.array_equal(third["pred"], first["pred"])


@pytest.mark.slow
def test_old_configs_keep_their_summary_and_snapshot_shape():
    for stem in ("p14_g2_p", "p14_g2_s"):
        cfg = load_config(AI_DIR / f"{stem}.yaml")
        params = ai.load_params(cfg)
        assert not params.phase15 and not params.training_curves and not params.fold_cache and params.n_table_features == 28
        assert "fold_cache" not in ai.snapshot(cfg, ai.smoke_params(params)) and "training_curves" not in ai.snapshot(cfg, params)
        bad = copy.deepcopy(cfg)
        bad["run"]["foldcache"] = True
        with pytest.raises(ValueError, match="未约定的键"):
            ai.load_params(bad)
    cfg = copy.deepcopy(load_config(AI_DIR / "p14_g2_p.yaml"))
    cfg["run"].update(output_dir="p15_mlp_unused", reports_dir="p15_mlp_unused")
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
    assert "training_curves" not in summary and "unestimatable_columns" not in summary and summary["stage"] == ai.STAGE_P14
    for group in summary["runs"].values():
        for folds in group["training"]["members"].values():
            assert folds and all(not ({"curve", "n_params", "n_features", "unestimatable_columns"} & set(row)) for row in folds)
    markdown = rp.summary_markdown(summary)
    assert "同口径训练曲线" not in markdown and "无法估计的附加列" not in markdown
    assert not (REPO_ROOT / "p15_mlp_unused").exists()


# ======================================================================================
# 三、第一批四份配置
# ======================================================================================
@pytest.mark.parametrize("stem", list(BATCH1))
def test_batch1_configs_register_only_their_differences(stem: str):
    code, width, hidden1, hidden2, n_params = BATCH1[stem]
    cfg, base = load_config(AI_DIR / f"{stem}.yaml"), load_config(AI_DIR / "p14_g2_p.yaml")
    params = ai.load_params(cfg)
    flat, flat_base = flat_config(cfg), flat_config(base)
    allowed = {"run.name", "run.fold_cache", "diagnostics.training_curves"}
    if (hidden1, hidden2) != (96, 64):
        allowed |= {"model.params.hidden1", "model.params.hidden2"}
    if width == 34:
        allowed |= {"data.aux_panel_dir", "window.extended_features", "window.extended_feature_groups"}
    assert {key for key in set(flat) | set(flat_base) if flat.get(key) != flat_base.get(key)} == allowed
    for section in ("trading", "cost", "universe", "folds"):
        assert cfg[section] == base[section], section
    assert params.sealed_from == DEV_SEALED_FROM and params.data_end < DEV_SEALED_FROM
    assert (params.model_params.hidden1, params.model_params.hidden2) == (hidden1, hidden2) and dataclasses.asdict(params.model_params) == {
        **dataclasses.asdict(mlp.MlpParams()), "hidden1": hidden1, "hidden2": hidden2,
    }
    assert params.n_table_features == width and params.n_extended == (() if width == 28 else MICRO)
    assert mlp.param_count(params.model_kind, params.n_table_features, params.model_params) == n_params == SPEC_PARAMS[(width, hidden1, hidden2)]
    assert params.training_curves and params.fold_cache and params.phase15 and params.model_kind == mlp.MLP_MULTITASK
    assert params.rules.calibration is None and params.rules.crash_guard is None  # 决策规则固定为 D0
    assert f"{width}→{hidden1}→{hidden2}" in params.model_detail() and f"{n_params:,} 参数" in params.model_detail()
    assert ai.PHASE15_RUN_KEYS == ("fold_cache",) and ai.PHASE15_DIAGNOSTIC_KEYS == ("training_curves",) and "fold_cache" in ai.RUN_KEYS
    assert cfg["run"]["fold_cache"] is True and cfg["diagnostics"]["training_curves"] is True
    if width == 34:
        assert cfg["data"]["aux_panel_dir"] == "outputs/p13a_dev_panels/aux_panel" and cfg["window"]["extended_feature_groups"] == ["micro_5m"]
        assert cfg["window"]["extended_features"] is True and ds.MICRO_FEATURES == MICRO


@pytest.mark.parametrize("stem", list(BATCH1))
@pytest.mark.slow
def test_batch1_configs_smoke_with_curves_and_unestimatable_register(stem: str):
    code, width, hidden1, hidden2, n_params = BATCH1[stem]
    cfg = copy.deepcopy(load_config(AI_DIR / f"{stem}.yaml"))
    cfg["run"].update(output_dir="p15_mlp_unused", reports_dir="p15_mlp_unused")
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
    assert summary["smoke"] and summary["stage"] == ai.STAGE_P15 and summary["model"]["kind"] == mlp.MLP_MULTITASK
    assert (summary["model"]["n_features"], summary["model"]["n_params"]) == (width, n_params)
    assert f"{width}→{hidden1}→{hidden2}" in summary["model"]["detail"] and f"{n_params:,} 参数" in summary["model"]["detail"]
    curves = summary["training_curves"]
    assert set(curves["by_fold"]) == {str(k) for k in range(len(summary["folds"]))} and curves["n_runs"] == 9 * len(summary["folds"])
    assert curves["max_epochs"] == 2  # 冒烟只跑 2 轮
    for group in summary["runs"].values():
        for folds in group["training"]["members"].values():
            for row in folds:
                assert row["n_params"] == n_params and row["n_features"] == width
                assert row["curve"]["best_epoch"] == row["best_epoch"] and len(row["curve"]["fit_main"]) == row["curve"]["epochs"] == row["n_epochs"] <= 2
                assert all(value is None or np.isfinite(value) for value in row["curve"]["fit_main"] + row["curve"]["val_main"])
    for block in curves["by_fold"].values():
        assert block["n"] == 9 and block["fit_main"]["median"] is not None and block["val_main"]["median"] is not None
    assert set(summary["unestimatable_columns"]) == {"columns", "by_fold", "rule"}
    markdown = rp.summary_markdown(summary)
    TABLES_WELL_FORMED(markdown)
    assert "同口径训练曲线" in markdown and "无法估计的附加列" in markdown and "阶段十五-B" in "\n".join(rp.summary_header(summary))
    resolved = yaml.safe_load(ai.snapshot(cfg, ai.smoke_params(ai.load_params(cfg))))["resolved"]
    assert resolved["run"]["fold_cache"] is True and resolved["diagnostics"]["training_curves"] is True
    assert not (REPO_ROOT / "p15_mlp_unused").exists()
# ======================================================================================
# 四、5 分钟 288 槽时间网格、双分支因果 TCN 与三组对照
# ======================================================================================
GRID_VALUE_COLUMNS = ("dlog_oi_5m", "log_taker_5m", "log_ls_div_5m", "dlog_top_pos_5m")
GRID_MASK_COLUMNS = ("mask_dlog_oi_5m", "mask_log_taker_5m", "mask_log_ls_div_5m", "mask_dlog_top_pos_5m")
BATCH2 = {"p15_s0_tcn_dual_zero": "zero", "p15_s1_tcn_dual_hour_mean": "hour_mean", "p15_s2_tcn_dual_raw": "raw"}
DAY = datetime(2024, 5, 2, tzinfo=UTC)  # 决策日：t = 2024-05-02 00:00 UTC（前一天 = 05-01）
SYMBOLS = ("AAA/USDT:USDT", "BBB/USDT:USDT")


def _metrics(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={
            "symbol": pl.String, "create_time": pl.Datetime("ms", "UTC"), "file_day": pl.Date, "row_in_file": pl.Int32,
            **{name: pl.Float64 for name in ax.METRIC_COLUMNS},
        },
    )


def _metric_row(symbol: str, stamp: datetime, k: int, oi: float = 100.0) -> dict[str, Any]:
    return {
        "symbol": symbol, "create_time": stamp, "file_day": stamp.date(), "row_in_file": k, "sum_open_interest": oi + k,
        "sum_open_interest_value": 1_000.0 + k, "count_toptrader_long_short_ratio": 1.5 + 0.01 * k,
        "sum_toptrader_long_short_ratio": 1.1 + 0.002 * k, "count_long_short_ratio": 0.9,
        "sum_taker_long_short_vol_ratio": 1.0 + 0.001 * k,
    }


def _day_metrics(*, drop: tuple[datetime, ...] = ()) -> pl.DataFrame:
    """AAA 从 t − 25h 到 t + 25h55m 的全部整 5 分钟槽（去掉 ``drop`` 里的槽），OI 逐槽 +1，主动比 = 1 + k / 1000。"""
    start, rows = DAY - timedelta(hours=25), []
    for k in range(51 * 12):
        stamp = start + k * timedelta(minutes=5)
        if stamp not in drop:
            rows.append(_metric_row(SYMBOLS[0], stamp, k))
    return _metrics(rows)


def _loaded(frame: pl.DataFrame, folder: Path, *, first_slot: datetime | None = None, symbols: tuple[str, ...] = SYMBOLS):
    """合成 metrics 行 → 导出纯函数 → 落盘一个月分区 → 独立 AI 线读回（稠密面板的小时轴从 t − 48h 起）。"""
    grid, stats = ax.grid_from_metrics(frame, first_slot=first_slot)
    ax.write_monthly(grid, folder / ax.GRID_SUBDIR, file_name=ax.GRID_FILE)
    dense = SimpleNamespace(symbols=symbols, start=DAY - timedelta(hours=48), n_hours=144)
    return g5.load_grid_5m(
        folder, dense, symbols=np.arange(len(symbols)), start=dense.start, end=dense.start + timedelta(hours=143), sealed_from=DEV_SEALED_FROM,
    ), stats


def test_grid_export_drops_off_grid_slots_dedups_and_never_diffs_across_a_gap():
    start, rows = DAY - timedelta(hours=2), []
    for k in range(26 * 12):  # AAA：05-01 22:00 ~ 05-02 23:55，05-02 05:00 缺槽
        stamp = start + k * timedelta(minutes=5)
        if stamp != DAY + timedelta(hours=5):
            rows.append(_metric_row(SYMBOLS[0], stamp, k))
    off_grid = {**_metric_row(SYMBOLS[0], DAY + timedelta(hours=12, minutes=7), 0, oi=5.0), "sum_open_interest_value": 5.0}
    duplicate = {**_metric_row(SYMBOLS[0], DAY + timedelta(hours=12), 0), "file_day": date(2024, 5, 1), "row_in_file": 0, "sum_open_interest": None}
    for hour, valid in ((7, 5), (8, 6)):  # BBB：07 时只有 5 条有效 OI（整小时屏蔽），08 时恰好 6 条
        rows += [
            {**_metric_row(SYMBOLS[1], DAY + timedelta(hours=hour, minutes=5 * k), k), "sum_open_interest": 50.0 + hour + k if k < valid else 0.0}
            for k in range(12)
        ]
    grid, stats = ax.grid_from_metrics(_metrics([*rows, off_grid, duplicate]), first_slot=DAY)
    assert stats["n_raw_rows"] == 313 and stats["n_off_grid"] == 1 and stats["n_duplicates_removed"] == 1
    assert stats["n_hours_below_min_oi"] == 1 and stats["n_valid_oi_in_hours_below_min_oi"] == 5
    assert (stats["n_rows_outside_kept_panel"], stats["n_rows_all_masked"], stats["n_rows"]) == (0, 12, 299)
    assert stats["n_raw_rows"] == sum(stats[key] for key in ("n_off_grid", "n_duplicates_removed", "n_rows_outside_kept_panel", "n_rows_all_masked", "n_rows"))
    assert grid.columns == ["symbol", "timestamp", *GRID_VALUE_COLUMNS, *GRID_MASK_COLUMNS]
    assert grid.schema["dlog_oi_5m"] == pl.Float32 and grid.schema["mask_dlog_oi_5m"] == pl.UInt8
    aaa = grid.filter(pl.col("symbol") == SYMBOLS[0]).sort("timestamp")

    def row(stamp: datetime) -> dict[str, Any]:
        return aaa.filter(pl.col("timestamp") == stamp).row(0, named=True)

    assert aaa.height == 287 and aaa["timestamp"].min() == DAY  # first_slot 之前的行只用来衔接差分：不出行、不计数
    first = row(DAY)  # 00:00 的差分用到 first_slot 之前的 23:55（窗口之外、上一月的最后一个槽）
    assert first["mask_dlog_oi_5m"] == 1 and first["dlog_oi_5m"] == pytest.approx(math.log(124 / 123), rel=1e-6)
    after_gap = row(DAY + timedelta(hours=5, minutes=5))
    assert after_gap["mask_dlog_oi_5m"] == 0 and after_gap["dlog_oi_5m"] is None and after_gap["mask_log_taker_5m"] == 1
    kept_duplicate = row(DAY + timedelta(hours=12))  # 去重保留有效列更多的那一行（OI = 100 + k），不是 OI 缺失的重复行
    assert kept_duplicate["mask_dlog_oi_5m"] == 1 and kept_duplicate["dlog_oi_5m"] == pytest.approx(math.log(268 / 267), rel=1e-6)
    bbb = grid.filter(pl.col("symbol") == SYMBOLS[1]).sort("timestamp")
    assert bbb.height == 12 and bbb["timestamp"].min() == DAY + timedelta(hours=8) and bbb["mask_dlog_oi_5m"].sum() == 5
    assert bbb.filter(pl.col("timestamp") == DAY + timedelta(hours=8))["mask_dlog_oi_5m"].item() == 0
    assert stats["channels"]["log_taker_5m"]["n_valid"] == 299 and stats["channels"]["dlog_oi_5m"]["first"] == DAY
    kept = pl.DataFrame({"symbol": [SYMBOLS[0]] * 24, "timestamp": [DAY + timedelta(hours=h) for h in range(24)]}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms", "UTC"))
    )
    breaks = pl.DataFrame({"symbol": [SYMBOLS[0]], "open_time": [DAY + timedelta(hours=12)]}).with_columns(pl.col("open_time").cast(pl.Datetime("ms", "UTC")))
    kept = ax.split_reuse(kept, breaks, symbol_col="symbol", time_col="timestamp")  # 保留键里的旧序列同样已改名（与正式导出同一顺序）
    grid2, stats2 = ax.grid_from_metrics(_metrics([*rows, off_grid, duplicate]), first_slot=DAY, kept_hours=kept, breaks=breaks)
    assert (stats2["n_rows_outside_kept_panel"], stats2["n_rows_all_masked"], stats2["n_rows"]) == (24, 0, 287)  # 保留小时之外的 24 行里含 BBB 07 时的 12 行
    assert stats2["n_raw_rows"] == sum(stats2[key] for key in ("n_off_grid", "n_duplicates_removed", "n_rows_outside_kept_panel", "n_rows_all_masked", "n_rows"))
    renamed = grid2.group_by("symbol").len().sort("symbol")
    assert renamed.to_dicts() == [{"symbol": "AAA/USDT:USDT", "len": 144}, {"symbol": "AAA_OLD/USDT:USDT", "len": 143}]
    empty, stats3 = ax.grid_from_metrics(_metrics([]))
    assert empty.height == 0 and stats3["n_rows"] == 0 and stats3["n_raw_rows"] == 0


@pytest.mark.slow
def test_grid_export_smoke_and_cli_write_only_under_the_given_output(tmp_path: Path):
    audit = ax.smoke_p15_5m_grid(tmp_path / "grid")
    stats = audit["grid"]
    assert audit["smoke"] is True and audit["n_rows_renamed_old"] == 360 and list(audit["partitions"]) == ["year=2024/month=03"]
    assert stats["n_raw_rows"] == sum(stats[key] for key in ("n_off_grid", "n_duplicates_removed", "n_rows_outside_kept_panel", "n_rows_all_masked", "n_rows"))
    assert (stats["n_off_grid"], stats["n_duplicates_removed"], stats["n_hours_below_min_oi"]) == (3, 3, 2)
    assert stats["seal"]["n_rows"] == stats["n_rows"] and stats["seal"]["n_rows_outside_window"] == 0 and stats["n_symbols"] == 4
    assert sorted(path.relative_to(tmp_path).as_posix() for path in (tmp_path / "grid").rglob("*.parquet")) == ["grid/grid/year=2024/month=03/grid.parquet"]
    assert not (tmp_path / "grid" / f"{ax.GRID_SUBDIR}.writing").exists()
    script = REPO_ROOT / "scripts" / "build_p15_5m_grid.py"
    landed = REPO_ROOT / "reports" / "joint" / "phase15_5m_grid" / "adapter_audit.json"
    before = landed.read_bytes() if landed.exists() else None
    # 子进程按 UTF-8 写输出：这里用 UTF-8 解码，就不随机器的本地编码（GBK）与有没有设 PYTHONUTF8 而变（返工复验：无该变量的环境里这条用例会解码失败）
    done = subprocess.run(
        [sys.executable, script.as_posix(), "--smoke-test", "--out", (tmp_path / "cli").as_posix()], capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "cli" / ax.GRID_SUBDIR / "year=2024" / "month=03" / ax.GRID_FILE).exists() and not (tmp_path / "cli" / "reports").exists()
    assert (landed.read_bytes() if landed.exists() else None) == before  # 冒烟不碰入库的审计
    for bad_end, message in ((datetime(2026, 6, 1, tzinfo=UTC), "封存"), (datetime(2026, 5, 31, 12, 30, tzinfo=UTC), "整点")):
        with pytest.raises(ValueError, match=message):
            ax.build_p15_5m_grid(tmp_path, tmp_path / "out", end=bad_end)
    with pytest.raises(ValueError, match="数据目录"):
        ax.build_p15_5m_grid(tmp_path, REPO_ROOT / "data")


def test_minute_window_is_exactly_t_minus_24h_and_never_reads_t_or_later(tmp_path: Path):
    grid, stats = _loaded(_day_metrics(), tmp_path / "full")
    assert stats["n_rows"] == 51 * 12 and grid.n_rows == 51 * 12 and grid.start == DAY - timedelta(hours=48)
    t, first = 48, 276  # 决策时刻 t = 05-02 00:00 在小时轴（从 t − 48h 起）上的下标；合成数据第 0 行（t − 25h）的槽位下标
    values, masks = g5.minute_windows(grid, np.array([0]), np.array([t]))
    assert values.shape == (1, 4, 288) and masks.shape == (1, 4, 288) and values.dtype == np.float32 and masks.dtype == np.uint8
    assert values[0, 1, 0] == pytest.approx(math.log(1 + 12 / 1000), rel=1e-6)  # 窗口第一个槽 = t − 24h（通道 1 = log(主动比)）
    assert values[0, 1, 287] == pytest.approx(math.log(1 + 299 / 1000), rel=1e-6) and masks[0, 1, 287] == 1  # 最后一个允许的槽 = t − 5min（23:55）
    assert (values[0, 1] >= math.log(1.300)).sum() == 0 and (masks[0] == 0).sum() > 0  # 当天 00:00（主动比 = 1.300）及之后的槽一个都不在窗口里
    assert masks[0, 0, 0] == 0 and masks[0, 3, 0] == 0 and masks[0, 1, 0] == 1  # 窗口首槽的差分要用到窗口之外的前一个槽：强制屏蔽
    slot = first + 12  # 网格里 t − 24h 那个槽的差分本身有值（它的前一个槽在网格里）：只是不向窗外借值
    at = np.flatnonzero(grid.keys == slot)
    assert at.size == 1 and grid.masks[at[0], 0] == 1 and grid.values[at[0], 0] != 0.0
    assert np.array_equal(g5.minute_masks(grid, np.array([0]), np.array([t]))[0], masks[0])
    with pytest.raises(ValueError, match="同形"):
        g5.minute_windows(grid, np.array([0, 0]), np.array([t]))
    with pytest.raises(ValueError, match="早于 24h"):
        g5.minute_windows(grid, np.array([0]), np.array([23]))


def test_removing_the_2350_slot_masks_the_2355_difference(tmp_path: Path):
    gapped, _ = _loaded(_day_metrics(drop=(DAY - timedelta(minutes=10),)), tmp_path / "gap")
    values, masks = g5.minute_windows(gapped, np.array([0]), np.array([48]))
    assert masks[0, 0, 286] == 0 and masks[0, 1, 286] == 0  # 23:50 这个槽本身没有记录
    assert masks[0, 0, 287] == 0 and masks[0, 3, 287] == 0 and masks[0, 1, 287] == 1 and values[0, 0, 287] == 0.0  # 23:55 的差分被屏蔽
    assert masks[0, 0, 285] == 1 and masks[0, 0, 0] == 0 and masks[0, 0, 1] == 1  # 23:45 → 23:40 照常；窗口首槽仍屏蔽


@needs_torch  # 没装 torch 的环境（Linux 核验）里跳过：用例体里才导入 torch，模块级 try 兜不住
def test_minute_inputs_and_predictions_ignore_the_future(tmp_path: Path):
    grid, _ = _loaded(_day_metrics(), tmp_path / "grid")
    t = 48
    hours, syms = np.array([t, t + 4, t + 8, t + 12]), np.zeros(4, dtype=np.int64)
    values, masks = g5.minute_windows(grid, syms, hours)
    rng = np.random.default_rng(0)
    future = grid.keys % g5.KEY_STRIDE >= t * 12  # 扰动 t 及之后的全部网格行（数值与掩码）
    tampered = g5.Grid5m(
        keys=grid.keys.copy(), values=grid.values.copy(), masks=grid.masks.copy(), start=grid.start, n_slots=grid.n_slots, info=dict(grid.info),
    )
    tampered.values[future] = rng.normal(size=(int(future.sum()), 4)).astype(np.float32) * 3.0
    tampered.masks[future] = rng.integers(0, 2, size=(int(future.sum()), 4)).astype(np.uint8)
    tampered.values[future] = tampered.values[future] * tampered.masks[future]
    other, other_masks = g5.minute_windows(tampered, syms, hours)
    assert np.array_equal(values[0], other[0]) and np.array_equal(masks[0], other_masks[0])  # t 的窗口一个比特都不变
    assert not np.array_equal(values[1:], other[1:])  # 更晚的决策时点看到了被扰动的行
    seq, tab = rng.normal(size=(4, 6, 168)).astype(np.float32), rng.normal(size=(4, 28)).astype(np.float32)
    seq[:, 5, :] = 1.0
    import torch

    torch.manual_seed(0)
    model = dual.build_dual(dual.DualParams()).eval()
    for view in ("hour_mean", "raw"):  # S1 / S2：t 的输入与预测零变化
        minute = g5.minute_branch_input(values, masks, view)
        minute_2 = g5.minute_branch_input(other, other_masks, view)
        assert np.array_equal(minute[0], minute_2[0])
        with torch.no_grad():
            before = model(*(torch.from_numpy(part) for part in (seq, minute, tab))).numpy()
            after = model(*(torch.from_numpy(part) for part in (seq, minute_2, tab))).numpy()
        assert np.array_equal(before[0], after[0]) and not np.array_equal(before[1:], after[1:])


def test_swapping_two_valid_slots_within_an_hour_leaves_s1_bit_identical_and_changes_s2():
    rng = np.random.default_rng(1)
    n, (i, c, hour), (a, b) = 9, (2, 1, 5), (3, 9)
    values = (rng.normal(size=(n, 4, 288)) * (rng.random((n, 4, 288)) > 0.4)).astype(np.float32)
    masks = (values != 0).astype(np.uint8)
    low, high = hour * 12 + a, hour * 12 + b
    masks[i, c, low] = masks[i, c, high] = 1
    values[i, c, low], values[i, c, high] = 0.5, -1.25
    swapped, swapped_masks = values.copy(), masks.copy()
    swapped[i, c, low], swapped[i, c, high] = -1.25, 0.5
    views = {view: g5.minute_branch_input(values, masks, view) for view in g5.VIEWS}
    swapped_views = {view: g5.minute_branch_input(swapped, swapped_masks, view) for view in g5.VIEWS}
    assert views["raw"].shape == (n, 8, 288) and views["raw"].dtype == np.float32
    assert np.array_equal(views["hour_mean"], swapped_views["hour_mean"]) and not np.array_equal(views["raw"], swapped_views["raw"])
    assert (views["zero"] == 0).all() and np.array_equal(views["hour_mean"][:, 4:], masks.astype(np.float32))
    assert np.array_equal(views["raw"][:, :4], values) and np.array_equal(views["hour_mean"][:, 4:], views["raw"][:, 4:])
    block, on = values[i, c, hour * 12:(hour + 1) * 12], masks[i, c, hour * 12:(hour + 1) * 12] > 0
    shown = views["hour_mean"][i, c, hour * 12:(hour + 1) * 12]
    assert (shown[on] == shown[on][0]).all() and (shown[~on] == 0).all()
    assert shown[on][0] == pytest.approx(float(block[on].astype(np.float64).mean()), rel=1e-6)  # 该小时有效槽的均值
    shuffled = values.copy()  # 每个小时内把该小时的有效槽之间随机重排（掩码位置不动）：S1 仍逐位不变、S2 变化
    for a in range(n):
        for channel in range(4):
            for h in range(24):
                valid = np.flatnonzero(masks[a, channel, h * 12:(h + 1) * 12]) + h * 12
                if valid.size > 1:
                    shuffled[a, channel, valid] = values[a, channel, valid][rng.permutation(valid.size)]
    assert np.array_equal(g5.minute_branch_input(shuffled, masks, "hour_mean"), views["hour_mean"])
    assert not np.array_equal(g5.minute_branch_input(shuffled, masks, "raw"), views["raw"])
    with pytest.raises(ValueError, match="分钟分支视图"):
        g5.minute_branch_input(values, masks, "s3")


def test_grid_standardization_uses_only_fit_rows_and_clips():
    rng = np.random.default_rng(2)
    masks = (rng.random((50, 4, 288)) > 0.3).astype(np.uint8)
    values = (rng.normal(size=(50, 4, 288)) * masks).astype(np.float32)
    values[:, 3, :], masks[:, 3, :] = 0.0, 0  # 通道 3 在任何行都没有有效槽
    fit = np.arange(30)
    mu, sigma = g5.grid_statistics(values, masks, fit)
    x = values[:30, 0][masks[:30, 0] > 0].astype(np.float64)
    assert mu[0] == pytest.approx(x.sum() / x.size, rel=1e-12) and sigma[0] == pytest.approx(math.sqrt((x * x).sum() / x.size - mu[0] ** 2), rel=1e-12)
    assert mu[3] == 0.0 and sigma[3] == 1.0 and mu.shape == sigma.shape == (4,)
    moved = values.copy()
    moved[30:] += 100.0  # 验证 / 测试行整体偏移：拟合段统计量一个比特都不变
    assert np.array_equal(g5.grid_statistics(moved, masks, fit)[0], mu) and np.array_equal(g5.grid_statistics(moved, masks, fit)[1], sigma)
    out = g5.standardize_grid(values, masks, mu, sigma, eps=1e-8, clip=5.0)
    assert out.dtype == np.float32 and float(np.abs(out).max()) <= 5.0 and (out[:, 3] == 0).all() and (out[masks == 0] == 0).all()
    expected = np.clip((values[:, 0].astype(np.float64) - mu[0]) / (sigma[0] + 1e-8), -5.0, 5.0) * (masks[:, 0] > 0)
    assert np.allclose(out[:, 0], expected, rtol=1e-6, atol=0)


def test_coverage_counts_valid_slots_and_hours_by_group():
    masks = np.zeros((3, 4, 288), dtype=np.uint8)
    masks[0, 0, :12] = 1  # 样本 0：通道 0 的第 0 个小时 12 个槽全有效
    masks[0, 1, 5:11] = 1  # 通道 1 的第 0 个小时 6 个槽有效
    masks[2, 2, 100:103] = 1  # 样本 2：只有通道 2 在第 8 个小时里有 3 个槽有效
    out = g5.coverage_by_group(masks, np.array([0, 1, 0]), 2)
    assert out["n"] == [2, 1] and out["n_empty_window"] == [0, 1]
    assert out["dlog_oi_5m"] == {"valid_slots": [12, 0], "hours_any": [1, 0]}
    assert out["log_taker_5m"] == {"valid_slots": [6, 0], "hours_any": [1, 0]}
    assert out["log_ls_div_5m"] == {"valid_slots": [3, 0], "hours_any": [1, 0]}
    assert g5.window_any_valid(masks).tolist() == [True, False, True]
    with pytest.raises(ValueError, match="行数"):
        g5.coverage_by_group(masks, np.array([0, 1]), 2)


def test_coverage_report_splits_by_month_fold_and_slice_and_round_trips(tmp_path: Path):
    grid, _ = _loaded(_day_metrics(), tmp_path / "grid")  # AAA：04-30 23:00 ~ 05-03 01:55 逐槽有记录（23:00 在网格里没有前一个槽）；BBB 没有任何记录
    table = SimpleNamespace(  # 4 个入窗样本 + 1 个被排除的样本；小时下标 24 / 36 / 48 = 05-01 00:00 / 05-01 12:00 / 05-02 00:00（t）
        symbol_idx=np.array([0, 0, 0, 1, 0]), hour_idx=np.array([24, 36, 48, 48, 48]), eligible=np.array([True, True, True, True, False]),
        month_idx=np.array([0, 0, 0, 0, 0]), month_starts=[DAY - timedelta(days=1)], start=grid.start, in_trade_pool=np.array([True] * 5),
    )
    folds = [
        {"fold": 0, "test_start": "2024-05-02", "test_end": "2024-05-02", "fit": np.array([0, 1]), "val": np.array([], dtype=np.int64), "test": np.array([2, 3])},
        {"fold": 1, "test_start": "2024-05-03", "test_end": "2024-05-03", "fit": np.array([0, 1, 2, 4]), "val": np.array([1]), "test": np.array([3])},
    ]
    report = g5.coverage_report(grid, table, oos_start=DAY, slice_start=DAY, slice_end=DAY + timedelta(hours=23), folds=folds)
    main = report["selections"]["trade_utc00"]
    assert main["fit"]["n"] == [1] and main["test"]["n"] == [2] and main["test"]["n_empty_window"] == [1]  # BBB 整窗全屏蔽
    assert main["fit"]["dlog_oi_5m"]["valid_slots"] == [11] and main["fit"]["log_taker_5m"]["valid_slots"] == [12]  # 05-01 00:00 的窗口只看得到 04-30 23 时
    assert main["test"]["dlog_oi_5m"]["valid_slots"] == [287] and main["test"]["log_taker_5m"]["valid_slots"] == [288]  # t 的窗口看满 24 小时（差分通道窗口首槽屏蔽）
    assert main["test"]["dlog_oi_5m"]["hours_any"] == [24] and main["slice_fit"]["n"] == 0 and main["slice_test"]["n"] == 2
    assert report["selections"]["train_4h"]["test"]["n"] == [2] and report["selections"]["train_4h"]["slice_test"]["n"] == 2
    first, second = report["folds"]["trade_utc00"]
    assert (first["fit"]["n"], first["val"]["n"], first["test"]["n"]) == (1, 0, 2) and (first["test_start"], first["test_end"]) == ("2024-05-02", "2024-05-02")
    assert (second["fit"]["n"], second["val"]["n"], second["test"]["n"]) == (2, 0, 1) and second["fit"]["dlog_oi_5m"]["valid_slots"] == 11 + 287
    wide = report["folds"]["train_4h"][1]
    assert (wide["fit"]["n"], wide["val"]["n"], wide["test"]["n"]) == (3, 1, 1) and wide["fit"]["dlog_oi_5m"]["valid_slots"] == 11 + 155 + 287  # 非入窗样本（行 4）不参与
    assert wide["fit"]["n_empty_window"] == 0 and wide["test"]["n_empty_window"] == 1 and wide["val"]["log_taker_5m"]["hours_any"] == 13
    assert "folds" not in g5.coverage_report(grid, table, oos_start=DAY, slice_start=DAY, slice_end=DAY)  # 不给逐折切分就没有逐折表
    full = rp.jsonable({
        "created_at": "2026-12-16T00:00:00+00:00", "config": "x.yaml", "data": {"source": "outputs/panel", "n_rows": 10, "n_symbols": 2},
        "window": {"panel_start": DAY.isoformat(), "panel_end": DAY.isoformat(), "oos_start": DAY.isoformat(), "oos_end": DAY.isoformat(), "n_days": 1, "n_folds": 2},
        "grid": {"source": "outputs/grid", "n_rows": grid.n_rows, "n_symbols": 2, "first": grid.start.isoformat(), "last": grid.start.isoformat()},
        "coverage": {**report, "slice": {"start": "2024-05", "end": "2024-05"}},
    })
    text = rp.coverage_markdown(full)
    lines = text.splitlines()
    titles = [line for line in lines if line.startswith("## ")]
    assert [title.split(".")[0] for title in titles] == ["## 1", "## 2", "## 3", "## 4", "## 5"]
    assert "逐折 × 拟合 / 验证 / 测试" in titles[1] and "逐折 × 拟合 / 验证 / 测试" in titles[2] and "完整覆盖补充切片" in titles[3]
    assert TABLES_WELL_FORMED(text) and sum(1 for line in lines if line.startswith("| ---")) == 5 and "`outputs/panel`" in text and "`outputs/grid`" in text
    fold_headers = [line for line in lines if line.startswith("| 折 |")]
    assert len(fold_headers) == 2 and all(line.count("|") == 13 for line in fold_headers)  # 折 / 测试窗起 / 测试窗止 / 分区 + 8 列 = 12 列
    assert "样本外起点前（拟合专用期）" not in text.split("## 4.")[1].split("## 5.")[0] and "样本外窗内" in text.split("## 4.")[1].split("## 5.")[0]  # 切片整个落在样本外窗内：只列样本外窗内的行
    script = REPO_ROOT / "scripts" / "report_phase15_5m_coverage.py"
    sys.path.insert(0, str(script.parent))
    try:
        coverage_cli = __import__("report_phase15_5m_coverage")
    finally:
        sys.path.pop(0)
    folder = tmp_path / "reports"
    (folder / coverage_cli.REPORT_DIR).mkdir(parents=True)
    saved = folder / coverage_cli.REPORT_DIR / coverage_cli.STEM
    Path(f"{saved}.json").write_text(json.dumps(full, ensure_ascii=False), encoding="utf-8")
    Path(f"{saved}.md").write_text(text, encoding="utf-8")
    assert coverage_cli.check_report(folder) == (True, "一致") and coverage_cli.main(["--check", "--root", str(folder)]) == 0
    Path(f"{saved}.md").write_text(text.replace("| 3 |", "| 4 |", 1), encoding="utf-8")
    assert coverage_cli.check_report(folder) == (False, "不一致") and coverage_cli.main(["--check", "--root", str(folder)]) == 1
    assert coverage_cli.shown(str(REPO_ROOT / "outputs" / "x"), REPO_ROOT) == "outputs/x" and coverage_cli.shown("E:/elsewhere/y", REPO_ROOT) == "E:/elsewhere/y"


def test_grid_reader_asserts_the_seal_and_rejects_damaged_products(tmp_path: Path):
    dense = SimpleNamespace(symbols=SYMBOLS, start=DAY - timedelta(hours=48), n_hours=144)

    def write(stamps: list[datetime], mask: int = 1, folder: str = "g") -> Path:
        root = tmp_path / folder
        frame = pl.DataFrame({
            "symbol": [SYMBOLS[0]] * len(stamps), "timestamp": pl.Series(stamps).cast(pl.Datetime("ms", "UTC")),
            **{name: [1.0] * len(stamps) for name in GRID_VALUE_COLUMNS}, **{name: pl.Series([mask] * len(stamps), dtype=pl.UInt8) for name in GRID_MASK_COLUMNS},
        })
        ax.write_monthly(frame, root / ax.GRID_SUBDIR, file_name=ax.GRID_FILE)
        return root

    kw = dict(symbols=np.array([0, 1]), start=dense.start, end=dense.start + timedelta(hours=143), sealed_from=DEV_SEALED_FROM)
    with pytest.raises(FileNotFoundError, match="build_p15_5m_grid"):
        g5.load_grid_5m(tmp_path / "missing", dense, **kw)
    root = write([DAY, DAY + timedelta(minutes=5)])
    with pytest.raises(ValueError, match="sealed_from"):
        g5.load_grid_5m(root, dense, **{**kw, "sealed_from": None})
    with pytest.raises(ValueError, match="封存"):
        g5.load_grid_5m(root, dense, **{**kw, "sealed_from": DAY + timedelta(minutes=5)})
    grid = g5.load_grid_5m(root, dense, **kw)
    assert grid.n_rows == 2 and grid.keys.tolist() == [48 * 12, 48 * 12 + 1] and grid.n_slots == 144 * 12
    assert (grid.values == 1.0).all() and (grid.masks == 1).all() and grid.info["n_symbols"] == 1
    blank = g5.load_grid_5m(write([DAY], mask=0, folder="blank"), dense, **kw)
    assert (blank.values == 0).all() and (blank.masks == 0).all()  # 掩码为 0 的槽位数值固定是 0
    for bad, message in (
        (write([DAY, DAY + timedelta(minutes=7)], folder="off"), "5 分钟边界"), (write([DAY, DAY], folder="dup"), "多行"),
        (write([DAY], mask=2, folder="mask"), "0 / 1"), (write([DAY + timedelta(hours=200)], folder="late"), "越出读取窗口"),
    ):
        with pytest.raises(ValueError, match=message):
            g5.load_grid_5m(bad, dense, **kw)
    with pytest.raises(ValueError, match="没有样本表涉及"):
        g5.load_grid_5m(root, dense, **{**kw, "symbols": np.array([5])})


def test_synthetic_grid_follows_the_valid_hours_and_the_hour_mask_rule():
    valid = np.ones((2, 96), dtype=bool)
    valid[1, 10] = False
    dense = SimpleNamespace(symbols=SYMBOLS, start=DAY - timedelta(hours=48), n_hours=96, valid=valid)
    grid = g5.synthetic_grid_5m(dense, np.array([0, 1]))
    assert set((grid.keys // g5.KEY_STRIDE).tolist()) == {1}  # 排序后下标 0 能被 7 整除：每小时只有 5 条记录，整小时屏蔽、不出行
    assert (np.diff(grid.keys) > 0).all() and grid.masks.any(axis=1).all() and (grid.values[grid.masks == 0] == 0).all()
    slots = grid.keys % g5.KEY_STRIDE
    hour_11 = slots // 12 == 11  # 第 10 个小时缺线：第 11 个小时的第一个槽没有上一条记录，差分通道屏蔽
    assert grid.masks[hour_11 & (slots % 12 == 0), 0].sum() == 0 and grid.masks[hour_11 & (slots % 12 == 0), 1].sum() == 1
    assert grid.masks[hour_11 & (slots % 12 == 1), 0].sum() == 1 and grid.info["source"] == "synthetic"


def _dual_data(seed: int = 3, n: int = 420) -> tuple:
    rng = np.random.default_rng(seed)
    seq = rng.normal(size=(n, 6, 168)).astype(np.float32)
    seq[:, 5, :] = 1.0
    seq[:40, 5, -10:] = 0.0
    minute = np.zeros((n, 8, 288), dtype=np.float32)
    present = rng.random((n, 1, 288)) > 0.3
    minute[:, :4] = rng.normal(size=(n, 4, 288)) * present
    minute[:, 4:] = present.astype(np.float32)
    minute[:50, 4:] = 0.0  # 前 50 行整窗全屏蔽
    tab = rng.normal(size=(n, 28))
    tab[:20, 3] = np.nan
    signal = 0.3 * minute[:, 0, -1] + 0.2 * np.nan_to_num(tab[:, 0])
    main = signal + rng.normal(scale=0.05, size=n)
    aux = {name: rng.normal(size=n) * 0.2 + signal * 0.1 for name in mlp.AUX_NAMES}
    idx = np.arange(n)
    return seq, minute, tab, main, aux, idx[:280], idx[280:350], idx[350:]


def _dual_fit(parts, seed: int = 11, params: dict[str, Any] | None = None, **flags: Any):
    spec = dataclasses.replace(dual.DualParams(), max_epochs=2, patience=2, device="cpu", **(params or {}))
    return dual.fit_predict_dual(*parts, spec, seed, label_clip=0.25, table_clip=5.0, **flags)


@needs_torch  # 没装 torch 的环境（Linux 核验）里跳过：用例体里才导入 torch，模块级 try 兜不住
def test_dual_tcn_param_count_matches_trainable_tensors_and_the_locked_range():
    import torch

    assert dual.param_count() == 111_405 and dual.PARAM_RANGE == (100_000, 150_000) and dual.RECEPTIVE_FIELD_MINUTE >= g5.WINDOW_SLOTS
    assert (dual.RECEPTIVE_FIELD_HOUR, dual.RECEPTIVE_FIELD_MINUTE, dual.N_HEADS) == (125, 509, 5)
    for spec in (dual.DualParams(), dual.DualParams(channels_hour=44, fusion=64), dual.DualParams(channels_minute=40, fusion=80)):
        torch.manual_seed(0)
        assert dual.trainable_params(dual.build_dual(spec)) == dual.param_count(spec)  # 闭式 = 实际可训练张量元素总数
    for bad in ({"channels_hour": 100}, {"channels_minute": 6}, {"fusion": 4}, {"batch_size": 250, "accum_steps": 3}, {"minute_view": "s2"}, {"accum_steps": 0}):
        with pytest.raises(ValueError):
            dual.DualParams(**bad)


@needs_torch  # 没装 torch 的环境（Linux 核验）里跳过：用例体里才导入 torch，模块级 try 兜不住
def test_dual_tcn_minute_branch_is_hard_zero_when_the_window_is_fully_masked():
    import torch

    torch.manual_seed(0)
    model, rng = dual.build_dual(dual.DualParams()).eval(), np.random.default_rng(0)
    hour, table = rng.normal(size=(3, 6, 168)).astype(np.float32), rng.normal(size=(3, 28)).astype(np.float32)
    hour[:, 5, :] = 1.0
    zero = np.zeros((3, 8, 288), dtype=np.float32)
    garbage = zero.copy()
    garbage[:, :4] = rng.normal(size=(3, 4, 288))  # 数值非零但掩码全 0：同样视为整窗全屏蔽（S0 的输入正是全 0）
    present = zero.copy()
    present[:, 4:, 100] = 1.0
    with torch.no_grad():
        outputs = [model(*(torch.from_numpy(part) for part in (hour, minute, table))) for minute in (zero, garbage, present)]
    assert torch.equal(outputs[0], outputs[1]) and not torch.equal(outputs[0], outputs[2])


@pytest.mark.slow
def test_dual_tcn_trains_deterministically_with_the_g2p_recipe():
    parts = _dual_data()
    out = _dual_fit(parts, curves=True)
    info = out.info
    assert out.pred_test.shape == (70,) and np.isfinite(out.pred_test).all() and (info["n_params"], info["n_features"]) == (111_405, 28)
    assert info["n_empty_minute_window"] == {"fit": 50, "val": 0, "test": 0} and info["minute_view"] == "raw"
    assert info["n_epochs"] <= 2 and all(entry["val"]["main_loss"] == entry["val_loss"] for entry in info["history"])  # 同口径曲线 = 早停量
    assert info["curve_best"]["epoch"] == info["best_epoch"] and info["curve_best"]["fit"]["n_main"] == 280
    assert set(info["curve_best"]["fit"]["aux_losses"]) == set(mlp.AUX_NAMES) and info["all_nan_columns"] == []
    # 工程提速（2026-12-17）：输入不再常驻显存；拟合段曲线只在恢复最优权重之后算一次（逐轮里只有最优轮这一个点），与同轮的验证曲线同一份权重
    assert "resident" not in info and info["accum_steps"] == 1 and info["device"] == "cpu"
    assert (info["pin_memory"], info["mixed_precision"], info["cudnn_benchmark"], info["deterministic"], info["eval_batch"]) == (False, False, False, True, 512)
    assert [entry["epoch"] for entry in info["history"] if "fit" in entry] == [info["best_epoch"]]
    assert info["history"][info["best_epoch"] - 1]["fit"] == info["curve_best"]["fit"] and info["history"][info["best_epoch"] - 1]["val"] == info["curve_best"]["val"]
    assert info["n_minute_skipped_batches"]["fit"] == 0 and info["n_minute_skipped_batches"]["fit_total"] == 2 * info["n_epochs"]
    again = _dual_fit(parts)
    assert np.array_equal(out.pred_test, again.pred_test) and info["target_stats"] == again.info["target_stats"]
    assert not np.array_equal(out.pred_test, _dual_fit(parts, seed=12).pred_test)
    accumulated = _dual_fit(parts, params={"accum_steps": 2})  # 梯度累积：等效批量仍是 256，结果确定、但与不累积不同
    assert accumulated.info["accum_steps"] == 2 and np.array_equal(accumulated.pred_test, _dual_fit(parts, params={"accum_steps": 2}).pred_test)
    assert not np.array_equal(accumulated.pred_test, out.pred_test)
    with pytest.raises(ValueError, match="分钟分支输入须是"):
        dual.fit_predict_dual(parts[0], parts[1][:-1], *parts[2:], dual.DualParams(), 11, label_clip=0.25, table_clip=5.0)
    with pytest.raises(ValueError, match="辅助标签"):
        dual.fit_predict_dual(parts[0], parts[1], parts[2], parts[3], None, *parts[5:], dual.DualParams(), 11, label_clip=0.25, table_clip=5.0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="需要 CUDA")
@pytest.mark.slow
def test_dual_tcn_cuda_path_uses_amp_and_pinned_batches_and_restores_the_process_flags():
    import torch

    def flags() -> tuple[bool, ...]:
        return (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, torch.are_deterministic_algorithms_enabled(),
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)

    parts, before = _dual_data(), None
    before = flags()
    spec = dataclasses.replace(dual.DualParams(), max_epochs=2, patience=2, device="cuda")
    out = dual.fit_predict_dual(*parts, spec, 42, label_clip=0.25, table_clip=5.0, curves=True)
    info = out.info
    assert np.isfinite(out.pred_test).all() and flags() == before  # 进程级的 torch 开关在函数结束时恢复，别的模型不受影响
    assert (info["pin_memory"], info["mixed_precision"], info["cudnn_benchmark"], info["deterministic"], info["eval_batch"]) == (True, True, True, False, 512)
    assert info["n_minute_skipped_batches"] == {"fit": 0, "fit_total": 2 * info["n_epochs"]} and info["curve_best"]["fit"]["n_main"] == 280
    plain = dual.fit_predict_dual(*parts, dataclasses.replace(spec, mixed_precision=False, cudnn_benchmark=False, deterministic=True), 42, label_clip=0.25, table_clip=5.0)
    assert (plain.info["mixed_precision"], plain.info["cudnn_benchmark"], plain.info["deterministic"]) == (False, False, True) and flags() == before
    assert np.isfinite(plain.pred_test).all()
    again = dual.fit_predict_dual(*parts, spec, 42, label_clip=0.25, table_clip=5.0)
    assert np.allclose(again.pred_test, out.pred_test, rtol=1e-3, atol=1e-4)  # 种子固定：bf16 + 非确定性算法下同进程复跑只有浮点末位级差异


@pytest.mark.slow
def test_dual_tcn_skips_the_minute_branch_for_s0_and_all_empty_batches():
    import torch

    torch.manual_seed(0)
    raw, rng = dual.build_dual(dual.DualParams()).eval(), np.random.default_rng(0)
    zero_view = dual.build_dual(dual.DualParams(minute_view=g5.VIEW_ZERO)).eval()
    zero_view.load_state_dict(raw.state_dict())  # 同一份权重，只差视图
    hour, table = rng.normal(size=(6, 6, 168)).astype(np.float32), rng.normal(size=(6, 28)).astype(np.float32)
    hour[:, 5, :] = 1.0
    minute = np.zeros((6, 8, 288), dtype=np.float32)
    minute[:, :4] = rng.normal(size=(6, 4, 288))
    minute[:, 4:] = 1.0
    minute[:3, 4:] = 0.0  # 前 3 行整窗全屏蔽
    hour_t, minute_t, table_t = (torch.from_numpy(part) for part in (hour, minute, table))
    calls: list[bool] = []  # 分钟分支每被前向一次记一笔（True = S0 模型的那一个）
    handles = [model.minute.register_forward_hook(lambda module, inputs, output, is_zero=model is zero_view: calls.append(is_zero)) for model in (raw, zero_view)]

    def expected(model, rep_minute: "torch.Tensor") -> "torch.Tensor":
        z = model.drop(torch.nn.functional.gelu(model.norm(model.fusion(torch.cat([model.hour(hour_t, hour_t[:, 5, :]), rep_minute, table_t], dim=1)))))
        return torch.cat([head(z) for head in model.heads], dim=1)

    with torch.no_grad():
        present = minute_t[:, g5.N_GRID_VALUES :, :].amax(dim=1)
        computed = raw.minute(minute_t, present) * (present.amax(dim=1) > 0).unsqueeze(1).to(torch.float32)  # 原式：整窗全屏蔽的行乘 0
        zeros = torch.zeros((6, 2 * raw.minute_channels))
        mixed, empty = raw(hour_t, minute_t, table_t), raw(hour_t[:3], minute_t[:3], table_t[:3])  # 混合批走原路径；整批全空自动短路
        s0, forced = zero_view(hour_t, minute_t, table_t), raw(hour_t, minute_t, table_t, minute_empty=True)  # S0 的视图；调用方声明的整批全空
    for handle in handles:
        handle.remove()
    assert calls == [False, False]  # 只有「原式」里的手动调用与混合批：整批全空 / S0 / 声明全空的三次前向都没有碰分钟分支
    close = lambda a, b: torch.allclose(a, b, rtol=1e-5, atol=1e-6)  # noqa: E731  批大小不同时卷积核的求和次序不同，只有浮点末位差异
    assert torch.equal(mixed, expected(raw, computed)) and close(empty, expected(raw, computed)[:3])  # 逐行独立：前 3 行即整批全空的结果
    assert torch.equal(s0, expected(zero_view, zeros)) and torch.equal(forced, expected(raw, zeros))
    assert close(s0[:3], mixed[:3]) and np.isfinite(s0.numpy()).all()  # S0 与「原路径下整窗全屏蔽的行」是同一个数
    parts = _dual_data()
    plain = _dual_fit(parts)
    total = 2 * plain.info["n_epochs"]  # 拟合段 280 行、微批 256：每轮 2 个微批
    assert plain.info["n_minute_skipped_batches"] == {"fit": 0, "fit_total": total}  # 50 个空窗样本分散在微批里，没有整批全空的微批
    all_empty = list(parts)
    all_empty[1] = parts[1].copy()
    all_empty[1][:, g5.N_GRID_VALUES :] = 0.0
    s0_fit, empty_fit = _dual_fit(parts, params={"minute_view": g5.VIEW_ZERO}), _dual_fit(tuple(all_empty))
    assert s0_fit.info["n_minute_skipped_batches"] == {"fit": total, "fit_total": total} and s0_fit.info["minute_view"] == g5.VIEW_ZERO
    assert empty_fit.info["n_minute_skipped_batches"] == {"fit": total, "fit_total": total} and empty_fit.info["minute_view"] == g5.VIEW_RAW
    assert np.isfinite(s0_fit.pred_test).all() and np.isfinite(empty_fit.pred_test).all()


@pytest.mark.slow
def test_dual_tcn_fit_curve_is_computed_once_at_the_best_weights(monkeypatch):
    parts, seen = _dual_data(), []
    origin = dual._predict

    def counted(model, hour, minute, table, device, batch=dual.EVAL_BATCH, empty=None):
        seen.append(int(hour.shape[0]))
        return origin(model, hour, minute, table, device, batch, empty)

    monkeypatch.setattr(dual, "_predict", counted)
    plain = _dual_fit(parts)
    n_fit, n_val, n_test = plain.info["n_fit"], plain.info["n_val"], plain.info["n_test"]
    assert seen.count(n_fit) == 0 and seen == [n_val] * plain.info["n_epochs"] + [n_test]  # 不开曲线：拟合段从不前向；验证段每轮一次（早停）
    seen.clear()
    curved = _dual_fit(parts, curves=True)
    assert np.array_equal(curved.pred_test, plain.pred_test)  # 曲线开关不改任何训练数值
    assert seen == [n_val] * curved.info["n_epochs"] + [n_test, n_fit, n_val]  # 拟合段只在恢复最优权重之后前向一次


# ======================================================================================
# 五、第二批三份配置与端到端
# ======================================================================================
@pytest.mark.parametrize("stem", list(BATCH2))
def test_batch2_configs_register_only_their_differences(stem: str):
    view = BATCH2[stem]
    cfg, base = load_config(AI_DIR / f"{stem}.yaml"), load_config(AI_DIR / "p14_g2_p.yaml")
    params = ai.load_params(cfg)
    flat, flat_base = flat_config(cfg), flat_config(base)
    diff = {key for key in set(flat) | set(flat_base) if flat.get(key) != flat_base.get(key)}
    assert diff - {"run.name", "run.fold_cache", "data.grid_5m_dir", "diagnostics.training_curves"} <= {"model.kind", "model.params.hidden1", "model.params.hidden2"} | {
        key for key in diff if key.startswith("model.params.")
    } and {"model.kind", "data.grid_5m_dir", "run.fold_cache", "diagnostics.training_curves"} <= diff
    shared = ("model.params.dropout", "model.params.lr", "model.params.weight_decay", "model.params.batch_size", "model.params.max_epochs",
              "model.params.patience", "model.params.grad_clip", "model.params.smooth_l1_beta", "model.params.aux_weight", "model.params.device")
    assert all(flat[key] == flat_base[key] for key in shared)  # 训练超参与 G2-P 逐键相同
    for section in ("trading", "cost", "universe", "folds", "window"):
        assert cfg[section] == base[section], section
    assert {key: value for key, value in cfg["diagnostics"].items() if key != "training_curves"} == base["diagnostics"]  # 诊断段只多打开同口径曲线
    assert cfg["diagnostics"]["training_curves"] is True and "resident_limit_mb" not in cfg["model"]["params"]
    assert params.model_kind == ai.TCN_DUAL == dual.TCN_DUAL and params.model_params == dataclasses.replace(dual.DualParams(), minute_view=view)
    assert params.n_table_features == 28 and params.n_extended == () and not params.window.extended_features and params.aux_panel_dir is None
    assert params.grid_5m_dir == REPO_ROOT / "outputs" / "p15_dev_5m_grid" and params.fold_cache and params.training_curves and params.phase15
    speed = params.model_params  # 工程提速（研发团队 2026-12-17）：三组统一的执行口径登记在 model.params 里
    assert speed.mixed_precision and speed.cudnn_benchmark and not speed.deterministic and dual.EVAL_BATCH == 512
    assert params.sealed_from == DEV_SEALED_FROM and params.data_end < DEV_SEALED_FROM
    assert params.rules.calibration is None and params.rules.crash_guard is None  # 决策规则固定为 D0
    assert dual.param_count(params.model_params) == 111_405 and "111,405" in params.model_detail() and g5.VIEW_LABELS[view] in params.model_detail()
    # 阶段二十四 Track 1B 在 tcn_dual 之后登记了 mlp_cs_attn（横截面注意力），阶段二十八 Track 3 又登记了 mlp_multiscale（原生多尺度网络）：
    # 它们是 MODEL_KINDS 里晚于阶段十五-B 的模型类别；阶段三十的登记断言锁定了 mlp_film_ctx 的末位，阶段三十二的两个新架构插在它之前
    assert ai.MODEL_KINDS[-6:] == (ai.TCN_DUAL, ai.CS_ATTN, "mlp_multiscale", "mlp_asym_ls", "tcn_ca", "mlp_film_ctx")  # 阶段三十追加 mlp_film_ctx；阶段三十二插入 mlp_asym_ls / tcn_ca
    assert ai.PARAM_KINDS == (*ai.MLP_KINDS, ai.TCN_DUAL, ai.CS_ATTN, "mlp_multiscale", "mlp_asym_ls", "tcn_ca", "mlp_film_ctx")  # 阶段三十 / 三十二登记（参数量另与逐折登记核对）
    assert ai.PHASE15_DATA_KEYS == ("grid_5m_dir",)
    assert T10.INDEP_MODULES >= {"grid_5m.py", "models_tcn_dual.py"} and T9.INDEP_MODULES == T10.INDEP_MODULES
    assert ai.fold_code_modules(ai.TCN_DUAL) == ("models_tcn_dual.py", "models_tcn.py", "grid_5m.py", "dataset.py", "universe.py")
    assert ai.fold_code_modules(mlp.MLP_MULTITASK) == ("models_mlp.py", "dataset.py", "universe.py")
    assert ai.fold_code_modules(ai.TCN) == ("models_tcn.py", "dataset.py", "universe.py")
    assert all((REPO_ROOT / "src" / "indep_ai" / name).exists() for name in ai.fold_code_modules(ai.TCN_DUAL))
    resolved = yaml.safe_load(ai.snapshot(cfg, params))["resolved"]
    assert str(resolved["data"]["grid_5m_dir"]).replace("\\", "/").endswith("outputs/p15_dev_5m_grid")
    assert resolved["run"]["fold_cache"] is True and resolved["model"]["minute_view"] == view
    assert (resolved["model"]["mixed_precision"], resolved["model"]["cudnn_benchmark"], resolved["model"]["deterministic"]) == (True, True, False)
    missing = copy.deepcopy(cfg)
    missing["data"].pop("grid_5m_dir")
    with pytest.raises(ValueError, match="grid_5m_dir"):
        ai.load_params(missing)
    wrong = copy.deepcopy(load_config(AI_DIR / "p15_m1_mlp_192.yaml"))
    wrong["data"]["grid_5m_dir"] = "outputs/p15_dev_5m_grid"
    with pytest.raises(ValueError, match="只对 model.kind: tcn_dual"):
        ai.load_params(wrong)
    too_wide = copy.deepcopy(cfg)
    too_wide["model"]["params"]["channels_hour"] = 100
    with pytest.raises(ValueError, match="100,000"):
        ai.load_params(too_wide)


@pytest.fixture(scope="module")
def dual_world():
    params = ai.smoke_params(ai.load_params(load_config(AI_DIR / "p15_s2_tcn_dual_raw.yaml")))
    return ai.build_world(params, smoke=True), params


@pytest.mark.slow
def test_dual_smoke_world_carries_a_synthetic_grid_and_fingerprints_it(dual_world):
    world, params = dual_world
    assert world.grid is not None and world.grid.info["source"] == "synthetic" and world.info["grid_5m"]["source"] == "synthetic"
    before, saved = ai.world_fingerprint(world, params), world.grid.values[0, 0]
    world.grid.values[0, 0] = saved + 1.0  # 网格数组也是模型输入：变了指纹就变
    assert ai.world_fingerprint(world, params) != before
    world.grid.values[0, 0] = saved
    assert ai.world_fingerprint(world, params) == before


@pytest.mark.slow
def test_views_differ_only_through_the_minute_branch(dual_world):
    world, smoke = dual_world
    outs = {
        view: ai.fit_fold(world, dataclasses.replace(smoke, model_params=dataclasses.replace(smoke.model_params, minute_view=view)), 0, 42)
        for view in g5.VIEWS
    }
    assert not np.array_equal(outs["zero"][1], outs["hour_mean"][1]) and not np.array_equal(outs["raw"][1], outs["hour_mean"][1])
    zero = outs["zero"][2]
    assert zero["minute_view"] == "zero" and (zero["n_params"], zero["n_features"]) == (111_405, 28)
    assert zero["n_empty_minute_window"] == {"fit": zero["n_fit"], "val": zero["n_val"], "test": zero["n_test"]}  # S0：每个窗口都全屏蔽
    assert outs["raw"][2]["n_empty_minute_window"]["test"] < outs["raw"][2]["n_test"] and outs["raw"][3] is None


@pytest.mark.parametrize("stem", list(BATCH2))
@pytest.mark.slow
def test_batch2_configs_smoke_end_to_end(stem: str):
    view = BATCH2[stem]
    cfg = copy.deepcopy(load_config(AI_DIR / f"{stem}.yaml"))
    cfg["run"].update(output_dir="p15_dual_unused", reports_dir="p15_dual_unused", seeds=[42, 1042, 2042], ensemble_groups=[[42, 1042, 2042]])
    summary = ai.run_indep_ai(cfg, smoke=True, save=False, console=quiet())
    assert summary["smoke"] and summary["stage"] == ai.STAGE_P15 and summary["model"]["kind"] == ai.TCN_DUAL
    assert (summary["model"]["n_features"], summary["model"]["n_params"]) == (28, 111_405) and "111,405" in summary["model"]["detail"]
    branch = summary["minute_branch"]
    assert branch["view"] == view and branch["n_params_by_branch"] == {"hour": 49_480, "minute": 44_640, "fusion_and_heads": 17_285}
    assert branch["receptive_fields"] == {"hour_hours": 125, "minute_slots": 509} and branch["grid"]["source"] == "synthetic"
    assert (branch["accum_steps"], branch["batch_size"]) == (1, 256)
    for group in summary["runs"].values():
        for folds in group["training"]["members"].values():
            for row in folds:
                assert (row["n_params"], row["n_features"], row["minute_view"]) == (111_405, 28, view)
                assert row["curve"]["best_epoch"] == row["best_epoch"] and row["curve"]["best"]["fit"]["n_main"] == row["n_fit"]  # 拟合段曲线只在最优轮
                assert [k for k, value in enumerate(row["curve"]["fit_main"]) if value is not None] == [row["best_epoch"] - 1]
                assert all(value is not None for value in row["curve"]["val_main"])  # 验证段曲线逐轮都有
                if view == "zero":
                    assert row["n_empty_minute_window"] == {"fit": row["n_fit"], "val": row["n_val"], "test": row["n_test"]}
                else:
                    assert row["n_empty_minute_window"]["test"] < row["n_test"]
    assert summary["training_curves"]["n_runs"] == 3 * len(summary["folds"]) and "curve_best" in summary["training_curves"]["basis"]
    assert summary["unestimatable_columns"]["columns"] == []
    assert branch["execution"] == {"mixed_precision": True, "cudnn_benchmark": True, "deterministic": False, "eval_batch": dual.EVAL_BATCH}
    skipped = branch["n_minute_skipped_batches"]
    assert (skipped["fit"] == skipped["fit_total"] > 0) if view == "zero" else (0 <= skipped["fit"] <= skipped["fit_total"] and skipped["fit_total"] > 0)
    markdown = rp.summary_markdown(summary)
    TABLES_WELL_FORMED(markdown)
    assert "分钟分支" in markdown and "同口径训练曲线" in markdown and "无法估计的附加列" in markdown
    assert "阶段十五-B" in "\n".join(rp.summary_header(summary)) and not (REPO_ROOT / "p15_dual_unused").exists()


# ======================================================================================
# 六、横向对比（规格书第 4 节）：伪造入库树上的手算核对、拒绝路径、入口脚本与入库复现
# ======================================================================================
P15_MADE = {  # 每场构造：三组净夏普目标（中位即全窗跨组中位）、近期子时代净夏普目标、年化换手、LUNA 切片净收益、与规则相关性的 β、主任务验证损失
    "G2-0": {"sharpe": (0.90, 0.963, 1.02), "recent": 1.286, "turnover": 66.9 / 12, "luna": -0.08, "beta": 0.05, "val": 0.85},
    "M0": {"sharpe": (1.02, 1.040, 1.06), "recent": 0.641, "turnover": 126.7 / 12, "luna": -0.06, "beta": 0.05, "val": 0.80},
    "M1": {"sharpe": (1.10, 1.20, 1.30), "recent": 0.70, "turnover": 9.0, "luna": -0.05, "beta": 0.05, "val": 0.75},
    "M2": {"sharpe": (1.15, 1.22, 1.35), "recent": 0.72, "turnover": 9.5, "luna": -0.05, "beta": 0.05, "val": 0.74},
    "A0": {"sharpe": (1.03, 1.06, 1.08), "recent": 0.66, "turnover": 10.6, "luna": -0.06, "beta": 0.05, "val": 0.79},
    "A1": {"sharpe": (1.12, 1.25, 1.33), "recent": 0.75, "turnover": 9.2, "luna": -0.05, "beta": 0.05, "val": 0.755},
    "S0": {"sharpe": (0.95, 1.00, 1.10), "recent": 0.60, "turnover": 11.0, "luna": -0.07, "beta": 0.05, "val": 0.78},
    "S1": {"sharpe": (1.05, 1.08, 1.12), "recent": 0.65, "turnover": 11.2, "luna": -0.07, "beta": 0.05, "val": 0.77},
    "S2": {"sharpe": (1.25, 1.30, 1.34), "recent": 0.95, "turnover": 6.0, "luna": -0.04, "beta": 0.05, "val": 0.76},
}
LANDED_P15 = REPO_ROOT / "reports" / "indep_ai" / "phase15b_mlp_5m" / "comparison.json"


def _p15_series(rng: np.random.Generator, spec: dict[str, Any], rule: dict[str, float], target: float) -> list[float]:
    """三个子时代各加常数漂移，使近期（2023-12 ~ 2026-05）与全窗的净夏普分别等于登记的目标（LUNA 窗口固定为切片净收益）。"""
    days = [day.strftime("%Y-%m-%d") for day in T14.P14_DAYS]
    raw = np.array([spec["beta"] * rule.get(day, 0.0) + rng.normal(0.0, 0.01) for day in days])
    window = [k for k, day in enumerate(days) if "2022-05-07" <= day <= "2022-05-18"]
    raw[window] = (1.0 + spec["luna"]) ** (1.0 / len(window)) - 1.0
    near = np.array([day >= "2023-12-01" for day in days])

    def hit(values: np.ndarray, mask: np.ndarray, target: float, *, on_full: bool) -> None:
        low, high = -0.05, 0.05
        for _ in range(200):
            mid = 0.5 * (low + high)
            shifted = values.copy()
            shifted[mask] += mid
            if bt.sharpe_of(shifted if on_full else shifted[mask]) < target:
                low = mid
            else:
                high = mid
        values[mask] += 0.5 * (low + high)

    hit(raw, near, spec["recent"], on_full=False)
    hit(raw, ~near, target, on_full=True)
    return raw.tolist()


def _p15_params(code: str) -> dict[str, Any]:
    spec = cp.P15_SPECS[code]
    if spec["kind"] == dual.TCN_DUAL:
        return {**dataclasses.asdict(dual.DualParams()), "minute_view": spec["view"]}
    return {**cp.P14_MLP_PARAMS_LOCKED, **{key: spec[key] for key in cp.P15_WIDTH_KEYS}} if spec["kind"] == "mlp_multitask" else {"objective": "huber"}


def _p15_summary(code: str, run_id: str, series: dict[str, list[float]], spec: dict[str, Any]) -> dict[str, Any]:
    days = [day.strftime("%Y-%m-%d") for day in T14.P14_DAYS]
    kind = cp.P15_SPECS[code]["kind"]
    runs = {}
    for group, values in series.items():
        sharpe = float(bt.sharpe_of(np.asarray(values)))
        tag_blocks = {}
        for tag, factor in (("0.0500%", 0.9), ("0.0800%", 1.0), ("0.1000%", 1.15), ("0.1500%", 1.35), ("maker", 0.8)):
            level = T14._p14_level(sharpe * factor, spec["turnover"])
            level["metrics"]["worst_month"] = -0.02 * sharpe * factor
            tag_blocks[tag] = level
        tag_blocks["0.0800%"].update(daily_dates=days, daily_returns=list(values))
        members = {
            str(seed): [
                {"fold": k, "best_epoch": 1 if (k + seed) % 7 == 0 else 5, "n_epochs": 11, "val_loss": spec["val"] + 0.01 * (k % 5 - 2), "seconds": 1.0 + 0.1 * k,
                 "peak_gpu_mb": 69.0, "peak_rss_mb": 100.0, "device": "cuda", "n_fit": 1000, "n_val": 100, "n_test": 100}
                for k in range(21)
            ]
            for seed in cp.P11_LOCKED_GROUPS[int(group[1:]) - 1]
        }
        runs[group] = {
            "levels": tag_blocks, "phases": {}, "diagnostics": {"global": {"rank_ic": {"mean_rank_ic": 0.05, "icir": 0.2, "n_periods": 10}}},
            "training": {"folds": [], "members": members},
        }
    phases = {str(hour): {"metrics": {"sharpe": {"median": 1.0, "min": 0.9, "max": 1.1}}} for hour in bt.PHASE_HOURS}
    summary = {
        "run_id": run_id, "run_name": run_id, "smoke": False, "stage": ai.STAGE_P15, "seeds": list(series), "median_seed": "g2",
        "window": {"oos_start": "2021-03-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "panel_end": "2026-05-31T23:00:00+00:00",
                   "n_days": len(days), "n_folds": 21},
        "cost": {"order": ["0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker"], "base_tag": "0.0800%"}, "phase_order": [str(hour) for hour in bt.PHASE_HOURS],
        "model": {"kind": kind, "label": code, "detail": "fixture", "n_params": cp.P15_SPECS[code].get("n_params"), "params": _p15_params(code),
                  "n_features": cp.P15_SPECS[code].get("n_features")},
        "aggregate": {"levels": {tag: {"metrics": {"sharpe": 0.0}} for tag in ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker")},
                      "phases": phases, "diagnostics": {}, "yearly": []},
        "runs": runs,
        "mapping": {"decision_hours": 24, "signal_mode": "cs_demean", "weight_state_mode": "mtm", "net_exposure_cap": 0.2, "portfolio_vol_target_ann": 0.15},
        "label_mode": "cs_residual", "funding_filter": {"cap": 0.0008, "window_hours": 24, "hold_hours": 24, "fixed_across_cost_levels": True},
        "ensemble": {"averaging": "raw_equal_weight", "n_groups": 3, "groups": [
            {"id": group, "seeds": list(cp.P11_LOCKED_GROUPS[i]), "members": [{"seed": s, "source": None, "n_predictions": 100, "rank_ic": 0.05}
                                                                           for s in cp.P11_LOCKED_GROUPS[i]]}
            for i, group in enumerate(T14.P14_GROUPS)]},
        "reused_predictions_from": None, "calibration": None,
        "upgrade": {"train_pool": None, "crash_guard": None, "extended_features": None, "label_mode": "cs_residual", "blend": None},
    }
    if code in cp.P15_BATCH1 or cp.P15_SPECS[code]["kind"] == dual.TCN_DUAL:  # 第一批逐轮记录；第二批只在最优权重上记（都有同口径曲线汇总）
        stat = lambda value: {"median": value, "min": value - 0.01, "max": value + 0.01, "median_seed": value}  # noqa: E731
        summary["training_curves"] = {
            "n_runs": 189, "max_epochs": 30, "basis": "fixture", "median_fit_main": stat(spec["val"] - 0.05), "median_val_main": stat(spec["val"]),
            "median_gap_val_minus_fit": stat(0.05),
        }
    if cp.P15_SPECS[code].get("micro"):
        summary["unestimatable_columns"] = {"columns": [], "by_fold": {}, "rule": "fixture"}
    if kind == dual.TCN_DUAL:
        spec_dual = dual.DualParams()
        hour = dual.branch_param_count(spec_dual.channels_hour, ai.N_CHANNELS, len(dual.DILATIONS_HOUR))
        minute = dual.branch_param_count(spec_dual.channels_minute, g5.N_GRID_CHANNELS, len(dual.DILATIONS_MINUTE))
        summary["minute_branch"] = {
            "view": cp.P15_SPECS[code]["view"], "view_label": "fixture",
            "n_params_by_branch": {"hour": hour, "minute": minute, "fusion_and_heads": dual.param_count() - hour - minute},
            "receptive_fields": {"hour_hours": dual.RECEPTIVE_FIELD_HOUR, "minute_slots": dual.RECEPTIVE_FIELD_MINUTE}, "grid": {},
            "n_empty_minute_window": {"fit": 45148, "val": 0, "test": 0}, "accum_steps": 1, "batch_size": 256,
            "execution": {"mixed_precision": True, "cudnn_benchmark": True, "deterministic": False, "eval_batch": dual.EVAL_BATCH},
            "n_minute_skipped_batches": {"fit": 378 if code == "S0" else 40, "fit_total": 378},
        }
    return summary


def _p15_snapshot(code: str) -> dict[str, Any]:
    spec, micro = cp.P15_SPECS[code], bool(cp.P15_SPECS[code].get("micro"))
    return {"config": {
        "run": {"name": cp.P15_RUNS[[c for c, _ in cp.P15_RUNS].index(code)][1]},
        "data": {"panel_dir": "outputs/p13a_dev_panels/panel", "end": "2026-05-31 23:00:00", "sealed_from": "2026-06-01 00:00:00",
                 **({"aux_panel_dir": cp.P13_AUX_DIR} if micro else {}), **({"grid_5m_dir": cp.P15_GRID_DIR} if spec["kind"] == dual.TCN_DUAL else {})},
        "model": {"kind": spec["kind"], "params": _p15_params(code)},
        "trading": {"entry_thresh": 0.0020, "exit_thresh": 0.0004, "rebalance_deadband": 0.03},
        "window": {"label_mode": "cs_residual", **({"extended_features": True, "extended_feature_groups": ["micro_5m"]} if micro else {})},
    }}


def _p15_tree(root: Path, *, coverage: bool = True) -> dict[str, Any]:
    rng = np.random.default_rng(15)
    # 规则序列先按原先的长度（到 2026-12-01）抽满再截到开发窗右端：随机流与各条模型序列和此前逐位相同；截断之后伪造的 T3 产物物理止于
    # 2026-05-31，阶段二十二-FIX P0-2 的来源核验（tests/landed_paths.py）才认它是开发窗内的产物
    near_days = [datetime(2023, 12, 1, tzinfo=UTC) + timedelta(days=k) for k in range((datetime(2026, 12, 1) - datetime(2023, 12, 1)).days)]
    near_nav = 1.0 + np.cumsum(rng.normal(0.0005, 0.01, len(near_days)))
    keep = sum(day < datetime(2026, 6, 1, tzinfo=UTC) for day in near_days)
    near_days, near_nav = near_days[:keep], near_nav[:keep]
    rule_dates = [day.strftime("%Y-%m-%d") for day in near_days]
    rule_folder = root / cp.DETAILS_DIR / cp.P13_RULE_RUN
    rule_folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": rule_dates, cp.NAV_COLUMN: near_nav}).write_csv(rule_folder / "daily_nav.csv")
    write_rule_source(root, cp.P13_RULE_RUN)
    (root / cp.RULE_DIR / cp.P13_RULE_RUN).mkdir(parents=True, exist_ok=True)
    (root / cp.RULE_DIR / cp.P13_RULE_RUN / "summary.json").write_text(json.dumps({
        "stress": [{"cost_one_way": 0.0008, "tag": "0.0800%", **{k: 0.1 for k in cp.METRIC_KEYS}}],
        "maker_stress": {"tag": "maker", **{k: 0.1 for k in cp.METRIC_KEYS}},
        "window": {"oos_start": "2023-12-01T00:00:00+00:00", "oos_end": "2026-05-31T23:00:00+00:00", "n_days": len(near_nav)},
        "config_line": "fixture", "metrics": {**{k: 0.1 for k in cp.METRIC_KEYS}, "total_return": float(near_nav[-1] - 1.0)}, "pillars": {}, "yearly": [],
    }), encoding="utf-8")
    rule = {day: value / prev - 1.0 for day, value, prev in zip(rule_dates[1:], near_nav[1:], near_nav[:-1], strict=True)}
    made = {}
    for code, run_id in cp.P15_RUNS:
        made[code] = {group: _p15_series(rng, P15_MADE[code], rule, target) for group, target in zip(T14.P14_GROUPS, P15_MADE[code]["sharpe"], strict=True)}
        folder = root / cp.AI_DIR / run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(_p15_summary(code, run_id, made[code], P15_MADE[code])), encoding="utf-8")
        (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_p15_snapshot(code), sort_keys=False), encoding="utf-8")
    if coverage:
        (root / cp.P15_COVERAGE).parent.mkdir(parents=True, exist_ok=True)
        (root / cp.P15_COVERAGE).write_text(json.dumps({"coverage": {
            "folds": {"train_4h": [{"fit": {"any": {"valid_ratio": 0.05 + 0.03 * k}}} for k in range(21)]},
            "selections": {"train_4h": {"slice_test": {"any": {"valid_ratio": 0.999}}}},
        }}), encoding="utf-8")
    return {"made": made, "rule": rule}


@pytest.fixture(scope="module")
def landed_p15(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p15_landed")
    return root, _p15_tree(root)


@pytest.fixture(scope="module")
def p15_report(landed_p15) -> dict[str, Any]:
    return cp.build_p15_comparison(landed_p15[0], gate_1="passed", gate_1_note="fixture")


@pytest.mark.slow
def test_p15_comparison_reads_the_fabricated_tree_and_judges_by_hand(p15_report, landed_p15) -> None:
    root, tree = landed_p15
    data, text = p15_report["data"], p15_report["markdown"]
    assert data["codes"] == [code for code, _ in cp.P15_RUNS] and data["promotion"]["review_list"] == ["S2"]
    quoted = data["facts"]["quoted"]
    assert abs(quoted["G2-0"]["sharpe"] - 0.963) < 1e-9 and abs(quoted["G2-0"]["recent_sharpe"] - 1.286) < 1e-9 and abs(quoted["M0"]["turnover"] - 126.7) < 1e-9
    assert abs(quoted["G2-0"]["spread"] - 0.12) < 1e-9 and abs(data["promotion"]["base"]["sharpe_floor"] - 1.113) < 1e-9
    contrasts = data["bootstrap"]["contrasts"]

    def point(name: str) -> float:
        return contrasts[name]["sharpe"]["point"]

    assert abs(point(cp.P15_C_M1M0) - 0.16) < 1e-9 and abs(point(cp.P15_C_M2M1) - 0.02) < 1e-9
    assert abs(point(cp.P15_C_A0M0) - 0.02) < 1e-9 and abs(point(cp.P15_C_A1M1) - 0.05) < 1e-9 and abs(point(cp.P15_C_DID) - 0.03) < 1e-9
    assert abs(point(cp.P15_C_S1S0) - 0.08) < 1e-9 and abs(point(cp.P15_C_S2S0) - 0.30) < 1e-9 and abs(point(cp.P15_C_S2S1) - 0.22) < 1e-9
    assert abs(point("S2 − G2-0（晋级标准第 1 项）") - 0.337) < 1e-9 and len(contrasts) == 8 + len(cp.P15_CANDIDATES)
    boot = data["bootstrap"]
    assert (boot["block_days"], boot["n_boot"], boot["seed"], boot["confidence"], boot["n_days"]) == (10, 10000, 20261215, 0.9, 1918)
    for pair in contrasts.values():
        for item in pair.values():
            assert item["ci_low"] <= item["point"] <= item["ci_high"] and item["uncertain"] == (item["ci_low"] <= 0.0 <= item["ci_high"])
    assert {code: item["n_core_passed"] for code, item in data["promotion"]["candidates"].items()} == {
        "M1": 3, "M2": 3, "A0": 3, "A1": 3, "S0": 2, "S1": 3, "S2": 6,
    }
    s2 = data["promotion"]["candidates"]["S2"]["checks"]
    assert all(s2[key]["passed"] for key in ("sharpe_gain", "recent_sharpe", "seed_range", "turnover", "corr", "gate_1"))
    m1 = data["promotion"]["candidates"]["M1"]["checks"]
    assert [m1[key]["passed"] for key in ("sharpe_gain", "recent_sharpe", "seed_range", "turnover", "corr", "gate_1")] == [True, False, False, False, True, True]
    assert abs(m1["turnover"]["value"] - 108.0) < 1e-9 and abs(s2["turnover"]["value"] - 72.0) < 1e-9 and abs(s2["seed_range"]["value"] - 0.09) < 1e-9
    fits = data["fits"]
    assert fits["G2-0"] is None and fits["M0"]["val_loss"]["median"] == pytest.approx(0.80) and fits["M1"]["val_loss"]["median"] == pytest.approx(0.75)
    assert fits["M0"]["curves"] is None and fits["M1"]["curves"]["fit_main"]["median"] == pytest.approx(0.70)
    assert fits["S2"]["curves"]["fit_main"]["median"] == pytest.approx(0.71) and fits["S0"]["curves"]["val_main"]["median"] == pytest.approx(0.78)
    assert fits["M0"]["n_fits"] == 189 and fits["M1"]["n_first_epoch_best"] == 27 and fits["M1"]["n_early_stopped"] == 189
    assert data["answers"]["minute"]["coverage"]["first_fold_fit_any"] == pytest.approx(0.05) and data["answers"]["minute"]["coverage"]["n_folds"] == 21
    underfit = data["answers"]["underfit"]
    assert underfit["verdict"] == ("有欠拟合证据" if underfit["m1_minus_m0"]["direction"] == cp.P15_SIG_POS else "方向一致但证据不足")
    assert underfit["m1_reaches_promotion_line"] is True and underfit["first_epoch_share"]["M1"] == pytest.approx(27 / 189)
    lines = text.splitlines()
    titles = [line for line in lines if line.startswith("## ")]
    assert titles[0].startswith("## 0. 一页摘要：四个核心问题") and titles[1].startswith("## 1. 21 折全窗总表") and titles[-1].startswith("## 12. 口径说明")
    assert TABLES_WELL_FORMED(text) and "**入复核名单：`S2`**" in text and "没有候选进入复核名单" not in text
    assert "S2 − S1 +0.220 [" in text and "A0 − M0 +0.020 [" in text and "(A1 − M1) − (A0 − M0) +0.030 [" in text  # 首页的数字来自入库汇总
    assert "第 1 折 5.00% → 第 21 折 65.00%" in text and "入复核名单** | ✓" in text
    assert "第 1 轮即最优" in text and "拟合段只在早停结束、恢复最优权重之后算一次" in text  # 曲线范围如实说明
    # 工程提速（2026-12-17）的口径如实说明：3b 表的执行口径行 + 口径说明里的「请研发团队确认」
    assert "S0 bf16 autocast / cudnn.benchmark 开 / 确定性算法 关 / 评估批量 512 / 分钟分支被短路的训练微批 378 / 378" in text
    assert "S1 bf16 autocast / cudnn.benchmark 开 / 确定性算法 关 / 评估批量 512 / 分钟分支被短路的训练微批 40 / 378" in text
    assert "跨进程不再保证逐位相同" in text and "短路分钟分支（表征恒为 0，与原式完全相同" in text and "逐微批 `pin_memory()` 后 `non_blocking` 送设备" in text
    assert text.count("| 2021-03 ~ 2022-11") == 9 and text.count("| 2022-12 ~ 2026-05（补充切片） |") == 9  # 三段时代 + 补充切片每场一行
    phase_row = f"| G2-0 | {' | '.join(['1.00 [0.90, 1.10]'] * len(bt.PHASE_HOURS))} | 0.00 | 1.00 |"
    assert phase_row in text and "| G2-0 | 0.05% | 0.87 [0.81, 0.92] |" in text and "| M2 | 0.08%（基准） | 1.22 [1.15, 1.35] |" in text  # 6 相位与 5 档
    assert "| S2 | fixture | 1.300 | 1.115 | 0.950 | 72.0 | 45148 / 0 / 0 | 49480 | 44640 | 17285 |" in text  # 分钟分支登记
    assert "## 2. 第一批" in text and "## 3. 第二批" in text and "## 3b." in text and "## 11c." in text and "## 12. 口径说明" in text


@pytest.mark.slow
def test_p15_contrast_is_the_paired_boot_bit_for_bit_and_the_did_shares_the_blocks(landed_p15) -> None:
    root, tree = landed_p15
    models = {code: cp.load_p15_run(code, run_id, root) for code, run_id in cp.P15_RUNS}
    res = cp.p15_resamples(models, "sharpe", block_days=10, n_boot=400, seed=20261215)
    mine = cp.p15_contrast(res, ((1, "M1"), (-1, "M0")), confidence=0.9)
    paired = cp._paired_boot(
        {g: models["M1"]["daily"][g] for g in models["M1"]["seeds"]}, {g: models["M0"]["daily"][g] for g in models["M0"]["seeds"]},
        metric="sharpe", block_days=10, n_boot=400, seed=20261215, confidence=0.9,
    )
    assert (mine["point"], mine["ci_low"], mine["ci_high"]) == (paired["point"], paired["ci_low"], paired["ci_high"])
    total = cp.p15_contrast(cp.p15_resamples(models, "total_return", block_days=10, n_boot=400, seed=20261215), ((1, "M2"), (-1, "M1")), confidence=0.9)
    paired_total = cp._paired_boot(
        {g: models["M2"]["daily"][g] for g in models["M2"]["seeds"]}, {g: models["M1"]["daily"][g] for g in models["M1"]["seeds"]},
        metric="total_return", block_days=10, n_boot=400, seed=20261215, confidence=0.9,
    )
    assert (total["point"], total["ci_low"], total["ci_high"]) == (paired_total["point"], paired_total["ci_low"], paired_total["ci_high"])
    a1, a0 = cp.p15_contrast(res, ((1, "A1"), (-1, "M1")), confidence=0.9), cp.p15_contrast(res, ((1, "A0"), (-1, "M0")), confidence=0.9)
    did = cp.p15_contrast(res, ((1, "A1"), (-1, "M1"), (-1, "A0"), (1, "M0")), confidence=0.9)
    assert did["point"] == pytest.approx(a1["point"] - a0["point"], abs=1e-12)
    assert list(did["levels"]) == ["A1", "M1", "A0", "M0"] and list(did["levels"].values()) == pytest.approx([1.25, 1.20, 1.06, 1.04])
    assert did["terms"] == [[1, "A1"], [-1, "M1"], [-1, "A0"], [1, "M0"]] and did["n_days"] == 1918 and res["per"]["M1"]["samples"].shape == (3, 400)
    assert all(did["ci_low"] <= value <= did["ci_high"] for value in (did["point"],))
    swapped = cp.p15_contrast(res, ((1, "M0"), (-1, "A0"), (-1, "M1"), (1, "A1")), confidence=0.9)  # 项的顺序与重复登记不改变结果
    assert (swapped["point"], swapped["ci_low"], swapped["ci_high"]) == (did["point"], did["ci_low"], did["ci_high"])
    with pytest.raises(ValueError, match="metric"):
        cp.p15_resamples(models, "calmar", block_days=10, n_boot=10, seed=1)
    with pytest.raises(ValueError, match="至少要有一项"):
        cp.p15_contrast(res, (), confidence=0.9)
    assert cp.p15_direction(None) == cp.P15_UNKNOWN and cp.p15_direction({"point": None}) == cp.P15_UNKNOWN
    assert cp.p15_direction({"point": 0.1, "uncertain": True}) == cp.P15_WEAK_POS and cp.p15_direction({"point": -0.1, "uncertain": True}) == cp.P15_NOT_POS
    assert cp.p15_direction({"point": 0.1, "uncertain": False}) == cp.P15_SIG_POS and cp.p15_direction({"point": -0.1, "uncertain": False}) == cp.P15_SIG_NEG


def _p15_item(point: float, low: float, high: float) -> dict[str, Any]:
    return {"point": point, "ci_low": low, "ci_high": high, "uncertain": not (low > 0.0 or high < 0.0)}


def _p15_answers_with(
    m1: dict[str, Any], m2: dict[str, Any], a0: dict[str, Any], a1: dict[str, Any], did: dict[str, Any], s10: dict[str, Any], s20: dict[str, Any],
    s21: dict[str, Any], *, val: tuple[float, float, float] = (0.80, 0.75, 0.74), coverage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    names = (cp.P15_C_M1M0, cp.P15_C_M2M1, cp.P15_C_A0M0, cp.P15_C_A1M1, cp.P15_C_DID, cp.P15_C_S1S0, cp.P15_C_S2S0, cp.P15_C_S2S1)
    bootstrap = {"contrasts": {name: {"sharpe": item, "total_return": _p15_item(0.0, -0.1, 0.1)} for name, item in zip(names, (m1, m2, a0, a1, did, s10, s20, s21), strict=True)}}
    models = {code: {"seeds": ["g1"], "seed_levels": {"g1": {cp.BASE_TAG: {"sharpe": 1.0}}}, "seed_turnover_annual": {"g1": {cp.BASE_TAG: 5.0}}} for code in cp.P15_BATCH2}
    fits = {code: {"val_loss": {"median": value}, "n_first_epoch_best": first, "n_fits": 189} for code, value, first in zip(("M0", "M1", "M2"), val, (40, 10, 8), strict=True)}
    eras = {code: {name: {"sharpe": {"median": 0.9}} for name in (cp.P15_SLICE[0], cp.P15_RECENT)} for code in cp.P15_BATCH2}
    promotion = {"review_list": [], "candidates": {code: {"n_core_passed": 0} for code in cp.P15_CANDIDATES}, "gate_1": "passed"}
    return cp.p15_answers(bootstrap, models, fits, eras, promotion, coverage)


def _p15_summary_text(answers: dict[str, Any]) -> str:
    return "\n".join(" | ".join(row) for row in cp._p15_summary_section({"answers": answers})[3])


P15_SIG, P15_WEAK, P15_NEG = _p15_item(0.16, 0.05, 0.30), _p15_item(0.10, -0.05, 0.30), _p15_item(-0.05, -0.30, 0.10)


def test_p15_answers_follow_the_registered_rules() -> None:
    sig, weak, neg = P15_SIG, P15_WEAK, P15_NEG
    answers = _p15_answers_with(sig, weak, sig, sig, weak, weak, sig, sig)
    assert answers["underfit"]["verdict"] == "有欠拟合证据" and answers["underfit"]["m1_reaches_promotion_line"] is True
    assert answers["micro"]["verdict"] == "扣费后有净增益" and answers["minute"]["verdict"] == "小时内轨迹相对小时均值有显著增量"
    assert answers["keep"]["review_list"] == [] and set(answers["keep"]["n_core_passed"]) == set(cp.P15_CANDIDATES)
    assert answers["minute"]["sharpe_by_window"]["S2"] == {cp.P15_WHOLE: 1.0, cp.P15_SLICE[0]: 0.9, cp.P15_RECENT: 0.9} and answers["minute"]["coverage"] is None
    answers = _p15_answers_with(sig, weak, sig, sig, weak, weak, sig, sig, val=(0.80, 0.80, 0.74))
    assert answers["underfit"]["verdict"] == "净夏普显著改善但主任务验证损失没有下降"  # 区间不含 0 但验证损失没有下降：不记「有欠拟合证据」
    answers = _p15_answers_with(weak, neg, weak, sig, weak, weak, weak, weak)
    assert answers["underfit"]["verdict"] == "方向一致但证据不足" and answers["underfit"]["m1_reaches_promotion_line"] is False
    assert answers["micro"]["verdict"] == "方向为正但证据不足" and answers["minute"]["verdict"] == "方向为正但证据不足"
    answers = _p15_answers_with(neg, neg, sig, neg, neg, neg, neg, neg)
    assert answers["underfit"]["verdict"] == "没有欠拟合证据" and answers["micro"]["verdict"] == "没有净增益" and answers["minute"]["verdict"] == "方向不为正"
    answers = _p15_answers_with(sig, sig, sig, sig, sig, sig, sig, _p15_item(-0.10, -0.30, -0.05))
    assert answers["minute"]["verdict"] == "小时内轨迹相对小时均值显著更差"
    answers["keep"]["review_list"] = ["S2"]
    text = _p15_summary_text(answers)
    assert "覆盖率报告缺失" in text and "入复核名单：`S2`" in text and "没有候选进入复核名单" not in text
    answers["keep"]["review_list"] = []
    text = _p15_summary_text(answers)
    assert "没有候选进入复核名单" in text and "S2 − S1 -0.100 [-0.300, -0.050]" in text
    answers = _p15_answers_with(sig, weak, sig, sig, weak, weak, sig, sig, coverage={"first_fold_fit_any": 0.05, "last_fold_fit_any": 0.65, "slice_test_any": 0.999, "n_folds": 21})
    assert "第 1 折 5.00% → 第 21 折 65.00%" in _p15_summary_text(answers) and answers["minute"]["coverage"]["n_folds"] == 21
    assert all(cell.count("|") == 0 for row in cp._p15_summary_section({"answers": answers})[3] for cell in row), "单元格里的竖线会把表行拆坏"


@pytest.mark.slow
def test_p15_comparison_refuses_inconsistent_inputs(landed_p15, tmp_path: Path) -> None:
    root, _ = landed_p15

    def edit_json(path: Path, change) -> None:
        summary = json.loads(path.read_text(encoding="utf-8"))
        change(summary)
        path.write_text(json.dumps(summary), encoding="utf-8")

    def edit_yaml(path: Path, change) -> None:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        change(document["config"])
        path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    def turn_over(summary: dict[str, Any]) -> None:
        for run in summary["runs"].values():
            for level in run["levels"].values():
                level["turnover"]["monthly_one_way_turnover"] = 5.0

    M1, M2, A0, A1, S0, S1, S2 = ("p15_m1_mlp_192", "p15_m2_mlp_384", "p15_a0_mlp_96_micro", "p15_a1_mlp_192_micro", "p15_s0_tcn_dual_zero",
                                  "p15_s1_tcn_dual_hour_mean", "p15_s2_tcn_dual_raw")
    yaml_case = lambda run_id, change: (lambda t: edit_yaml(t / cp.AI_DIR / run_id / "config_snapshot.yaml", change))  # noqa: E731
    json_case = lambda run_id, change: (lambda t: edit_json(t / cp.AI_DIR / run_id / "summary.json", change))  # noqa: E731
    cases = [  # (名字, 篡改, 报错原文)
        ("width", yaml_case(M1, lambda c: c["model"]["params"].__setitem__("hidden1", 128)), "MLP 超参"),
        ("grid", yaml_case(S2, lambda c: c["data"].pop("grid_5m_dir")), "5 分钟网格"),
        ("groups", yaml_case(A0, lambda c: c["window"].__setitem__("extended_feature_groups", ["btc_rel"])), "micro_5m"),
        ("micro_on_m", yaml_case(M2, lambda c: c["window"].__setitem__("extended_features", True)), "extended_features"),
        ("view", yaml_case(S1, lambda c: c["model"]["params"].__setitem__("minute_view", "raw")), "分钟视图"),
        ("aux", yaml_case(A1, lambda c: c["data"].pop("aux_panel_dir")), "micro_5m"),
        ("seal", yaml_case(S0, lambda c: c["data"].__setitem__("sealed_from", "2026-07-01 00:00:00")), "封在"),
        ("reuse", json_case(M2, lambda s: s.__setitem__("reused_predictions_from", {"dir": "E:/x/outputs/p14_g2_p"})), "预测复用"),
        ("guard", json_case(A1, lambda s: s["upgrade"].__setitem__("crash_guard", {"drop_24h": -0.25})), "崩盘防线"),
        ("cal", json_case(S2, lambda s: s.__setitem__("calibration", {"enabled": True})), "D1"),
        ("n_params", json_case(M2, lambda s: s["model"].__setitem__("n_params", 112260)), "参数量"),
        ("n_features", json_case(A0, lambda s: s["model"].__setitem__("n_features", 28)), "输入宽度"),
        ("minute", json_case(S1, lambda s: s["minute_branch"]["n_params_by_branch"].__setitem__("minute", 1)), "分钟分支"),
        ("execution", json_case(S0, lambda s: s["minute_branch"]["execution"].__setitem__("mixed_precision", False)), "执行口径"),
        ("mapping", json_case(M1, lambda s: s["mapping"].__setitem__("signal_mode", "raw")), "交易映射"),
        ("funding", json_case(M1, lambda s: s["funding_filter"].__setitem__("cap", 0.0005)), "资金费过滤"),
        ("quoted", json_case("p14_g2_p", turn_over), "规格书 1.1"),
        ("missing", lambda t: shutil.rmtree(t / cp.AI_DIR / M2), "缺少实验汇总"),  # 两条参照与第一批必须齐全；第二批缺席记暂缓、不报错
    ]
    for name, change, message in cases:
        target = tmp_path / name
        shutil.copytree(root, target)
        change(target)
        with pytest.raises((ValueError, FileNotFoundError), match=message):
            cp.build_p15_comparison(target, gate_1="passed")
    with pytest.raises(ValueError, match="gate_1"):
        cp.build_p15_comparison(root, gate_1="maybe")


@pytest.mark.slow
def test_compare_phase15b_script_stays_in_indep_ai_and_prints_key_lines(landed_p15, capsys) -> None:
    assert T13.script_roots("compare_phase15b.py") <= T13.SHARED | {"src.indep_ai"} and "src.indep_ai" in T13.script_roots("compare_phase15b.py")
    assert T13.script_roots("report_phase15_5m_coverage.py") <= T13.SHARED | {"src.indep_ai"}
    from scripts.compare_phase15b import main as cli

    assert cli(["--root", str(landed_p15[0]), "--gate-1", "passed", "--gate-1-note", "1500 passed"]) == 0
    out = capsys.readouterr().out
    assert "入复核名单：S2" in out and "S2 6 / 6" in out and "M1 3 / 6" in out and "M1 − M0" in out and "(A1 − M1) − (A0 − M0)" in out
    assert "S2 − S1" in out and "一页摘要" in out and "④" in out
    landed = landed_p15[0] / cp.P15_OUT_DIR
    assert (landed / "comparison.md").exists() and json.loads((landed / "comparison.json").read_text(encoding="utf-8"))["promotion"]["review_list"] == ["S2"]
    _assert_landed_p15_rebuild_matches(landed_p15[0])  # 落盘复现断言先在伪造入库树上演练一遍
    with pytest.raises(SystemExit):
        cli(["--gate-1", "maybe"])


def _assert_landed_p15_rebuild_matches(root: Path) -> None:
    """入库复现断言（真实入库树与伪造入库树共用同一份，落盘后的第一次执行不会是这份断言的第一次运行）：Gate 1 以入库的为准
    且必须是 passed；重建的 JSON 除生成时间外逐键相同；Markdown 只有生成时间那一行可以不同。"""
    landed = root / cp.P15_OUT_DIR
    saved = json.loads((landed / "comparison.json").read_text(encoding="utf-8"))
    fresh = cp.build_p15_comparison(root, gate_1=str(saved["gate_1"]), gate_1_note=str(saved["gate_1_note"]))
    assert saved["gate_1"] == "passed" and "passed" in saved["gate_1_note"]
    committed = (landed / "comparison.md").read_text(encoding="utf-8").splitlines()
    lines = fresh["markdown"].splitlines()
    differing = [i for i, (before, after) in enumerate(zip(committed, lines, strict=True)) if before != after]
    assert len(differing) == 1 and committed[differing[0]].startswith("- 生成时间："), differing  # 只有生成时间那一行可以不同
    assert {key: value for key, value in rp.jsonable(fresh["data"]).items() if key != "created_at"} == {key: value for key, value in saved.items() if key != "created_at"}


def _p15_copy_without(root: Path, target: Path, codes: tuple[str, ...]) -> Path:
    """把伪造入库树复制到 target，但不带 ``codes`` 的入库汇总目录（模拟第二批暂缓 / 部分落盘）。"""
    run_of = dict(cp.P15_RUNS)
    return shutil.copytree(root, target, ignore=shutil.ignore_patterns(*(run_of[code] for code in codes)))


@pytest.mark.slow
def test_p15_comparison_closes_batch1_while_batch2_is_deferred(landed_p15, tmp_path: Path, capsys) -> None:
    """研发团队 2026-12-17 裁定第二批暂缓：没有入库汇总的第二批不进任何表、不判定，涉及的对照不补算；第一批的对照与判定
    和第二批落全时逐位相同；部分落盘只判已落盘的场次。"""
    root, _ = landed_p15
    full = cp.build_p15_comparison(root, gate_1="passed", gate_1_note="fixture")["data"]
    assert full["batch2_status"]["status"] == "landed" and full["batch2_status"]["deferred"] == () and full["batch2_status"]["ruling"] is None
    deferred_root = _p15_copy_without(root, tmp_path / "deferred", cp.P15_BATCH2)
    data, text = (lambda report: (report["data"], report["markdown"]))(cp.build_p15_comparison(deferred_root, gate_1="passed", gate_1_note="fixture"))
    assert data["codes"] == ["G2-0", "M0", "M1", "M2", "A0", "A1"] and data["batch2"] == list(cp.P15_BATCH2)
    assert data["batch2_status"] == {"status": "deferred", "landed": (), "deferred": cp.P15_BATCH2, "ruling": cp.P15_BATCH2_DEFERRAL}
    assert data["batch2_status"]["ruling"]["ruled_on"] == "2026-12-17"
    assert list(data["promotion"]["candidates"]) == list(cp.P15_BATCH1) and data["promotion"]["deferred"] == list(cp.P15_BATCH2)
    assert data["promotion"]["review_list"] == [] and data["promotion"]["base"] == full["promotion"]["base"]
    assert data["promotion"]["candidates"] == {code: full["promotion"]["candidates"][code] for code in cp.P15_BATCH1}
    assert data["answers"]["keep"]["n_core_passed"] == {code: full["answers"]["keep"]["n_core_passed"][code] for code in cp.P15_BATCH1}
    assert data["answers"]["keep"]["deferred"] == list(cp.P15_BATCH2) and data["answers"]["keep"]["review_list"] == []
    assert data["answers"]["underfit"] == full["answers"]["underfit"] and data["answers"]["micro"] == full["answers"]["micro"]
    minute = data["answers"]["minute"]
    assert minute["verdict"] == "无法判定（第二批暂缓）" and minute["deferred"] == list(cp.P15_BATCH2) and minute["sharpe_by_window"] == {}
    assert all(minute[key] == {"point": None, "ci_low": None, "ci_high": None, "uncertain": True, "direction": cp.P15_UNKNOWN} for key in ("s2_minus_s1", "s1_minus_s0", "s2_minus_s0"))
    assert minute["coverage"] == full["answers"]["minute"]["coverage"] and "不拿第一批的数字代替" in minute["rule"]
    contrasts, full_contrasts = data["bootstrap"]["contrasts"], full["bootstrap"]["contrasts"]
    assert list(contrasts) == list(full_contrasts) and len(contrasts) == 8 + len(cp.P15_CANDIDATES)
    executed = {name: pair for name, pair in contrasts.items() if pair["sharpe"] is not None}
    assert len(executed) == 5 + len(cp.P15_BATCH1) and all(pair == full_contrasts[name] for name, pair in executed.items())  # 与落全时逐位相同
    missing = {name: pair["missing"] for name, pair in contrasts.items() if pair["sharpe"] is None}
    assert missing == {
        cp.P15_C_S1S0: ["S0", "S1"], cp.P15_C_S2S0: ["S0", "S2"], cp.P15_C_S2S1: ["S1", "S2"],
        "S0 − G2-0（晋级标准第 1 项）": ["S0"], "S1 − G2-0（晋级标准第 1 项）": ["S1"], "S2 − G2-0（晋级标准第 1 项）": ["S2"],
    }
    assert all(pair["total_return"] is None for pair in contrasts.values() if pair["sharpe"] is None)
    assert data["fits"].keys() == {"G2-0", "M0", "M1", "M2", "A0", "A1"} and data["eras"].keys() == {"G2-0", "M0", "M1", "M2", "A0", "A1"}
    lines = text.splitlines()
    assert lines[0] == "# 阶段十五-B · 多任务 MLP 扩容与 5 分钟衍生品时序验证：第一批封口对比（M0 / M1 / M2 / A0 / A1；第二批 S0 / S1 / S2 经研发团队裁定暂缓）"
    assert "- 第二批状态：**暂缓**——`S0` / `S1` / `S2` 经研发团队 2026-12-17 裁定暂缓" in text and "落盘后本报告自动补全第二批" in text
    assert "**无法判定（第二批暂缓）**" in text and "S2 − S1 未执行（第二批暂缓）；S1 − S0 未执行（第二批暂缓）；S2 − S0 未执行（第二批暂缓）" in text
    assert "`S0`、`S1`、`S2` 暂缓、不判定" in text and "`S0`、`S1`、`S2` 暂缓、未判定" in text
    titles = [line for line in lines if line.startswith("## ")]
    assert titles[1].startswith("## 1. 21 折全窗总表（2021-03 ~ 2026-05；第一批封口：两条参照 + 第一批四场；第二批三场暂缓）")
    assert titles[3] == "## 3. 第二批：暂缓（研发团队 2026-12-17 裁定，未执行）" and not any(title.startswith("## 3b.") for title in titles)
    assert titles[4] == "## 4. 主任务验证损失与训练诊断（M0 / 第一批）" and titles[-1] == "## 12. 口径说明"
    assert "| S0 | `zero` | 暂缓：没有入库汇总 |" in text and "| S1 | `hour_mean` | 暂缓：没有入库汇总 |" in text and "| S2 | `raw` | 暂缓：没有入库汇总 |" in text
    assert "| 第二批的暂缓 | 研发团队 2026-12-17 裁定（阶段十六任务书 Step 0）" in text and "本报告只判定已落盘的第一批四场" in text
    assert "未执行的对照（S1 − S0、S2 − S0、S2 − S1（主比较" in text and "不重采样、不补算" in text
    rows = [line for line in lines if line.startswith(("| M1 |", "| M2 |", "| A0 |", "| A1 |", "| S0 |", "| S1 |", "| S2 |"))]
    assert not any(line.startswith(("| S0 | 1.", "| S1 | 1.", "| S2 | 1.")) for line in rows)  # 第二批不进第 1 / 11a 节的行
    assert TABLES_WELL_FORMED(text) and "S2 − S1 +" not in text and "| S2 | fixture |" not in text
    assert all(cell.count("|") == 0 for row in cp._p15_summary_section(data)[3] for cell in row)
    assert all(cell.count("|") == 0 for row in cp._p15_batch2_sections(data)[0][3] for cell in row)

    partial_root = _p15_copy_without(root, tmp_path / "partial", ("S1", "S2"))
    partial = cp.build_p15_comparison(partial_root, gate_1="passed", gate_1_note="fixture")
    pdata, ptext = partial["data"], partial["markdown"]
    assert pdata["codes"] == ["G2-0", "M0", "M1", "M2", "A0", "A1", "S0"] and pdata["batch2_status"]["status"] == "partial"
    assert pdata["batch2_status"]["landed"] == ("S0",) and pdata["batch2_status"]["deferred"] == ("S1", "S2")
    assert list(pdata["promotion"]["candidates"]) == [*cp.P15_BATCH1, "S0"] and pdata["promotion"]["deferred"] == ["S1", "S2"]
    assert pdata["promotion"]["candidates"]["S0"] == full["promotion"]["candidates"]["S0"]
    assert pdata["answers"]["minute"]["verdict"] == "无法判定（第二批暂缓）" and list(pdata["answers"]["minute"]["sharpe_by_window"]) == ["S0"]
    assert pdata["answers"]["minute"]["sharpe_by_window"]["S0"] == full["answers"]["minute"]["sharpe_by_window"]["S0"]
    pcontrasts = pdata["bootstrap"]["contrasts"]
    assert pcontrasts[cp.P15_C_S1S0]["missing"] == ["S1"] and pcontrasts["S0 − G2-0（晋级标准第 1 项）"] == full_contrasts["S0 − G2-0（晋级标准第 1 项）"]
    assert all(pcontrasts[name] == full_contrasts[name] for name in executed)
    assert ptext.splitlines()[0].endswith("第二批 S1 / S2 经研发团队裁定暂缓）") and "`S1`、`S2` 暂缓、未判定" in ptext
    assert TABLES_WELL_FORMED(ptext) and "## 3b." in ptext and "| S2 − S1（主比较：小时内轨迹相对小时均值的增量） | - | - | - | - | 未执行（第二批暂缓） | - | - | - |" in ptext
    assert ptext.count(" | fixture | ") == 1 and "## 4. 主任务验证损失与训练诊断（M0 / 第一批 / 第二批（部分））" in ptext  # 3b 只有已落盘的 S0

    from scripts.compare_phase15b import main as cli

    assert cli(["--root", str(deferred_root), "--gate-1", "passed", "--gate-1-note", "1500 passed"]) == 0
    out = capsys.readouterr().out
    assert "第二批状态：暂缓——S0、S1、S2 经研发团队 2026-12-17 裁定暂缓" in out and "③ 288 槽 5 分钟轨迹 vs 小时均值：无法判定（第二批暂缓）" in out
    assert "Bootstrap S2 − S1（主比较：小时内轨迹相对小时均值的增量）：未执行（第二批暂缓）" in out and "S2 6 / 6" not in out
    landed = deferred_root / cp.P15_OUT_DIR
    saved = json.loads((landed / "comparison.json").read_text(encoding="utf-8"))
    assert saved["batch2_status"]["status"] == "deferred" and list(saved["promotion"]["candidates"]) == list(cp.P15_BATCH1)
    assert list(saved["bootstrap"]["contrasts"][cp.P15_C_S2S1]) == ["sharpe", "total_return", "missing"]
    _assert_landed_p15_rebuild_matches(deferred_root)  # 封口状态的落盘复现断言先在伪造入库树上演练一遍
    assert cli(["--root", str(partial_root), "--gate-1", "passed", "--gate-1-note", "1500 passed"]) == 0
    capsys.readouterr()
    _assert_landed_p15_rebuild_matches(partial_root)
    with pytest.raises(ValueError, match="暂缓的只能是第二批三场"):
        cp.check_p15_runs({code: cp.load_p15_run(code, run_id, root) for code, run_id in cp.P15_RUNS}, root, deferred=("M1",))


@pytest.mark.skipif(not LANDED_P15.exists(), reason="阶段十五-B 的横向对比尚未入库")
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_p15_comparison_reproduces_byte_for_byte() -> None:
    if not (REPO_ROOT / "outputs/p9_ctrl_t3_acct_svol/daily_nav.csv").exists():
        pytest.skip("需要本地产物（T3_ASVOL 的本地逐日净值不入库）：干净的检出 / worktree 里没有")
    _assert_landed_p15_rebuild_matches(REPO_ROOT)
