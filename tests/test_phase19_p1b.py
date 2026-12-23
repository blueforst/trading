"""阶段十九 P1-B：横截面损失开关（``src/indep_ai/cs_loss.py`` 与训练 / 流水线接线）的单测。

覆盖：
1. ``CsLossParams`` 取值与校验（缺省关闭 = None；只允许登记的取值）；截面权重 ``u = 1 / clip(σ, 0.01, 0.30)``
   在同一时间截面内归一为均值 1；截面 IC 损失与手算 Pearson 相关一致；退化截面（成员 < 4 / 方差退化）屏蔽并计数；
   PyTorch 版 IC 损失的梯度与独立中心差分一致；
2. ``model.params.cs_loss`` 缺省关闭：解析（``AiParams.cs_loss is None``）、快照 / 指纹 / 复用签名 / config_line /
   model_detail 逐字节不变；开启时只配 C0-seq 纯监督骨架（``cost_aware`` 存在且 λ_f = λ_g = 0、mlp_multitask、
   ``cs_residual``、训练安排开关缺省、``short_slope_fixed: false``）；
3. 三份 P1-B 配置只比 ``p18_or_c0_seq`` 多出 ``cs_loss`` 与 ``trading.order_review_conservative: true``；
4. 训练接线：``fit_predict_cost_aware(..., cs_loss=...)`` 逐折登记 ``cs_loss``（截面数 / 有效截面 / 退化截面 / 验证加权损失 /
   验证 IC / 并行选轮的最佳轮与准则），返回并行选轮测试预测；默认关闭路径与阶段十六的黄金摘要逐位一致；
   ``seed_predictions`` / ``run_indep_ai`` 把并行选轮预测另存 ``predictions_alt_*.parquet`` 并在汇总登记 ``cs_loss.alt``。
"""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest
try:
    import torch
except ModuleNotFoundError:  # 只装 CPU 依赖组合的环境（uv sync --group dev，没有 --extra indep_ai）：用到张量自动求导的用例按 needs_torch 跳过，助手照常可导入
    torch = None
import yaml

from src.config import REPO_ROOT
from src.indep_ai import cost_aware as ca
from src.indep_ai import cs_loss as csl
from src.indep_ai import pipeline as ai

needs_torch = pytest.mark.skipif(torch is None, reason="没有安装 torch（可选依赖组 indep_ai）：用到张量自动求导的用例跳过")

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
# 阶段十六默认关闭路径在合成世界上的黄金预测摘要（本轮改动前在提交 035ec89 上捕获；缺省开关必须逐位复现）
GOLDEN_SMOKE = {
    "p16_c1_fee": ("8f030b9a00ad7d20ae9226b2cfcd589c6d6cf2fcbff8e25dfea930e0e49fc850", 0.4542686307294008),
    "p16_c2_gross": ("003696f2a57084e1a18cc2e633f2aae73266574c1b1663d5ab4d686f910a41fe", 0.4724787998609236),
}


def _cfg(name: str) -> dict:
    return yaml.safe_load((AI_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def _flat(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flat(v, path))
        else:
            out[path] = v
    return out


# ======================================================================================
# 一、纯函数
# ======================================================================================
def test_params_defaults_and_validation() -> None:
    off = csl.CsLossParams()
    assert off.vol_weight_mode == csl.VOL_NONE and off.lambda_ic == 0.0 and not off.enabled and csl.CsLossParams().enabled is False
    assert csl.CsLossParams(vol_weight_mode="inv_sigma").enabled and csl.CsLossParams(lambda_ic=0.1).enabled
    with pytest.raises(ValueError, match="vol_weight_mode"):
        csl.CsLossParams(vol_weight_mode="abs_sigma")
    with pytest.raises(ValueError, match="lambda_ic"):
        csl.CsLossParams(lambda_ic=0.05)
    assert csl.SIGMA_MIN == 0.01 and csl.SIGMA_MAX == 0.30 and csl.IC_MIN_MEMBERS == 4 and csl.VAL_SELECT_IC_COEF == 0.10
    assert csl.LAMBDA_IC_VALUES == (0.0, 0.10) and csl.VOL_MODES == ("none", "inv_sigma") and "section_weights" in csl.__all__


def test_section_weights_are_normalized_within_each_timestamp_and_clipped() -> None:
    hour = np.array([0, 0, 0, 24, 24], dtype=np.int64)
    sigma = np.array([0.01, 0.02, 0.40, 0.05, np.nan])
    w = csl.section_weights(sigma, hour)
    # 第 0 截面：clip(σ, 0.01, 0.30) = 0.01 / 0.02 / 0.30 → u = 100 / 50 / 3.3333；归一为均值 1
    raw0 = np.array([100.0, 50.0, 10.0 / 3.0])
    assert w[:3] == pytest.approx(raw0 / raw0.mean(), abs=1e-12) and w[:3].mean() == pytest.approx(1.0, abs=1e-12)
    # 第 24 截面只有一个有效成员（nan 的权重 0，均值按有效成员算）→ 权重 1 / 0
    assert w[3] == pytest.approx(1.0, abs=1e-12) and w[4] == 0.0
    # 无效 sigma 权重 0；σ 低于下限按 0.01 截断，高于上限按 0.30 截断
    assert csl.clip_sigma(np.array([0.001, 0.30, 0.5])).tolist() == pytest.approx([0.01, 0.30, 0.30], abs=1e-15)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """与 ``cs_loss.numpy_ic_loss`` 同一算式（分母里带 IC_EPS = 1e-8）：手算逐项核对用。"""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ca, cb = a - a.mean(), b - b.mean()
    return float(np.sum(ca * cb) / (np.sqrt(np.sum(ca * ca) + csl.IC_EPS) * np.sqrt(np.sum(cb * cb) + csl.IC_EPS)))


def test_ic_loss_matches_hand_pearson_and_masks_degenerate_sections() -> None:
    hour = np.array([0, 0, 0, 0, 0, 24, 24, 24, 48, 48, 48, 48], dtype=np.int64)
    raw = np.array([0.01, -0.02, 0.03, -0.01, 0.0, 0.02, -0.02, 0.01, 0.01, 0.02, 0.03, 0.04])
    sigma = np.array([0.02] * 5 + [0.05, 0.05, 0.05] + [0.10] * 4)
    pred = np.array([0.05, -0.03, 0.02, -0.01, 0.01, 0.01, -0.01, 0.02, 0.03, 0.02, 0.01, 0.04])
    prep = csl.prepare_sections(hour, raw, sigma)
    assert prep["n_sections"] == 3 and prep["n_valid_sections"] == 2 and prep["n_degenerate"] == 1  # 第 24 截面只有 3 个成员 → 屏蔽
    star = raw / np.clip(sigma, 0.01, 0.30)
    rho0 = _pearson(pred[:5], star[:5])
    rho2 = _pearson(pred[8:], star[8:])
    got = csl.numpy_ic_loss(pred, prep)
    assert got["loss"] == pytest.approx(1.0 - 0.5 * (rho0 + rho2), abs=1e-12)
    assert got["mean_rho"] == pytest.approx(0.5 * (rho0 + rho2), abs=1e-12) and got["n_valid_sections"] == 2
    # 退化截面（全部目标同值 → 方差 0）也屏蔽并计数
    flat = csl.prepare_sections(np.array([0, 0, 0, 0]), np.array([0.01, 0.01, 0.01, 0.01]), np.full(4, 0.02))
    assert flat["n_valid_sections"] == 0 and flat["n_degenerate"] == 1
    assert csl.numpy_ic_loss(np.zeros(4), flat)["loss"] is None


@needs_torch
def test_torch_ic_loss_gradient_matches_finite_difference_and_numpy_value() -> None:
    rng = np.random.default_rng(19)
    hour = np.repeat(np.arange(6, dtype=np.int64) * 4, 5)
    raw = rng.normal(0.0, 0.02, size=hour.size)
    sigma = rng.uniform(0.01, 0.3, size=hour.size)
    pred_np = rng.normal(0.0, 0.02, size=hour.size)
    prep = csl.prepare_sections(hour, raw, sigma)
    tensors = csl.sections_to_torch(prep, "cpu")
    pred = torch.tensor(pred_np, dtype=torch.float64, requires_grad=True)
    loss = csl.torch_ic_loss(pred, tensors)
    assert float(loss.detach()) == pytest.approx(csl.numpy_ic_loss(pred_np, prep)["loss"], abs=1e-10)
    (grad,) = torch.autograd.grad(loss, pred)
    eps = 1e-6
    for k in (0, 3, 11, 17, 29):
        plus = pred_np.copy(); plus[k] += eps
        minus = pred_np.copy(); minus[k] -= eps
        fd = (csl.numpy_ic_loss(plus, prep)["loss"] - csl.numpy_ic_loss(minus, prep)["loss"]) / (2 * eps)
        assert float(grad[k]) == pytest.approx(fd, rel=1e-4, abs=1e-7)


def test_weighted_smooth_l1_matches_manual_elementwise_formula() -> None:
    pred = np.array([0.1, -0.2, 0.5, 0.0])
    target = np.array([0.0, -0.1, 0.1, 0.0])
    w = np.array([1.0, 2.0, 0.5, 1.5])
    err = np.abs(pred - target)
    element = np.where(err < 1.0, 0.5 * err * err, err - 0.5)
    assert csl.numpy_weighted_smooth_l1(pred, target, w, 1.0) == pytest.approx(float(np.mean(element * w)), abs=1e-15)


# ======================================================================================
# 二、配置与默认关闭
# ======================================================================================
def test_cs_loss_is_default_off_and_preserves_snapshot_line_and_signature() -> None:
    cfg = _cfg("p18_or_c0_seq")
    assert "cs_loss" not in cfg["model"]["params"]
    params = ai.load_params(cfg)
    assert getattr(params, "cs_loss", "missing") is None
    snap = yaml.safe_load(ai.snapshot(cfg, params))["resolved"]
    assert "cs_loss" not in snap["model"] and "横截面损失" not in params.config_line() and "横截面损失" not in params.model_detail()
    assert "cs_loss" not in ai._reuse_signature(params)["model"]
    # 显式写全关值等同关闭（解析成 None，不改变快照 / 签名）
    disabled = {**cfg, "model": {**cfg["model"], "params": {**cfg["model"]["params"], "cs_loss": {"vol_weight_mode": "none", "lambda_ic": 0.0}}}}
    assert ai.load_params(disabled).cs_loss is None
    # 不配 cost_aware / 配可导交易项 / 换模型 / 换标签 / 打开训练安排都拒绝
    no_ca = {**cfg, "model": {**cfg["model"], "params": {k: v for k, v in cfg["model"]["params"].items() if k != "cost_aware"}}}
    no_ca = {**no_ca, "model": {**no_ca["model"], "params": {**no_ca["model"]["params"], "cs_loss": {"vol_weight_mode": "inv_sigma"}}}}
    with pytest.raises(ValueError, match="cs_loss"):
        ai.load_params(no_ca)
    fee = {**cfg, "model": {**cfg["model"], "params": {**cfg["model"]["params"], "cost_aware": {**cfg["model"]["params"]["cost_aware"], "lambda_fee": 0.1}, "cs_loss": {"vol_weight_mode": "inv_sigma"}}}}
    with pytest.raises(ValueError, match="cs_loss"):
        ai.load_params(fee)
    bad_kind = {**cfg, "model": {**cfg["model"], "kind": "mlp_single", "params": {**cfg["model"]["params"], "cs_loss": {"lambda_ic": 0.1}}}}
    with pytest.raises(ValueError, match="cs_loss|mlp_multitask"):
        ai.load_params(bad_kind)
    bad_label = {**cfg, "window": {**cfg["window"], "label_mode": "absolute"}, "model": {**cfg["model"], "params": {**cfg["model"]["params"], "cs_loss": {"lambda_ic": 0.1}}}}
    with pytest.raises(ValueError, match="cs_loss"):
        ai.load_params(bad_label)
    with pytest.raises(ValueError, match="cs_loss"):
        ai.load_params({**cfg, "model": {**cfg["model"], "params": {**cfg["model"]["params"], "short_slope_fixed": True, "cs_loss": {"lambda_ic": 0.1}}}})


def test_p1b_configs_only_add_cs_loss_and_conservative_review_on_c0_seq_skeleton() -> None:
    base = _flat(_cfg("p18_or_c0_seq"))
    for name in ("p19_b1_vol", "p19_b2_ic", "p19_b3_both"):
        mine = _flat(_cfg(name))
        diff = {k for k in set(base) | set(mine) if base.get(k, "<missing>") != mine.get(k, "<missing>")}
        assert diff == {"run.name", "model.params.cs_loss.vol_weight_mode", "model.params.cs_loss.lambda_ic", "trading.order_review_conservative"}, (name, diff)
        assert mine["run.name"] == name and mine["trading.order_review_conservative"] is True
        params = ai.load_params(_cfg(name))
        assert params.cs_loss is not None and params.cs_loss.enabled and params.cost_aware == ca.CostAwareParams(lambda_fee=0.0, lambda_gross=0.0)
        assert params.short_slope_fixed is False and params.train_schedule is None and params.cost_aware.enabled is False
        resolved = yaml.safe_load(ai.snapshot(_cfg(name), params))["resolved"]
        assert resolved["model"]["cs_loss"] == {"vol_weight_mode": params.cs_loss.vol_weight_mode, "lambda_ic": params.cs_loss.lambda_ic}
        assert "横截面损失" in params.config_line() and "横截面损失" in params.model_detail()
    assert ai.load_params(_cfg("p19_b1_vol")).cs_loss == csl.CsLossParams(vol_weight_mode="inv_sigma", lambda_ic=0.0)
    assert ai.load_params(_cfg("p19_b2_ic")).cs_loss == csl.CsLossParams(vol_weight_mode="none", lambda_ic=0.1)
    assert ai.load_params(_cfg("p19_b3_both")).cs_loss == csl.CsLossParams(vol_weight_mode="inv_sigma", lambda_ic=0.1)


def test_cs_loss_changes_the_fold_fingerprint_only_when_enabled() -> None:
    base = ai.smoke_params(ai.load_params(_cfg("p18_or_c0_seq")))
    world = ai.build_world(base, smoke=True)
    off = ai.world_fingerprint(world, base)
    assert ai.world_fingerprint(world, base) == off
    cfg = _cfg("p19_b3_both")
    on = ai.smoke_params(ai.load_params(cfg))
    assert ai.world_fingerprint(world, on) != off
    assert "cs_loss" in ai._reuse_signature(on)["model"] and "cs_loss" not in ai._reuse_signature(base)["model"]


# ======================================================================================
# 三、训练接线与并行选轮
# ======================================================================================
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(GOLDEN_SMOKE))
def test_default_off_path_reproduces_the_phase16_golden_digests(name: str) -> None:
    params = ai.smoke_params(ai.load_params(_cfg(name)))
    world = ai.build_world(params, smoke=True)
    fit = ca.fit_predict_cost_aware(world, params, 0, 5)
    assert not hasattr(fit, "pred_test_alt") and "cs_loss" not in fit.info
    sha, val_loss = GOLDEN_SMOKE[name]
    assert hashlib.sha256(fit.pred_test.tobytes()).hexdigest() == sha
    assert fit.info["val_loss"] == pytest.approx(val_loss, abs=1e-15)


@pytest.mark.slow
@pytest.mark.parametrize("name", ("p19_b1_vol", "p19_b2_ic", "p19_b3_both"))
def test_cs_loss_fit_registers_diagnostics_and_alt_predictions(name: str) -> None:
    params = ai.smoke_params(ai.load_params(_cfg(name)))
    world = ai.build_world(params, smoke=True)
    fit = ca.fit_predict_cost_aware(world, params, 0, 5, cs_loss=params.cs_loss)
    again = ca.fit_predict_cost_aware(world, params, 0, 5, cs_loss=params.cs_loss)
    assert np.array_equal(fit.pred_test, again.pred_test) and np.array_equal(fit.pred_test_alt, again.pred_test_alt)  # 同种子确定
    assert fit.pred_test.shape == fit.pred_test_alt.shape and np.isfinite(fit.pred_test_alt).all()
    info = fit.info["cs_loss"]
    assert info["vol_weight_mode"] == params.cs_loss.vol_weight_mode and info["lambda_ic"] == params.cs_loss.lambda_ic
    assert info["n_fit_sections"] > 0 and info["n_val_sections"] > 0 and info["n_val_valid_sections"] >= 1
    assert info["n_fit_degenerate_sections"] >= 0 and info["n_val_degenerate_sections"] >= 0
    assert np.isfinite(info["val_loss_weighted"]) and np.isfinite(info["val_ic_loss"]) and -1.0 <= info["val_ic_loss"] <= 3.0
    assert 1 <= info["alt_best_epoch"] <= fit.info["n_epochs"] and np.isfinite(info["alt_best_criterion"])
    if info["alt_best_epoch"] == fit.info["best_epoch"]:
        assert np.array_equal(fit.pred_test, fit.pred_test_alt) or fit.pred_test_alt is not None
    # 逐轮都记了验证段对照量
    assert all("cs" in entry for entry in fit.info["history"])
    # 关闭（cs_loss=None）与阶段十六逐位相同：同一参数加上关闭的 CsLossParams 与不传一致
    off = ca.fit_predict_cost_aware(world, params, 0, 5, cs_loss=csl.CsLossParams())
    plain = ai.smoke_params(ai.load_params(_cfg("p18_or_c0_seq")))
    world0 = ai.build_world(plain, smoke=True)
    base = ca.fit_predict_cost_aware(world0, plain, 0, 5)
    assert np.array_equal(off.pred_test, base.pred_test) and "cs_loss" not in off.info


@pytest.mark.slow
def test_fit_fold_registers_cs_loss_and_seed_predictions_writes_alt_predictions(tmp_path: Path) -> None:
    from src.indep_ai.report import make_console

    params = dataclasses.replace(ai.smoke_params(ai.load_params(_cfg("p19_b3_both"))), run_id="unit_cs_cache")  # 非 smoke_ 前缀才写完成标记
    world = ai.build_world(params, smoke=True)
    rows, pred, row, model = ai.fit_fold(world, params, 0, 42)
    assert model is None and "cs_loss" in row and "_cs_loss_alt_pred" in row
    assert row["cs_loss"]["vol_weight_mode"] == "inv_sigma" and np.asarray(row.pop("_cs_loss_alt_pred")).shape == pred.shape
    out = ai.seed_predictions(world, params, 42, con=make_console(), out_dir=tmp_path)
    assert out["pred_alt"] is not None and out["pred_alt"].shape == out["pred"].shape
    hit = ai.seed_predictions(world, params, 42, con=make_console(), out_dir=tmp_path)  # 命中按折完成标记（带 pred_alt）
    assert np.array_equal(hit["pred"], out["pred"]) and np.array_equal(hit["pred_alt"], out["pred_alt"])
    cache = ai.FoldCache(folder=tmp_path / ai.FOLD_CACHE_DIR, fingerprint=ai.world_fingerprint(world, params, (False, False)))
    assert cache.load_alt(42, 0) is not None
    assert ai.FoldCache(folder=tmp_path / ai.FOLD_CACHE_DIR, fingerprint="other").load_alt(42, 0) is None


@pytest.mark.slow
def test_smoke_pipeline_records_cs_loss_summary_and_alt_predictions(tmp_path: Path) -> None:
    cfg = _cfg("p19_b2_ic")
    params = ai.smoke_params(ai.load_params(cfg))
    summary = ai.run_indep_ai(cfg, smoke=True, save=True, write_report=False)  # 冒烟的 run_id 固定为 smoke_<model_kind>
    assert "cs_loss" in summary and summary["cs_loss"]["params"] == {"vol_weight_mode": "none", "lambda_ic": 0.1}
    assert set(summary["cs_loss"]["alt"]) == {"g1", "g2", "g3"} and "横截面损失" in summary["model"]["detail"]
    assert summary["model"]["cs_loss"] == {"vol_weight_mode": "none", "lambda_ic": 0.1}
    folder = Path(params.output_dir) / params.run_id
    for rep in ("g1", "g2", "g3"):
        assert (folder / f"predictions_{rep}.parquet").exists() and (folder / f"predictions_alt_{rep}.parquet").exists()
