"""Phase 30 · Step 0：Phase 28 外审缺陷 D01 / D02 的清零（docs/PHASE30_TASK_SPEC.md 2.1 节；docs/PHASE30_REGISTER.md 口径 K30-16）。

覆盖面：
1. **D02**：``cost_aware.gate_weight_dispersion`` 把 ``mlp_multiscale`` 测试段门控权重的离散度拆成「同截面币间」与「时序」两个口径——外审反例
   （上午全部 0.2、下午全部 0.8、等量样本）给出 ``cross_sectional_std_mean == 0.0`` / ``temporal_mean_std == 0.3`` / ``std == 0.3``（容差 1e-12）；
   手算参考（单币截面跳过、时序均值包含全部截面）；逐折登记 ``gate_weights`` 带上两个拆分子键；跨 ``种子 × 折`` 的汇总只在新登记都带它时才汇总。
2. **D01**：``mlp_multiscale`` + ``scale_gate`` 的训练曲线小节把「24H 主头损失」「早停依据 = 三头验证 Huber 的算术平均」「融合输出 mix_huber」分列；
   3 轮伪造历史让三头均值 / 24H 主头 / 融合输出的最小点分别落在第 1 / 2 / 3 轮，报告里的最佳轮与两列读数都取自第 1 轮（早停量最小的那一轮）；
   ``mlp_multitask`` 与 ``head_24h`` 的旧文案逐字节不变；早停量的算式抽成纯函数后逐位不变。
3. 阶段二十八已入库的 ``scale_gate`` 汇总（没有新登记键）按旧文案逐字节复现 ``summary.md``（历史层；本机没有入库文件时跳过）。
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
from landed_paths import normalize_text

from src.config import REPO_ROOT, load_config
from src.indep_ai import cost_aware as ca
from src.indep_ai import models_multiscale as msm
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp

AI_DIR = REPO_ROOT / "configs/indep_ai"
LANDED_GATE = REPO_ROOT / "reports/indep_ai/p28_ms_mlp_gate"


def test_d02_morning_0_2_afternoon_0_8_splits_into_zero_cross_sectional_and_0_3_temporal() -> None:
    hours = np.array([10, 10, 10, 16, 16, 16], dtype=np.int64)  # 上午一个截面 3 个币、下午一个截面 3 个币
    weights = np.array([[0.2], [0.2], [0.2], [0.8], [0.8], [0.8]])
    out = ca.gate_weight_dispersion(weights, hours)
    assert out["cross_sectional_std_mean"][0] == pytest.approx(0.0, abs=1e-12)
    assert out["temporal_mean_std"][0] == pytest.approx(0.3, abs=1e-12)
    assert float(weights.std(axis=0)[0]) == pytest.approx(0.3, abs=1e-12)  # 既有的 std（整折全部测试样本）口径不变
    assert out["n_sections"] == 2 and out["n_single_member_sections"] == 0 and "cross_sectional_std_mean" in ca.GATE_STD_NOTE
    assert "时间 × 币种" in ca.GATE_STD_NOTE


def test_d02_hand_reference_skips_single_member_sections_and_keeps_all_sections_in_time() -> None:
    hours = np.array([1, 1, 1, 2], dtype=np.int64)  # 截面 1：三个币；截面 2：单币
    weights = np.array([[0.1], [0.3], [0.5], [0.7]])
    out = ca.gate_weight_dispersion(weights, hours)
    pop_std = math.sqrt(((0.1 - 0.3) ** 2 + (0.3 - 0.3) ** 2 + (0.5 - 0.3) ** 2) / 3.0)
    assert out["cross_sectional_std_mean"][0] == pytest.approx(pop_std, abs=1e-12)  # 单币截面跳过，不把 0 拉低平均
    assert out["temporal_mean_std"][0] == pytest.approx(0.2, abs=1e-12)  # 均值序列 [0.3, 0.7] 的总体标准差
    assert out["n_sections"] == 2 and out["n_single_member_sections"] == 1
    alone = ca.gate_weight_dispersion(np.array([[0.4], [0.9]]), np.array([1, 2], dtype=np.int64))
    assert math.isnan(alone["cross_sectional_std_mean"][0]) and alone["temporal_mean_std"][0] == pytest.approx(0.25, abs=1e-12)
    two = ca.gate_weight_dispersion(np.array([[0.1, 0.5], [0.3, 0.5], [0.2, 0.2], [0.4, 0.2]]), np.array([1, 1, 2, 2], dtype=np.int64))
    assert two["cross_sectional_std_mean"][1] == pytest.approx(0.0, abs=1e-12) and two["temporal_mean_std"][1] == pytest.approx(0.15, abs=1e-12)  # 均值序列 [0.5, 0.2]
    with pytest.raises(ValueError, match="不一致"):
        ca.gate_weight_dispersion(np.ones((3, 1)), np.array([1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match=r"\[n, H\]"):
        ca.gate_weight_dispersion(np.ones(3), np.array([1, 2, 3], dtype=np.int64))


def _gate_row(weights: np.ndarray, hours: np.ndarray) -> dict:
    disp = ca.gate_weight_dispersion(weights, hours)
    return {"gate_weights": {"mean": [float(v) for v in weights.mean(axis=0)], "std": [float(v) for v in weights.std(axis=0)], **disp}}


def test_d02_multiscale_summary_aggregates_the_split_only_when_every_fold_row_carries_it() -> None:
    params = ai.load_params(load_config(AI_DIR / "p28_ms_mlp_gate.yaml"))
    hours = np.array([10, 10, 16, 16], dtype=np.int64)
    new_rows = [_gate_row(np.array([[0.2, 0.2, 0.2], [0.2, 0.2, 0.2], [0.8, 0.8, 0.8], [0.8, 0.8, 0.8]]), hours) for _ in range(2)]
    old_rows = [{"gate_weights": {"mean": [0.5, 0.5, 0.5], "std": [0.3, 0.3, 0.3]}} for _ in range(2)]

    def public(rows: list[dict]) -> dict:
        base = {"mix_huber": None, "val_horizon_huber": None, "fit_horizon_huber": None, "n_valid_labels": {name: {"fit": 1, "val": 1} for name in ("24", "72", "168")}}
        return {"g1": {"training": {"members": {"42": [{"multiscale": {**base, **row}} for row in rows]}}}}

    merged = ai.multiscale_summary(params, public(new_rows))
    assert merged["cross_sectional_std_mean"]["24"] == pytest.approx(0.0, abs=1e-12) and merged["temporal_mean_std"]["72"] == pytest.approx(0.3, abs=1e-12)
    assert merged["std_note"] == ca.GATE_STD_NOTE and merged["gate_std_median"]["24"] == pytest.approx(0.3, abs=1e-12)
    untouched = ai.multiscale_summary(params, public(old_rows))
    assert "cross_sectional_std_mean" not in untouched and "temporal_mean_std" not in untouched and "std_note" not in untouched
    mixed = ai.multiscale_summary(params, public([new_rows[0], old_rows[0]]))
    assert "cross_sectional_std_mean" not in mixed  # 旧登记混在里面时不汇总（阶段二十八的汇总形状不变）
    assert untouched == {"fusion_mode": msm.FUSION_SCALE_GATE, "n_runs": 2, "gate_weights": {name: {"median": 0.5, "min": 0.5, "max": 0.5} for name in ("24", "72", "168")},
                         "gate_std_median": {name: 0.3 for name in ("24", "72", "168")}, "val_horizon_huber_median": {name: None for name in ("24", "72", "168")},
                         "fit_horizon_huber_median": {name: None for name in ("24", "72", "168")}, "mix_huber_median": None,
                         "n_valid_labels": {name: {"fit": 2, "val": 2} for name in ("24", "72", "168")}, "label_reach_hours": msm.LABEL_REACH_HOURS, "rule": msm.RULE_TEXT}


def _ms_entry(epoch: int, h24: float, h72: float, h168: float, mix: float) -> dict:
    """``fit_predict_multiscale`` 逐轮登记的形状（fit / val 两段同口径曲线：主任务 = 24H 头、三个周期头的读数、scale_gate 的 mix_loss）。"""

    def side(main: float, m: float) -> dict:
        return {
            "main_loss": main, "n_main": 50, "n_main_finite": 50, "aux_losses": {name: 0.1 for name in ("ret_4h_res", "ret_12h_res", "vol_24h", "mdd_24h")},
            "n_aux": {"ret_4h_res": 50, "ret_12h_res": 50, "vol_24h": 50, "mdd_24h": 50}, "total_loss": main + 0.1, "mix_loss": m,
            "horizons": {"losses": {"24": main, "72": h72, "168": h168}, "n_valid": {"24": 50, "72": 50, "168": 50}},
        }

    hubers = [h24, h72, h168]
    return {"epoch": epoch, "train_loss": 0.5, "val_loss": ca.multiscale_early_stopping_loss(hubers, True), "val_horizon": hubers,
            "fit": side(h24 + 0.1, mix + 0.1), "val": side(h24, mix), "seconds": 0.1}


def _curves(params, history: list[dict]) -> tuple[dict, rp.Section]:
    best = min(range(len(history)), key=lambda k: (history[k]["val_loss"], k)) + 1  # 与训练循环同一规则：验证损失严格更小才替换（平局取最早）
    info = {"history": history, "curve_best": {"epoch": best, **history[best - 1]}}
    row = {"fold": 0, "n_fit": 100, "n_val": 50, "n_epochs": len(history), "best_epoch": best, "curve": ai.curve_digest(info)}
    curves = ai.training_curves_summary(params, {"g1": {"training": {"members": {"42": [row]}}}})
    sections = rp._phase15_sections({"training_curves": curves})
    assert len(sections) == 1 and curves["by_fold"]["0"]["best_epoch"]["median"] == best
    return curves, sections[0]


def test_d01_scale_gate_report_reads_the_best_epoch_of_the_three_head_mean_not_of_the_head_or_the_mix() -> None:
    # 三头均值 (0.2333 / 0.2833 / 0.35) 的最小点在第 1 轮；24H 主头 (0.30 / 0.25 / 0.35) 在第 2 轮；融合输出 mix (0.40 / 0.35 / 0.30) 在第 3 轮
    history = [_ms_entry(1, 0.30, 0.20, 0.20, 0.40), _ms_entry(2, 0.25, 0.30, 0.30, 0.35), _ms_entry(3, 0.35, 0.35, 0.35, 0.30)]
    curves, section = _curves(ai.load_params(load_config(AI_DIR / "p28_ms_mlp_gate.yaml")), history)
    row = section.rows[0]
    assert row[0] == "0" and row[4] == "1.0 [1.0, 1.0]"  # 最佳轮 = 第 1 轮（三头均值最小），不是第 2 / 第 3 轮
    assert row[2] == "0.300000 [0.300000, 0.300000]"  # 验证段 24H 主头损失取第 1 轮的 0.30，不是它自己的最小点 0.25
    assert row[7] == "0.500000 [0.500000, 0.500000]" and row[8] == "0.400000 [0.400000, 0.400000]"  # mix_huber 同样取第 1 轮（拟合段 0.50 / 验证段 0.40），不是 0.30
    assert section.header[1].startswith("拟合段 24H 主头损失") and section.header[2].startswith("验证段 24H 主头损失")
    assert "mix_huber" in section.title and "24H 主头 SmoothL1 与融合输出 mix_huber" in section.title
    assert "早停依据 = 24H / 72H / 168H 三头验证 Huber 的算术平均（val_loss）" in section.note and "同一份 float32 目标" not in section.note
    assert "拟合段 0.500000、验证段 0.400000" in section.note
    assert curves["early_stopping"]["criterion"] == "mean of the 24H / 72H / 168H validation Huber" and "早停依据" in curves["basis"]
    assert curves["median_val_mix"]["median"] == pytest.approx(0.40) and curves["median_val_main"]["median"] == pytest.approx(0.30)
    assert curves["median_val_main"]["median"] != pytest.approx(history[1]["val"]["main_loss"])


def test_d01_old_wording_and_selection_arithmetic_stay_byte_identical_for_other_models() -> None:
    assert ca.multiscale_early_stopping_loss([0.30, 0.20, 0.20], False) == 0.30  # head_24h：24H 头自己的 Huber
    assert ca.multiscale_early_stopping_loss([0.30, 0.20, 0.20], True) == float(np.mean([0.30, 0.20, 0.20]))  # scale_gate：算术平均（逐位）
    params = ai.load_params(load_config(AI_DIR / "p23_mlp_base_v2.yaml"))
    assert params.model_kind == "mlp_multitask"

    def entry(epoch: int, main: float) -> dict:
        side = {"main_loss": main, "n_main": 50, "n_main_finite": 50, "aux_losses": {"a": 0.1}, "n_aux": {"a": 50}, "total_loss": main + 0.025}
        return {"epoch": epoch, "train_loss": 0.5, "val_loss": main, "fit": {**side, "main_loss": main + 0.1}, "val": side, "seconds": 0.1}

    curves, section = _curves(params, [entry(1, 0.4), entry(2, 0.3), entry(3, 0.5)])
    assert "early_stopping" not in curves and "median_val_mix" not in curves and curves["by_fold"]["0"]["best_epoch"]["median"] == 2
    assert section.title == "同口径训练曲线（阶段十五-B；eval 模式、同一轮权重，最佳轮上的主任务 SmoothL1）"
    assert section.header == ("折", "拟合段主任务损失（跨种子中位 [min, max]）", "验证段主任务损失（跨种子中位 [min, max]）", "中位之差（验证 − 拟合）",
                              "最佳轮（中位 [min, max]）", "跑过轮数（中位）", "种子数")
    assert "损失与早停盯的是同一份 float32 目标；拟合段损失是训练结束后在同一轮权重、关闭 Dropout 时回算的，不是训练态的逐批平均。" in section.note
    assert "mix_huber" not in section.note and len(section.rows[0]) == 7
    head, _ = _curves(ai.load_params(load_config(AI_DIR / "p28_ms_mlp_24h.yaml")), [_ms_entry(1, 0.4, 0.2, 0.2, 0.3), _ms_entry(2, 0.3, 0.2, 0.2, 0.2)])
    assert "early_stopping" not in head and "与早停用的是同一份 float32 目标" in head["basis"]  # head_24h：早停盯的就是 24H 头，旧文案准确


@pytest.mark.historical
@pytest.mark.skipif(not (LANDED_GATE / "summary.json").exists(), reason="本机没有阶段二十八的入库汇总")
def test_d01_landed_scale_gate_summary_reproduces_byte_for_byte_with_the_old_wording() -> None:
    summary = json.loads((LANDED_GATE / "summary.json").read_text(encoding="utf-8"))
    assert summary["model"]["kind"] == "mlp_multiscale" and summary["multiscale"]["fusion_mode"] == msm.FUSION_SCALE_GATE
    assert "early_stopping" not in summary["training_curves"] and "cross_sectional_std_mean" not in summary["multiscale"]["gate_weights"]["24"]
    landed = normalize_text((LANDED_GATE / "summary.md").read_text(encoding="utf-8"))
    assert normalize_text(rp.summary_markdown(summary)) == landed.replace("\r\n", "\n")
    assert "损失与早停盯的是同一份 float32 目标" in landed  # 已入库的文案原样保留（口径 K30-16）；准确表述见新渲染与横向对比报告的 D01 注记
    copy_summary = copy.deepcopy(summary)
    copy_summary["training_curves"]["early_stopping"] = {"text": "早停依据 = 三头均值", "main_loss_column": "24H 头", "mix_huber_column": "融合输出对 24H"}
    copy_summary["training_curves"]["by_fold"]["0"]["fit_mix"] = copy_summary["training_curves"]["by_fold"]["0"]["fit_main"]
    copy_summary["training_curves"]["by_fold"]["0"]["val_mix"] = copy_summary["training_curves"]["by_fold"]["0"]["val_main"]
    assert "早停依据 = 三头均值" in rp.summary_markdown(copy_summary)  # 切换只以新登记键为条件：同一份入库汇总加上键后才换文案
