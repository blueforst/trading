"""阶段二十四 Track 1B：横截面注意力多任务网络 ``mlp_cs_attn``（docs/PHASE24_REGISTER.md 第 3.4 节、docs/phase24_matrix.yaml ``track1b_cs_attn``）。

覆盖：
一、参数量闭式 31,781（矩阵 ``expected_params``；Stem 1,984 + LN 128 + MHA 16,640 + LN 128 + FFN 12,448 + LN_out 128 + 输出头 325）；
二、网络的因果与集合性质（同一份权重下）：不同决策时点的截面互不串扰（逐位 0）、补零槽位的内容严格无关（逐位 0）、截面内置换等变
   （float32 核内求和次序随行数变化，容差 1e-6）、预测入口按截面切批的结果与批的切法无关（同上）、同种子重建的权重与预测逐位相同；
三、配置装载：正式配置与矩阵逐项相同、相对骨架 ``p23_mlp_base_v2`` 只改登记的键；口径 K11 之外（多时点 / 截面损失 / 训练安排三个开关 /
   训练曲线登记 / 弱信号滤网 / 主动调仓日历 / 纯监督路径 / 没有 cost_aware 块）配置装载与训练入口都拒绝；只写 ``boundary_version: strict_v2``
   的训练安排对象不算「训练安排打开」；
四、正式配置冒烟（2 轮）：走单时点成本感知路径，汇总登记参数量 / 输入宽度 / 交易项，不登记训练曲线。
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
import yaml
from pathlib import Path

import test_phase10_ai_r15 as T10
from src.config import REPO_ROOT, load_config
from src.indep_ai import cost_aware as ca
from src.indep_ai import cs_loss as csl
from src.indep_ai import models_cs_attn as csa
from src.indep_ai import models_mlp as mlp
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import train_schedule as ts

quiet, flat_config = T10.quiet, T10.flat_config
AI_DIR = REPO_ROOT / "configs" / "indep_ai"
MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase24_matrix.yaml").read_text(encoding="utf-8"))["track1b_cs_attn"]
FORMAL = AI_DIR / "p24_mlp_cs_attn.yaml"
EXPECTED_PARAMS = 31781
KERNEL_TOLERANCE = 1e-6  # float32 下同一截面换行数 / 换批形状时核内求和次序不同：实测 2.4e-7 ~ 2.7e-7


# ======================================================================================
# 一、参数量闭式
# ======================================================================================
def test_the_closed_form_param_count_is_31781_and_sums_by_block():
    params = csa.CsAttnParams()
    width, hidden = params.stem_dim, params.ffn_hidden
    stem = 28 * width + width + 2 * width  # Linear(28, 64) + LayerNorm(64)
    attention = width * 3 * width + 3 * width + width * width + width  # qkv Linear(64, 192) + out Linear(64, 64)——与 nn.MultiheadAttention(64, 4) 相同
    ffn = width * hidden + hidden + hidden * width + width  # Linear(64, 96) + Linear(96, 64)
    head = width * csa.N_HEADS_OUT + csa.N_HEADS_OUT  # Linear(64, 5)
    assert (stem, attention, ffn, head) == (1984, 16640, 12448, 325)
    blocks = stem + 128 + attention + 128 + ffn + 128 + head  # Stem + LN1 + MHA + LN2 + FFN + LN_out + 输出头
    assert csa.cs_attn_param_count(28, params) == blocks == MATRIX["expected_params"] == EXPECTED_PARAMS
    assert csa.N_HEADS_OUT == 5 == 1 + len(mlp.AUX_NAMES) == MATRIX["architecture"]["heads"]
    wider = csa.cs_attn_param_count(28, dataclasses.replace(params, ffn_hidden=192, stem_dim=128, num_heads=8))
    # Stem + LN1 + MHA + LN2 + FFN + LN_out + 输出头（LayerNorm(w) 有 2w 个参数）
    assert wider == (28 * 128 + 128 + 256) + 256 + (128 * 384 + 384 + 128 * 128 + 128) + 256 + (128 * 192 + 192 + 192 * 128 + 128) + 256 + (128 * 5 + 5)
    assert wider == 120901 > EXPECTED_PARAMS
    assert csa.CS_ATTN == "mlp_cs_attn" == MATRIX["model_kind"] == ai.CS_ATTN
    with pytest.raises(ValueError, match="整除"):
        csa.CsAttnParams(stem_dim=60, num_heads=8)
    with pytest.raises(ValueError, match=">= 1"):
        csa.CsAttnParams(num_heads=0)


# ======================================================================================
# 二、网络的因果与集合性质
# ======================================================================================
def _model(seed: int):  # torch 只在这里惰性导入（没装 indep_ai extra 的环境里上面的闭式用例照常可跑）
    torch = pytest.importorskip("torch")
    torch.manual_seed(seed)
    model = csa.build_cs_attn(csa.CsAttnParams(), 28).eval()
    generator = torch.Generator().manual_seed(3)
    rows = torch.randn(11, 28, generator=generator).to(next(model.parameters()).device)
    sections = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2], device=rows.device)  # 三个决策时点：4 / 2 / 5 个合约
    return model, rows, sections


def test_attention_never_crosses_time_is_equivariant_and_ignores_padding_content():
    model, rows, sections = _model(0)
    torch = pytest.importorskip("torch")
    with torch.no_grad():
        full = model(rows, sections)
        # 不同决策时点互不串扰：把时点 0 的一行加上 100，时点 1 / 2 的输出逐位不变（时点 0 自己的输出变了）
        moved = rows.clone()
        moved[0] += 100.0
        again = model(moved, sections)
        assert float((again[4:] - full[4:]).abs().max()) == 0.0 and float((again[:4] - full[:4]).abs().max()) > 0.1
        # 补零槽位的内容严格无关：同一个 [3, 5, 28] 批里把补零槽位从 0 换成任意数，有效位置的输出逐位不变
        packed = torch.zeros(3, 5, 28, device=rows.device)
        padding = torch.ones(3, 5, dtype=torch.bool, device=rows.device)
        for k, (start, stop) in enumerate(((0, 4), (4, 6), (6, 11))):
            packed[k, : stop - start] = rows[start:stop]
            padding[k, : stop - start] = False
        clean = model.forward_sections(packed, padding)
        garbage = packed.clone()
        garbage[padding] = 1e3
        assert float((model.forward_sections(garbage, padding)[~padding] - clean[~padding]).abs().max()) == 0.0
        assert float((clean[~padding] - full).abs().max()) == 0.0  # 按行入口补零拼出的就是同一个批 → 逐位相同
        # 截面内置换等变：时点内换顺序，输出跟着换
        order = torch.tensor([2, 0, 3, 1, 9, 6, 10, 7, 8, 4, 5], device=rows.device)
        permuted = model(rows[order], sections[order])
        assert float((permuted[torch.argsort(order)] - full).abs().max()) <= KERNEL_TOLERANCE
        # 预测入口：按截面切批，一个截面永不拆开 → 结果与批的切法无关
        ids = sections.cpu().numpy()
        whole = csa.predict_sections(model, rows, ids, str(rows.device))
        one_at_a_time = csa.predict_sections(model, rows, ids, str(rows.device), max_sections=1)
        assert whole.shape == (11, csa.N_HEADS_OUT) and whole.dtype == np.float64 and np.isfinite(whole).all()
        assert float(np.abs(whole - one_at_a_time).max()) <= KERNEL_TOLERANCE
        assert float(np.abs(whole - full.cpu().numpy()).max()) <= KERNEL_TOLERANCE
    assert csa.section_ids(np.array([5, 5, 5, 9, 9, 12])).tolist() == [0, 0, 0, 1, 1, 2]
    with pytest.raises(ValueError, match="非降"):
        csa.predict_sections(model, rows, np.array([1, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2]), str(rows.device))
    assert csa.PREDICT_SECTIONS == 4096 and isinstance(csa.last_shared_layer(model), torch.nn.Linear)
    assert csa.last_shared_layer(model) is model.ffn[3] and csa.last_shared_layer(model).out_features == 64


def test_the_same_seed_rebuilds_the_same_weights_and_predictions():
    first, rows, sections = _model(7)
    again, _, _ = _model(7)
    other, _, _ = _model(8)
    left = [parameter.detach().cpu().numpy() for parameter in first.parameters()]
    assert all(np.array_equal(a, b) for a, b in zip(left, (p.detach().cpu().numpy() for p in again.parameters()), strict=True))
    assert any(not np.array_equal(a, b) for a, b in zip(left, (p.detach().cpu().numpy() for p in other.parameters()), strict=True))
    torch = pytest.importorskip("torch")
    with torch.no_grad():
        assert torch.equal(first(rows, sections), again(rows, sections))
        assert not torch.equal(first(rows, sections), other(rows, sections))
    assert len(left) == 20 and sum(a.size for a in left) == EXPECTED_PARAMS  # 10 个带偏置的层（Stem / LN1 / qkv / out / LN2 / FFN×2 / LN_out / 头）= 20 个张量


# ======================================================================================
# 三、配置装载
# ======================================================================================
def test_the_formal_config_matches_the_matrix_and_the_skeleton():
    config = load_config(FORMAL)
    architecture, training = MATRIX["architecture"], MATRIX["training"]
    params = config["model"]["params"]
    assert config["model"]["kind"] == csa.CS_ATTN and config["run"]["name"] == "p24_mlp_cs_attn" == MATRIX["runs"][0]["id"]
    assert MATRIX["runs"][0]["config"] == "configs/indep_ai/p24_mlp_cs_attn.yaml" and MATRIX["in_features"] == 28
    assert (params["stem_dim"], params["num_heads"], params["ffn_hidden"], params["dropout"]) == (
        architecture["stem_dim"], architecture["num_heads"], architecture["ffn_hidden"], architecture["dropout"],
    )
    assert architecture["attn_layers"] == 1 and architecture["positional_encoding"] == "none"
    for key in ("lr", "weight_decay", "max_epochs", "patience", "grad_clip", "aux_weight", "smooth_l1_beta"):
        assert params[key] == training[key], key
    assert config["run"]["seeds"] == training["seeds"] and config["run"]["fold_cache"] is training["fold_cache"] is True and training["workers"] == 3
    block = training["cost_aware"]
    assert (params["cost_aware"]["lambda_fee"], params["cost_aware"]["lambda_gross"], params["cost_aware"]["chunk_days"]) == (
        block["lambda_fee"], block["lambda_gross"], block["chunk_days"],
    )
    assert params["short_slope_fixed"] is block["short_slope_fixed"] is True and block["trade_phases"] is None
    assert "trade_phases" not in params and "select_by_trade" not in params and "training_curves" not in config["diagnostics"]
    assert "strict_v2" in MATRIX["window"] and params["boundary_version"] == "strict_v2"
    assert set(params) == {"stem_dim", "num_heads", "ffn_hidden", "dropout", "lr", "weight_decay", "max_epochs", "patience", "grad_clip",
                           "smooth_l1_beta", "aux_weight", "device", "boundary_version", "short_slope_fixed", "cost_aware"}
    # 相对骨架 p23_mlp_base_v2（28 维 strict_v2 基线 M0_v2）只改：运行名、模型种类、模型常数、去掉多时点 / 并行选轮 / 训练曲线登记
    base = flat_config(load_config(AI_DIR / "p23_mlp_base_v2.yaml"))
    mine = flat_config(config)
    changed = {key for key in base.keys() | mine.keys() if base.get(key) != mine.get(key)}
    assert changed == {
        "run.name", "model.kind", "diagnostics.training_curves",
        "model.params.hidden1", "model.params.hidden2", "model.params.batch_size",
        "model.params.stem_dim", "model.params.num_heads", "model.params.ffn_hidden",
        "model.params.trade_phases", "model.params.select_by_trade",
    }
    loaded = ai.load_params(config)
    assert loaded.model_kind == csa.CS_ATTN and loaded.n_table_features == 28 and loaded.model_label == ai.MODEL_LABELS[csa.CS_ATTN]
    assert isinstance(loaded.model_params, csa.CsAttnParams) and isinstance(loaded.cost_aware, ca.CostAwareParams)
    assert loaded.cost_aware.enabled and ca._training_switches_off(loaded)
    assert loaded.train_schedule == ts.TrainSchedule(boundary_version=ts.BOUNDARY_STRICT_V2)
    assert loaded.trade_phases is None and loaded.cs_loss is None and loaded.short_slope_fixed
    assert csa.cs_attn_param_count(loaded.n_table_features, loaded.model_params) == EXPECTED_PARAMS
    smoke = ai.smoke_params(loaded)
    assert (smoke.model_params.max_epochs, smoke.model_params.patience) == (2, 1) and smoke.model_params == dataclasses.replace(
        loaded.model_params, max_epochs=2, patience=1,
    )
    detail = loaded.model_detail()
    assert "横截面注意力多任务网络" in detail and "31,781" in detail and "4 头" in detail


def _formal() -> dict:
    return copy.deepcopy(load_config(FORMAL))


def test_load_params_refuses_combinations_outside_k11():
    with pytest.raises(ValueError, match="未约定"):
        ai.load_params({**_formal(), "model": {**_formal()["model"], "params": {**_formal()["model"]["params"], "hidden1": 96}}})
    with pytest.raises(ValueError, match="未约定"):
        ai.load_params({**_formal(), "model": {**_formal()["model"], "params": {**_formal()["model"]["params"], "batch_size": 256}}})
    refusals = {  # 名字 → (改动, 报错里必须出现的文字)
        "多时点": (lambda c: c["model"]["params"].update(trade_phases=[0, 4, 8, 12, 16, 20]), "trade_phases"),
        "并行选轮": (lambda c: c["model"]["params"].update(select_by_trade=True), "select_by_trade"),
        "截面损失": (lambda c: c["model"]["params"].update(cs_loss={"vol_weight_mode": "none", "lambda_ic": 0.1}), "cs_loss"),
        "样本次序": (lambda c: c["model"]["params"].update(sample_order="time"), "mlp_cs_attn"),
        "主标签跨度": (lambda c: c["model"]["params"].update(label_horizon_hours=48), "mlp_cs_attn"),
        "打乱块序": (lambda c: c["model"]["params"]["cost_aware"].update(shuffle_chunks=True), "mlp_cs_attn"),
        "训练曲线": (lambda c: c["diagnostics"].update(training_curves=True), "training_curves"),
        "弱信号滤网": (lambda c: c["trading"].update(weak_entry_filter_quantile=0.10), "弱信号滤网"),
        "主动调仓日历": (lambda c: c["trading"].update(decision_stride_days=2), "主动调仓日历"),
        "纯监督": (lambda c: c["model"]["params"]["cost_aware"].update(lambda_fee=0.0, lambda_gross=0.0), "λ_f / λ_g > 0"),
        "没有交易项": (lambda c: c["model"]["params"].pop("cost_aware"), "cost_aware"),
        "不是这个模型": (lambda c: c["model"].update(kind="lgbm"), "未约定"),
    }
    for name, (mutate, message) in refusals.items():
        config = _formal()
        mutate(config)
        try:
            ai.load_params(config)
        except ValueError as error:
            assert message in str(error), (name, str(error))
        else:
            raise AssertionError(f"{name}：配置装载没有拒绝")
    # 关闭的截面损失块（全关）与没有这个块等价：不算打开
    off = _formal()
    off["model"]["params"]["cs_loss"] = {"vol_weight_mode": "none", "lambda_ic": 0.0}
    assert ai.load_params(off).cs_loss is None


def test_the_trainer_refuses_the_same_combinations_before_touching_the_panel():
    params = ai.load_params(_formal())
    time_ordered = ts.TrainSchedule(sample_order=ts.SAMPLE_TIME, boundary_version=ts.BOUNDARY_STRICT_V2)
    six = ca.parse_trade_phases({"trade_phases": [0, 4, 8, 12, 16, 20], "select_by_trade": True})
    refusals = [  # (参数, 训练入口的关键字参数, 报错里必须出现的文字)：world 给 None——每一项都必须在读面板之前拒绝
        (dataclasses.replace(params, train_schedule=time_ordered), {}, "训练安排三个开关"),
        (params, {"trade_phases": six}, "多时点"),
        (params, {"cs_loss": csl.CsLossParams(vol_weight_mode="inv_sigma", lambda_ic=0.10)}, "截面损失"),
        (dataclasses.replace(params, train_schedule=ts.TrainSchedule(label_horizon_hours=48, boundary_version=ts.BOUNDARY_STRICT_V2)), {}, "训练安排三个开关"),
        (params, {"curves": True}, "training_curves"),
        (dataclasses.replace(params, rules=dataclasses.replace(params.rules, weak_entry_filter_quantile=0.10)), {}, "弱信号滤网"),
        (dataclasses.replace(params, rules=dataclasses.replace(params.rules, decision_stride_days=2)), {}, "主动调仓日历"),
        (dataclasses.replace(params, cost_aware=dataclasses.replace(params.cost_aware, lambda_fee=0.0, lambda_gross=0.0)), {}, "纯监督"),
        (dataclasses.replace(params, model_kind=mlp.MLP_SINGLE), {}, "只配 model.kind"),
    ]
    for given, kwargs, message in refusals:
        with pytest.raises(ValueError, match=message):
            ca.fit_predict_cost_aware(None, given, 1, 42, **kwargs)
    assert not ca._training_switches_off(dataclasses.replace(params, train_schedule=time_ordered)) and ca._training_switches_off(params)
    assert six.enabled and csl.CsLossParams(vol_weight_mode="inv_sigma", lambda_ic=0.10).enabled


# ======================================================================================
# 四、正式配置冒烟
# ======================================================================================
@pytest.mark.slow
def test_the_formal_config_smoke_runs_on_the_single_phase_cost_aware_path(tmp_path):
    config = _formal()
    config["run"].update(output_dir=str(tmp_path / "unused"), reports_dir=str(tmp_path / "unused_reports"))
    summary = ai.run_indep_ai(config, smoke=True, save=False, console=quiet())
    assert summary["smoke"] and summary["model"]["kind"] == csa.CS_ATTN
    assert summary["model"]["n_params"] == EXPECTED_PARAMS and summary["model"]["n_features"] == 28
    assert summary["model"]["params"] == {
        "stem_dim": 64, "num_heads": 4, "ffn_hidden": 96, "dropout": 0.2, "lr": 0.001, "weight_decay": 0.001, "max_epochs": 2, "patience": 1,
        "grad_clip": 1.0, "smooth_l1_beta": 1.0, "aux_weight": 0.25, "device": "auto", "boundary_version": "strict_v2", "short_slope_fixed": True,
    }
    assert "trade_phases" not in summary["model"] and "cs_loss" not in summary["model"] and "training_curves" not in summary
    assert summary["model"]["cost_aware"]["lambda_fee"] == 0.30 and summary["model"]["cost_aware"]["lambda_gross"] == 0.03
    assert summary["model"]["cost_aware"]["chunk_days"] == 20 and "shuffle_chunks" not in summary["model"]["cost_aware"]
    assert summary["train_schedule"]["sample_order"] == "shuffle" and summary["train_schedule"]["label_horizon_hours"] is None
    assert summary["train_schedule"]["shuffle_chunks"] is False  # 三个训练开关全关（只有边界口径 strict_v2 登记在 model.params 与逐折里）
    assert summary["model"]["params"]["boundary_version"] == "strict_v2" and summary["model"]["params"]["short_slope_fixed"] is True
    for unit in summary["runs"].values():
        folds = [fold for member in unit["training"]["members"].values() for fold in member]
        assert folds and all(fold["n_params"] == EXPECTED_PARAMS and fold["n_features"] == 28 for fold in folds)
        assert all(fold["device"] in ("cpu", "cuda") and fold["best_epoch"] is not None and "cost_aware" in fold for fold in folds)
        assert all("curve" not in fold and "train_schedule" in fold and fold["train_schedule"]["boundary_version"] == "strict_v2" for fold in folds)
    markdown = rp.summary_markdown(summary)
    assert "横截面注意力多任务网络" in markdown and "31,781" in markdown and "六时点" not in markdown
    assert not (tmp_path / "unused").exists()


# ======================================================================================
# 零重训衍生（登记第 3.4 节第 8 条）：融合场配置与「融合预测 + R0_DEF + D 路径」的叠加格
# ======================================================================================
@pytest.mark.slow
def test_track1b_blend_config_and_the_regime_d_overlay_cell_land_through_the_p23_path(tmp_path: Path) -> None:
    import json

    from scripts.run_phase23_cells import _fabricate_smoke
    from src.indep_ai import backtester as bt
    from src.indep_ai import cells as ce

    cell, resize = ce.p24_blend_cell(yaml.safe_load((AI_DIR.parent.parent / "docs" / "phase24_matrix.yaml").read_text(encoding="utf-8")))
    assert (cell.id, cell.track, cell.kind, cell.mode, cell.prediction_run, cell.path, cell.alt) == (
        "p24_blend_csattn_reg_d", "1b", "overlay", "defensive", "p24_blend_lgbm_csattn", "D", False,
    )
    blend = [run for run in MATRIX["runs"] if run.get("type") == "zero_retrain_blend"][0]
    assert blend["sources"] == ["p23_lgbm_base_v2", "p24_mlp_cs_attn"] and blend["config"] == "configs/indep_ai/p24_blend_lgbm_csattn.yaml"
    cfg = yaml.safe_load((AI_DIR / "p24_blend_lgbm_csattn.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((AI_DIR / "p23_lgbm_base_v2.yaml").read_text(encoding="utf-8"))
    assert cfg["run"]["name"] == "p24_blend_lgbm_csattn" and cfg["run"]["seeds"] == base["run"]["seeds"]
    cfg["run"]["name"] = base["run"]["name"]
    assert cfg == base  # 配置正文 = L0_v2 的配置，只改运行名（与阶段二十三的融合场同一做法）
    matrix23 = yaml.safe_load((REPO_ROOT / "docs" / "phase23_matrix.yaml").read_text(encoding="utf-8"))
    rules = ce.p23_rules(REPO_ROOT, matrix23, cell)
    assert resize == rules.resize_fraction == 0.5 and rules.regime_scale_mode == "defensive" and rules.execution_watch is True  # 与 REGIME_D 同一套规则
    assert rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative and rules.weak_entry_filter_quantile == 0.0

    # 冒烟（合成面板 + 伪造的融合组级预测）：走的就是阶段二十三 REGIME_D 的那条代码路径，只是换预测集与报告抬头，落到 phase24_research/runs/
    fake = tmp_path / "fake"
    params = ai.smoke_params(ce.p23_params(REPO_ROOT, cell))
    world = ai.build_world(params, smoke=True)
    worlds = ce.P23Worlds(REPO_ROOT, smoke=True, out_root=fake)
    label = (REPO_ROOT / ce.LOCAL_ROOT / cell.prediction_run).as_posix()
    worlds.fabricated[label] = _fabricate_smoke(fake, world, label, seed=5)
    landed = ce.p24_land_blend_cell(REPO_ROOT, matrix23, worlds, log=lambda line: None)
    assert landed == fake / ce.P24_RUNS_DIR / "p24_blend_csattn_reg_d"
    assert sorted(path.name for path in landed.iterdir()) == ["_complete.json", "_source.json", "config_snapshot.yaml", "summary.json", "summary.md"]
    assert ce.cell_state(landed) == {"state": ce.STATE_COMPLETED, "missing": [], "marker": "sealed"}
    summary = json.loads((landed / "summary.json").read_text(encoding="utf-8"))
    assert (summary["cell"], summary["track"], summary["kind"], summary["stage"]) == ("p24_blend_csattn_reg_d", "1b", "blend_overlay", ce.P24_STAGE)
    assert (summary["mode"], summary["path"], summary["prediction_run"]) == ("defensive", "D", "p24_blend_lgbm_csattn")
    assert summary["rules"]["resize_fraction"] == 0.5 and summary["path_switch"] == {"phase_budget": None, "resize_fraction": 0.5}
    assert summary["regime"]["code"] == "R0_DEF" and summary["regime"]["n_hours"] > 0 and summary["constrained"] is False
    assert set(summary["groups"]) == {"g1", "g2", "g3"} and set(summary["groups"]["g1"]["phases"]) == {str(hour) for hour in bt.PHASE_HOURS}
    assert isinstance(summary["prediction_sha256"], dict)  # 冒烟的伪造预测没有登记 SHA-256（正式格在这里是三份组级文件的指纹）
    text = (landed / "summary.md").read_text(encoding="utf-8")
    assert text.startswith("# 阶段二十四 Track 1B 格 p24_blend_csattn_reg_d（融合预测 + R0_DEF + D 路径；对照阶段二十三的 REGIME_D，Track 1b，路径 D）")
    assert "叠加 Regime 模式 `defensive`" in text and "预测集 `p24_blend_lgbm_csattn`" in text and "阶段二十三格" not in text
    snap = yaml.safe_load((landed / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snap["cell"]["track"] == "1b" and snap["cell"]["path_switch"]["resize_fraction"] == 0.5
    assert (snap["resolved"]["trading"]["regime_scale_mode"], snap["resolved"]["trading"]["resize_fraction"]) == ("defensive", 0.5)
    assert (fake / ce.P24_DETAIL_DIR / "p24_blend_csattn_reg_d" / "fills_g1.csv").exists()
    with pytest.raises(FileExistsError, match="每格只跑一次"):
        ce.p24_land_blend_cell(REPO_ROOT, matrix23, worlds, log=lambda line: None)
