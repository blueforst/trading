"""Phase 30 · Track 3：体制内化 FiLM × 跨币种截面上下文 MLP ``mlp_film_ctx``（docs/PHASE30_REGISTER.md 第 3.6 节 / 口径 K30-12；docs/phase30_matrix.yaml
``track3_debt12_film_ctx``）。

覆盖：
一、参数量闭式恰 **10,501**（M0 9,637 + ``cs_alpha[96]`` + FiLM ``Linear(5 → 128)`` 768；矩阵 ``exact_trainable_params``），构网后强断言；
二、零初始化等价（规格书 5.1 构网铁律）：同一种子下主干与输出头的初始权重与 ``MlpMultitask`` 逐位相同、随机数流相同（新增部件不消耗随机数）、
   ``eval`` 模式输出与 ``MlpMultitask(x)`` 逐元素相同、``train`` 模式下同一随机数流的 Dropout 掩码相同；两个新增部件在初始化处梯度非零（不是死参数）；
三、截面性质：同一截面内行乱序不改变输出、不同截面互不串扰、``predict_sections`` 的批切法无关（float32 核内求和次序，容差 ``1e-6``）；
四、5 维市场上下文：手算例（有效行、单有效行、无有效行全 NaN、离散度总体标准差）、折内标准化只用拟合段的行、NaN 置 0、截断 ±5、列名对不上报错；
五、配置装载：正式配置相对骨架 ``p23_mlp_base_v2.yaml`` 只改运行名与 ``model.kind``；口径之外的组合（截面损失 / 训练安排三个开关 / 弱信号滤网 / 主动调仓日历 /
   纯监督路径 / 没有 cost_aware / 扩展特征）配置装载与训练入口都拒绝；``fold_code_modules`` 计入新模块；
六、正式配置冒烟（2 轮，六时点 + 并行选轮）：汇总 ``film_ctx`` 带跨种子 × 折的诊断、逐折登记 ``film_ctx``、参数量 10,501、Markdown 渲染。
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
import yaml

import test_phase10_ai_r15 as T10
from src import indep_ai as package
from src.config import REPO_ROOT, load_config
from src.indep_ai import cost_aware as ca
from src.indep_ai import cs_loss as csl
from src.indep_ai import dataset as ds
from src.indep_ai import models_film_ctx as fc
from src.indep_ai import models_mlp as mlp
from src.indep_ai import pipeline as ai
from src.indep_ai import report as rp
from src.indep_ai import train_schedule as ts

quiet, flat_config = T10.quiet, T10.flat_config
AI_DIR = REPO_ROOT / "configs/indep_ai"
MATRIX = yaml.safe_load((REPO_ROOT / "docs" / "phase30_matrix.yaml").read_text(encoding="utf-8"))["track3_debt12_film_ctx"]
FORMAL = AI_DIR / "p30_mlp_film_ctx.yaml"
EXPECTED_PARAMS = 10501
KERNEL_TOLERANCE = 1e-6  # float32 下同一截面换行数 / 换批形状时核内求和次序不同（实测约 2e-7）


def _model(seed: int, rows: int = 60, sections: int = 6, device: str = "cpu"):
    torch = pytest.importorskip("torch")
    torch.manual_seed(seed)
    model = fc.build_film_ctx(mlp.MlpParams()).to(device)
    generator = np.random.default_rng(11)
    x = torch.from_numpy(generator.normal(size=(rows, 28)).astype(np.float32)).to(device)
    sec = torch.from_numpy(np.repeat(np.arange(sections, dtype=np.int64), rows // sections).astype(np.int64)).to(device)
    ctx = torch.from_numpy(generator.normal(size=(rows, 5)).astype(np.float32)).to(device)
    return model, x, sec, ctx


# ======================================================================================
# 一、参数量闭式
# ======================================================================================
def test_the_closed_form_param_count_is_exactly_10501():
    p = mlp.MlpParams()
    trunk = 28 * p.hidden1 + p.hidden1 + 2 * p.hidden1 + p.hidden1 * p.hidden2 + p.hidden2 + 2 * p.hidden2  # fc1 + LN1 + fc2 + LN2
    heads = 5 * (p.hidden2 + 1)
    assert trunk + heads == mlp.param_count(mlp.MLP_MULTITASK, 28, p) == 9637  # M0
    assert fc.film_ctx_param_count(28, p) == 9637 + 96 + (5 * 128 + 128) == MATRIX["exact_trainable_params"] == EXPECTED_PARAMS == 9637 + 768 + 96
    assert fc.CTX_DIM == 5 == len(fc.CTX_NAMES) and fc.MLP_FILM_CTX == "mlp_film_ctx" == MATRIX["model_kind"] == ai.FILM_CTX
    assert fc.CTX_NAMES == tuple(MATRIX["context_features_5d"]) and fc.CTX_COLUMNS == ("ret_24h", "ret_168h", "vol_24h", "vol_168h")
    with pytest.raises(ValueError, match="28 维"):
        fc.build_film_ctx(p, in_features=34)
    model, *_ = _model(1)
    assert mlp.trainable_params(model) == EXPECTED_PARAMS and sum(int(v.numel()) for v in (model.cs_alpha, model.film.weight, model.film.bias)) == 864


# ======================================================================================
# 二、零初始化等价
# ======================================================================================
def test_zero_initialised_film_ctx_reproduces_m0_bitwise_on_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("本机没有 CUDA")
    device = "cuda"
    torch.manual_seed(7)
    m0 = mlp.build_mlp(mlp.MLP_MULTITASK, mlp.MlpParams()).to(device)
    state_m0 = torch.get_rng_state()
    torch.manual_seed(7)
    model, x, sec, ctx = _model(7, device=device)
    assert torch.equal(torch.get_rng_state(), state_m0)  # 新增部件不消耗随机数流
    assert all(torch.equal(m0.state_dict()[key], model.state_dict()[key]) for key in m0.state_dict())  # 主干 + 输出头逐位相同
    assert set(model.state_dict()) - set(m0.state_dict()) == {"cs_alpha", "film.weight", "film.bias"}
    assert all(float((model.state_dict()[key] == 0).all()) == 1.0 for key in ("cs_alpha", "film.weight", "film.bias"))  # 全零初始化
    m0.eval()
    model.eval()
    with torch.no_grad():
        a, b = m0(x), model(x, sec, ctx)
    assert torch.equal(a, b) and float((a - b).abs().max()) == 0.0 < MATRIX["zero_init_guarantee_tol"]
    m0.train()
    model.train()
    torch.manual_seed(3)
    with torch.no_grad():
        a = m0(x)
    torch.manual_seed(3)
    with torch.no_grad():
        b = model(x, sec, ctx)
    assert torch.equal(a, b)  # 同一随机数流下 Dropout 掩码相同
    model.train()
    out = model(x, sec, ctx)
    loss = out.pow(2).mean()
    grads = torch.autograd.grad(loss, (model.cs_alpha, model.film.weight, model.film.bias), retain_graph=True)
    assert all(float(g.abs().sum()) > 0.0 for g in grads)  # 初始化处两个新增部件都不是死参数（tanh'(0) = 1）
    assert float(grads[0].abs().max()) > 0.0 and float(grads[1].abs().max()) > 0.0


# ======================================================================================
# 三、截面性质
# ======================================================================================
def test_section_context_and_batching_invariances_on_cuda():
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, x, sec, ctx = _model(5, device=device)
    with torch.no_grad():  # 把两个新增部件推离零点：之后的输出才真正依赖截面均值与上下文
        model.cs_alpha.normal_(0.0, 0.5)
        model.film.weight.normal_(0.0, 0.3)
        model.film.bias.normal_(0.0, 0.3)
    model.eval()
    generator = np.random.default_rng(3)
    n = int(x.shape[0])
    perm = np.concatenate([np.arange(k * 10, (k + 1) * 10)[generator.permutation(10)] for k in range(6)])
    with torch.no_grad():
        base = model(x, sec, ctx).cpu().numpy()
        shuffled = model(x[perm], sec[perm], ctx[perm]).cpu().numpy()
    assert np.abs(base[perm] - shuffled).max() < KERNEL_TOLERANCE  # 同截面内行乱序不变
    other = x.clone()
    other[sec != 3] += 5.0  # 只改别的截面的行
    with torch.no_grad():
        moved = model(other, sec, ctx).cpu().numpy()
    assert np.abs(moved[sec.cpu() == 3] - base[sec.cpu() == 3]).max() < KERNEL_TOLERANCE  # 别的截面与截面 3 互不串扰
    sec_np = sec.cpu().numpy()
    whole = fc.predict_sections(model, x, sec_np, ctx, device)
    split = fc.predict_sections(model, x, sec_np, ctx, device, max_sections=1)
    assert np.abs(whole - split).max() < KERNEL_TOLERANCE and whole.shape == (n, 5)
    with pytest.raises(ValueError, match="非降"):
        fc.predict_sections(model, x, sec_np[::-1].copy(), ctx, device)
    torch.manual_seed(5)
    again, *_ = _model(5, device=device)
    assert all(torch.equal(p, q) for p, q in zip(model.trunk.parameters(), again.trunk.parameters(), strict=True))  # 同种子重建


# ======================================================================================
# 四、5 维市场上下文
# ======================================================================================
def test_raw_section_context_matches_a_hand_example_and_standardises_on_fit_rows_only():
    cols = fc.context_columns(None)
    assert cols == (2, 4, 6, 8) and tuple(ds.TABLE_FEATURES[index] for index in cols) == fc.CTX_COLUMNS
    tab = np.zeros((9, 28))
    tab[:, 2] = [0.01, -0.02, 0.03, 0.5, np.nan, 0.2, 0.0, 0.0, 0.0]
    tab[:, 4] = [0.05, 0.06, 0.07, 0.1, 0.1, 0.2, np.nan, 0.1, 0.1]
    tab[:, 6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    tab[:, 8] = [0.1, 0.2, 0.4, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
    hours = np.array([10, 10, 10, 11, 11, 11, 12, 12, 13])
    sections, ctx = fc.raw_section_context(tab, hours, cols)
    assert np.array_equal(sections, [0, 0, 0, 1, 1, 1, 2, 2, 3]) and ctx.shape == (4, 5)
    first = ctx[0]
    assert first[0] == pytest.approx(0.02 / 3) and first[1] == pytest.approx(0.18 / 3)  # 均值只认有效行
    assert first[2] == pytest.approx(0.2 / (0.7 / 3 + 1e-8))  # vol_24h 均值 ÷ (vol_168h 均值 + 1e-8)
    assert first[3] == pytest.approx(2 / 3) and first[4] == pytest.approx(np.std([0.01, -0.02, 0.03]))  # 广度与总体标准差
    assert ctx[1][0] == pytest.approx(0.35) and ctx[1][3] == pytest.approx(1.0) and ctx[1][4] == pytest.approx(0.15)  # 缺 ret_24h 的行不参与
    assert ctx[2][0] == 0.0 and ctx[2][4] == 0.0 and ctx[2][2] == pytest.approx(0.8 / (1.6 + 1e-8))  # 只有一个有效行：离散度 0
    empty = np.full((2, 28), np.nan)
    _, ctx_empty = fc.raw_section_context(empty, np.array([7, 7]), cols)
    assert np.isnan(ctx_empty).all()  # 没有有效行：五维全 NaN
    mean, std = fc.fit_standardization(ctx[sections])  # 逐维在 9 行上估计（每行等权：截面按行数加权）
    assert mean[0] == pytest.approx((3 * ctx[0][0] + 3 * 0.35 + 0.0 + 0.0) / 9) and std[0] == pytest.approx(np.std(np.repeat(ctx[:, 0], [3, 3, 2, 1])))
    z = fc.standardize_context(ctx, mean, std)
    assert np.abs(z).max() <= fc.CTX_CLIP and np.isnan(z).sum() == 0
    _, ctx_nan = fc.raw_section_context(empty, np.array([7, 8]), cols)
    assert (fc.standardize_context(ctx_nan, mean, std) == 0.0).all()  # NaN 置 0
    wide = fc.standardize_context(np.array([[1e6, -1e6, 0, 0, 0.0]]), mean, std)
    assert wide[0, 0] == fc.CTX_CLIP and wide[0, 1] == -fc.CTX_CLIP  # 截断 ±5
    constant = fc.fit_standardization(np.ones((4, 5)) * np.array([2.0, np.nan, 0.0, -1.0, 5.0]))
    assert constant[1][1] == 1.0 and constant[0][1] == 0.0 and constant[1][2] == 1.0  # 没有可估行 / std ≤ 0：(0, 1)
    with pytest.raises(ValueError, match="缺"):
        fc.context_columns(["ret_4h", "ret_12h"])  # 特征名里没有这四列
    assert fc.context_columns(list(ds.TABLE_FEATURES)) == cols
    with pytest.raises(ValueError, match="不一致"):
        fc.raw_section_context(tab, hours[:5], cols)
    groups = fc.modulation_groups(sections, np.zeros((9, 64)), np.ones((9, 64)), ctx)
    assert groups["n_sections"] == 4 and groups["groups"]["all"] == {
        "n_sections": 4, "gamma_mean": 0.0, "gamma_time_std": 0.0, "beta_mean": 1.0, "beta_time_std": 0.0, "cross_sectional_std": 0.0,
    }
    assert groups["groups"]["vol_ratio_ge_1"]["n_sections"] == 0 and groups["groups"]["breadth_gt_0_7"]["n_sections"] == 1 and groups["groups"]["breadth_lt_0_3"]["n_sections"] == 2


# ======================================================================================
# 五、配置装载
# ======================================================================================
def test_the_formal_config_only_changes_the_run_name_and_the_model_kind():
    config = load_config(FORMAL)
    assert config["model"]["kind"] == fc.MLP_FILM_CTX and config["run"]["name"] == "p30_mlp_film_ctx" == MATRIX["run"]["id"]
    base = flat_config(load_config(AI_DIR / "p23_mlp_base_v2.yaml"))
    mine = flat_config(config)
    changed = {key for key in base.keys() | mine.keys() if base.get(key) != mine.get(key)}
    assert changed == {"run.name", "model.kind"}
    loaded = ai.load_params(config, run_id="p30_mlp_film_ctx")
    assert loaded.model_kind == fc.MLP_FILM_CTX and loaded.n_table_features == 28 and loaded.model_label == ai.MODEL_LABELS[fc.MLP_FILM_CTX]
    assert isinstance(loaded.model_params, mlp.MlpParams) and loaded.cost_aware.enabled and loaded.trade_phases is not None and loaded.trade_phases.select_by_trade
    assert loaded.train_schedule == ts.TrainSchedule(boundary_version=ts.BOUNDARY_STRICT_V2) and loaded.training_curves and loaded.fold_cache
    assert fc.film_ctx_param_count(loaded.n_table_features, loaded.model_params) == EXPECTED_PARAMS
    assert ai.MODEL_KINDS[-1] == ai.PARAM_KINDS[-1] == fc.MLP_FILM_CTX and ai.EPOCH_LABELS[fc.MLP_FILM_CTX] == "训练轮"
    assert ai.fold_code_modules(fc.MLP_FILM_CTX) == ("models_film_ctx.py", "models_mlp.py", "dataset.py", "universe.py")
    assert "体制内化 FiLM" in loaded.model_detail() and "10,501" in loaded.model_detail() and "六时点" in loaded.config_line()
    smoke = ai.smoke_params(loaded)
    assert (smoke.model_params.max_epochs, smoke.model_params.patience) == (2, 1) and smoke.model_kind == fc.MLP_FILM_CTX
    assert "models_film_ctx" in package.__all__


def _formal() -> dict:
    return copy.deepcopy(load_config(FORMAL))


def test_load_params_and_the_trainer_refuse_combinations_outside_the_registered_scope():
    refusals = {  # 名字 → (改动, 报错里必须出现的文字)
        "截面损失": (lambda c: c["model"]["params"].update(cs_loss={"vol_weight_mode": "none", "lambda_ic": 0.1}), "cs_loss"),
        "样本次序": (lambda c: c["model"]["params"].update(sample_order="time"), "mlp_film_ctx"),
        "主标签跨度": (lambda c: c["model"]["params"].update(label_horizon_hours=48), "mlp_film_ctx"),
        "打乱块序": (lambda c: c["model"]["params"]["cost_aware"].update(shuffle_chunks=True), "mlp_film_ctx"),
        "弱信号滤网": (lambda c: c["trading"].update(weak_entry_filter_quantile=0.10), "弱信号滤网"),
        "主动调仓日历": (lambda c: c["trading"].update(decision_stride_days=2), "主动调仓日历"),
        "纯监督": (lambda c: c["model"]["params"]["cost_aware"].update(lambda_fee=0.0, lambda_gross=0.0), "λ_f / λ_g > 0"),
        "没有交易项": (lambda c: c["model"]["params"].pop("cost_aware"), "cost_aware"),
        "扩展特征": (lambda c: c["window"].update(extended_features=True), "28 维"),
        "Batch 2 特征组": (lambda c: c["window"].update(batch2_feature_groups=["pack_p"]), "28 维"),
        "跨尺度长周期特征": (lambda c: c["window"].update(multiscale_features=True), "28 维"),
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
    params = ai.load_params(_formal())
    time_ordered = ts.TrainSchedule(sample_order=ts.SAMPLE_TIME, boundary_version=ts.BOUNDARY_STRICT_V2)
    trainer_refusals = [  # (参数, 训练入口的关键字参数, 报错里必须出现的文字)：world 给 None——每一项都必须在读面板之前拒绝
        (params, {"cs_loss": csl.CsLossParams(vol_weight_mode="inv_sigma", lambda_ic=0.10)}, "截面损失"),
        (dataclasses.replace(params, train_schedule=time_ordered), {}, "训练安排三个开关"),
        (params, {"curves": False}, None),
        (dataclasses.replace(params, rules=dataclasses.replace(params.rules, weak_entry_filter_quantile=0.10)), {}, "弱信号滤网"),
        (dataclasses.replace(params, rules=dataclasses.replace(params.rules, decision_stride_days=2)), {}, "主动调仓日历"),
        (dataclasses.replace(params, cost_aware=dataclasses.replace(params.cost_aware, lambda_fee=0.0, lambda_gross=0.0)), {}, "纯监督"),
        (dataclasses.replace(params, model_kind=mlp.MLP_SINGLE), {}, "只配 model.kind"),
    ]
    for given, kwargs, message in trainer_refusals:
        if message is None:
            continue
        with pytest.raises(ValueError, match=message):
            ca.fit_predict_cost_aware(None, given, 1, 42, **kwargs)
    with pytest.raises(ValueError, match="均值必须恰为 1.0"):
        ca.fit_predict_cost_aware(None, params, 1, 42, decay=np.array([0.5, 1.0]))
    assert ca._training_switches_off(params) and params.trade_phases is not None  # 多时点 / 并行选轮在 FiLM 网络上可用


# ======================================================================================
# 六、正式配置冒烟
# ======================================================================================
@pytest.mark.slow
def test_the_formal_config_smoke_runs_through_the_six_phase_cost_aware_path(tmp_path):
    config = _formal()
    config["run"].update(output_dir=str(tmp_path / "unused"), reports_dir=str(tmp_path / "unused_reports"))
    summary = ai.run_indep_ai(config, smoke=True, save=False, console=quiet())
    assert summary["smoke"] and summary["model"]["kind"] == fc.MLP_FILM_CTX
    assert summary["model"]["n_params"] == EXPECTED_PARAMS and summary["model"]["n_features"] == 28
    assert summary["model"]["params"]["trade_phases"] == {"hours": [0, 4, 8, 12, 16, 20], "select_by_trade": True}
    film = summary["film_ctx"]
    assert film["n_runs"] > 0 and film["n_params_added"] == 864 and film["ctx_names"] == list(fc.CTX_NAMES)
    assert film["cs_alpha_abs_mean"]["median"] >= 0.0 and film["cs_alpha_abs_max"]["max"] >= film["cs_alpha_abs_mean"]["min"]
    assert set(film["test"]["groups"]) == {"vol_ratio_ge_1", "vol_ratio_lt_1", "breadth_gt_0_7", "breadth_lt_0_3", "all"}
    assert all(group["cross_sectional_std"] == 0.0 for group in film["test"]["groups"].values())
    for unit in summary["runs"].values():
        folds = [fold for member in unit["training"]["members"].values() for fold in member]
        assert folds and all(fold["n_params"] == EXPECTED_PARAMS and fold["n_features"] == 28 and "film_ctx" in fold for fold in folds)
        assert all(fold["film_ctx"]["test"]["cs_within_section_abs_dev_max"] == 0.0 for fold in folds)  # c_t 跨币共享：同截面 gamma 逐行相同
        assert all("trade_phases" in fold["cost_aware"] and fold["cost_aware"]["trade_phases"]["select_by_trade"]["alt_best_epoch"] >= 1 for fold in folds)
    markdown = rp.summary_markdown(summary)
    assert "体制内化 FiLM × 截面上下文 MLP" in markdown and "10,501" in markdown and "体制内化 FiLM 的只读诊断（阶段三十 Track 3" in markdown
    assert "拟合段指数时间衰减权重" not in markdown
    assert not (tmp_path / "unused").exists()
