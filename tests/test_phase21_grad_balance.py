"""阶段二十一：梯度平衡治本（降 ``lambda_gross`` 压极差）+ 多进程训练提速的单测（docs/PHASE21_REGISTER.md）。

覆盖：
1. ``--workers`` 多进程种子并行（P0 工程）：种子切片；``workers == 1`` 走原单进程循环；``workers > 1`` 时与单进程逐位一致——集成成员的
   样本外预测、逐折训练登记、按折完成标记（含两个独立进程算出的输入指纹）、基准档账本与落盘产物；CPU 设备 ``max abs diff == 0``，
   CUDA 设备如实记录；单模型路径与双树集成路径同样逐位一致；子进程的错误在主进程重新抛出；``--reuse-preds`` 时不生效；
   ``--workers`` 只是命令行开关、不新增配置键、不进快照；``p21_*`` 运行抬头标阶段二十一；
2. 配置登记：8 份 ``p21_*.yaml`` 与 ``docs/phase21_matrix.yaml`` 及登记第 5 节逐键相符（相对骨架的差异键、λ、执行档、复用来源的六段配置、
   统一 P0 执行基线、按折完成标记）；
3. 横向对比 ``src/indep_ai/compare_p21.py``：16 组登记对照、G2 六项双参照 + 第七项观察门槛的纯函数判定、伪造入库树上的完整报告、
   阶段隔离与落盘复现。
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from landed_paths import T3_ONLY, needs_rule_sources
import test_phase9_indep_ai as T9
import test_phase10_ai_r15 as T10
import test_phase20_compare as T20C
try:
    import torch
except ModuleNotFoundError:  # 只装 CPU 依赖组合的环境（uv sync --group dev，没有 --extra indep_ai）：用到张量自动求导的用例按 needs_torch 跳过，助手照常可导入
    torch = None
import yaml
from test_phase4_meta_ai import imported_modules, src_roots
from test_phase5_carry import assert_tables_well_formed

import src.indep_ai as src_indep_ai
from scripts.compare_phase21 import LABELS, QUESTIONS
from scripts.compare_phase21 import main as cli21
from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import compare_p21 as cp
from src.indep_ai import dsr
from src.indep_ai import pipeline as ai

needs_torch = pytest.mark.skipif(torch is None, reason="没有安装 torch（可选依赖组 indep_ai）：用到张量自动求导的用例跳过")

AI_DIR = REPO_ROOT / "configs" / "indep_ai"
DOC_DIR = REPO_ROOT / "docs"
TIMING: frozenset[str] = frozenset({"seconds", "peak_gpu_mb", "peak_rss_mb", "elapsed_sec", "build_seconds", "created_at"})  # 随进程变化的字段


def _strip(value: Any) -> Any:
    """去掉时间戳、计时、内存与显存峰值之后的汇总（递归）。"""
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items() if key not in TIMING}
    if isinstance(value, (list, tuple)):
        return [_strip(item) for item in value]
    return value


def _diff_paths(left: Any, right: Any, prefix: str = "") -> list[str]:
    """两份汇总逐叶子比较（NaN 视为相同；数值不做任何舍入），返回取值不同的路径。"""
    if isinstance(left, dict) and isinstance(right, dict):
        out: list[str] = []
        for key in sorted({*left, *right}, key=str):
            name = f"{prefix}.{key}" if prefix else str(key)
            if key not in left or key not in right:
                out.append(name)
            else:
                out.extend(_diff_paths(left[key], right[key], name))
        return out
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [f"{prefix}[len]"]
        return [path for index, (a, b) in enumerate(zip(left, right, strict=True)) for path in _diff_paths(a, b, f"{prefix}[{index}]")]
    if isinstance(left, float) and isinstance(right, float) and left != left and right != right:
        return []
    return [] if (left is None and right is None) or left == right else [prefix]


def _same(left: Any, right: Any) -> bool:
    return T10.json_digest(_strip(left)) == T10.json_digest(_strip(right))


def _serial_view(summary: dict[str, Any]) -> dict[str, Any]:
    """去掉只有多进程运行才登记的 ``workers`` 键（单进程汇总没有它，旧汇总逐字节不变），其余逐键比较。"""
    return {key: value for key, value in summary.items() if key != "workers"}


def _flatten_keys(value: Any, out: set[str] | None = None) -> set[str]:
    out = set() if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            out.add(str(key))
            _flatten_keys(item, out)
    return out


def _cfg(root: Path, **model_params: Any) -> dict[str, Any]:
    """``p21_g05_f03`` 的冒烟版：1 个集成组 × 2 个种子，输出指到临时目录，可覆盖模型参数（设备）。"""
    cfg = T10.redirected(AI_DIR / "p21_g05_f03.yaml", root, run={"seeds": [42, 1042], "ensemble_groups": [[42, 1042]]})
    cfg["model"]["params"].update(model_params)
    return cfg


def _cuda() -> bool:
    return torch is not None and torch.cuda.is_available()


# ======================================================================================
# 一、--workers：切片、命令行开关、逐位一致
# ======================================================================================
def test_seed_slices_are_contiguous_balanced_and_capped_by_the_number_of_seeds() -> None:
    seeds = (42, 1042, 2042, 1024, 2024, 3024, 2026, 3026, 4026)
    assert ai.seed_slices(seeds, 3) == ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))  # 3 段恰好是三个集成组
    assert ai.seed_slices(seeds, 1) == (seeds,) and ai.seed_slices(seeds, 2) == (seeds[:5], seeds[5:])
    singles = tuple((seed,) for seed in seeds)
    assert ai.seed_slices(seeds, 9) == singles and ai.seed_slices(seeds, 12) == singles  # 至多种子数
    assert ai.seed_slices((42, 1042), 4) == ((42,), (1042,)) and ai.seed_slices((42,), 3) == ((42,),)


def test_workers_is_a_command_line_switch_not_a_config_key(tmp_path: Path) -> None:
    assert "workers" not in ai.RUN_KEYS  # 不新增 YAML 字段
    cfg = _cfg(tmp_path)
    cfg["run"]["workers"] = 2
    with pytest.raises(ValueError, match="run"):
        ai.load_params(cfg)
    clean = _cfg(tmp_path)
    snap = yaml.safe_load(ai.snapshot(clean, ai.load_params(clean)))  # 配置快照的键集不变：config 与 resolved 两段都没有 workers
    assert "workers" not in _flatten_keys(snap) and snap["config"]["run"]["name"] == "p21_g05_f03"
    with pytest.raises(ValueError, match="workers"):
        ai.run_indep_ai(clean, smoke=True, save=False, console=T10.quiet(), workers=0)
    with pytest.raises(ValueError, match="kind"):
        ai.parallel_seeds(clean, ai.load_params(clean), smoke=True, workers=2, kind="members", save=False)


@pytest.mark.slow
def test_workers_two_reproduces_the_single_process_loop_bit_for_bit(tmp_path: Path) -> None:
    one = ai.run_indep_ai(_cfg(tmp_path / "one"), smoke=True, save=True, console=T10.quiet(), workers=1)
    two = ai.run_indep_ai(_cfg(tmp_path / "two"), smoke=True, save=True, console=T10.quiet(), workers=2)
    assert one["stage"] == ai.STAGE_P21 and two["stage"] == ai.STAGE_P21 and one["seeds"] == ["g1"]
    noisy = _diff_paths(one, two)
    assert noisy and all(path.rsplit(".", 1)[-1] in {*TIMING, "workers"} for path in noisy), noisy  # 未去掉的字段里只有计时 / 峰值与子进程数在变
    assert "workers" not in one and two["workers"] == 2  # 只有多进程运行登记实际子进程数
    assert _diff_paths(_strip(one), _strip(_serial_view(two))) == [] and _same(one, _serial_view(two))
    base = one["cost"]["base_tag"]
    for run in (one["runs"]["g1"], two["runs"]["g1"]):  # 基准档账本：逐组净夏普、期末权益、日收益序列
        assert run["levels"][base]["metrics"]["sharpe"] is not None and run["levels"][base]["daily_returns"]
    assert one["runs"]["g1"]["levels"][base]["metrics"] == two["runs"]["g1"]["levels"][base]["metrics"]
    assert one["runs"]["g1"]["levels"][base]["daily_returns"] == two["runs"]["g1"]["levels"][base]["daily_returns"]
    for name in ("predictions_g1.parquet", "ledger_base_g1.csv", "fills_base_g1.csv"):  # 落盘产物逐字节相同
        left = (tmp_path / "one" / "outputs" / "smoke_mlp_multitask" / name).read_bytes()
        right = (tmp_path / "two" / "outputs" / "smoke_mlp_multitask" / name).read_bytes()
        assert left == right, name


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _cuda(), reason="本机没有 CUDA"))])
def test_a_worker_process_matches_the_main_process_fold_for_fold(device: str, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, device=device)
    params = dataclasses.replace(ai.smoke_params(ai.load_params(cfg)), run_id="unit_workers")  # 不以 smoke_ 开头：按折完成标记才启用
    world = ai.with_label_horizon(ai.build_world(params, smoke=True), params)
    serial_dir, worker_dir = tmp_path / "serial", tmp_path / "outputs" / "unit_workers"
    seeds = (42, 1042)
    serial = {seed: ai.seed_predictions(world, params, seed, con=T10.quiet(), out_dir=serial_dir) for seed in seeds}
    parallel = ai.parallel_seeds(cfg, params, smoke=True, workers=2, kind="ensemble", save=True)
    assert sorted(parallel) == list(seeds)
    worst = 0.0
    for seed in seeds:
        left, right = serial[seed], parallel[seed]
        assert np.array_equal(left["rows"], right["rows"]) and np.array_equal(left["fold_ids"], right["fold_ids"])
        assert left["pred"].dtype == right["pred"].dtype == np.float64 and left["pred"].shape == right["pred"].shape
        worst = max(worst, float(np.max(np.abs(left["pred"] - right["pred"])))) if left["pred"].size else worst
        assert _strip(left["training"]) == _strip(right["training"])  # 逐折训练登记：除计时 / 峰值外全部键相同
        for fold in range(len(world.folds)):
            with (
                np.load(serial_dir / ai.FOLD_CACHE_DIR / f"seed{seed}_fold{fold:02d}.npz") as mine,
                np.load(worker_dir / ai.FOLD_CACHE_DIR / f"seed{seed}_fold{fold:02d}.npz") as theirs,
            ):
                assert str(mine["fingerprint"]) == str(theirs["fingerprint"])  # 两个独立进程算出的输入指纹逐位相同
                assert np.array_equal(mine["rows"], theirs["rows"]) and np.array_equal(mine["pred"], theirs["pred"])
                assert _strip(json.loads(str(mine["row"]))) == _strip(json.loads(str(theirs["row"])))
                worst = max(worst, float(np.max(np.abs(mine["pred"] - theirs["pred"])))) if mine["pred"].size else worst
    assert _device_of(parallel) == device
    if device == "cpu":
        assert worst == 0.0  # CPU 路径逐位一致
    else:
        assert worst <= 1e-6, worst  # CUDA 路径：如实记录（任务书第 3.1 节的容差）
        print(f"\n[cuda] workers=2 对 workers=1 的最大绝对差：{worst:.3e}")


def _device_of(members: dict[int, dict[str, Any]]) -> str:
    return str(members[42]["training"][0]["device"])


@pytest.mark.slow
@pytest.mark.parametrize("config", ["p9_ai_b1_ridge.yaml", "p13a_f3_rank_blend.yaml"])
def test_workers_two_on_the_single_model_and_blend_paths(config: str, tmp_path: Path) -> None:
    one = ai.run_indep_ai(T10.redirected(AI_DIR / config, tmp_path / "one"), smoke=True, save=False, console=T10.quiet(), workers=1)
    two = ai.run_indep_ai(T10.redirected(AI_DIR / config, tmp_path / "two"), smoke=True, save=False, console=T10.quiet(), workers=2)
    assert _diff_paths(_strip(one), _strip(_serial_view(two))) == [] and _same(one, _serial_view(two)) and two["workers"] == 2
    assert one["seeds"] == two["seeds"] and list(one["runs"]) == list(two["runs"])


@pytest.mark.slow
def test_workers_is_ignored_when_predictions_are_reused(tmp_path: Path) -> None:
    cfg = T10.redirected(AI_DIR / "p9_ai_b1_ridge.yaml", tmp_path)
    trained = ai.run_indep_ai(cfg, smoke=True, console=T10.quiet())
    source = tmp_path / "outputs" / "smoke_ridge"
    console = T10.Recorder()
    reused = ai.run_indep_ai(cfg, smoke=True, console=console, reuse_preds=source, workers=3)
    assert any("--workers 3 不生效" in line for line in console.lines) and not any("拟合" in line for line in console.lines)
    assert "workers" not in reused  # 没有并行训练就不登记子进程数
    assert _same({key: value for key, value in reused.items() if key != "reused_predictions_from"}, trained)


def test_a_failing_worker_reraises_in_the_main_process(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg["data"]["panel_dir"] = str(tmp_path / "missing_panel")  # 只有子进程会去读面板
    params = ai.load_params(cfg, run_id="unit_fail")
    with pytest.raises(Exception, match="missing_panel") as failed:  # noqa: B017 - 异常类型取决于面板读取器，这里只要求它在主进程重新抛出
        ai.parallel_seeds(cfg, params, smoke=False, workers=2, kind="ensemble", save=False)
    assert not isinstance(failed.value, AssertionError)
    assert not (tmp_path / "outputs" / "unit_fail" / ai.FOLD_CACHE_DIR).exists() or not any(
        (tmp_path / "outputs" / "unit_fail" / ai.FOLD_CACHE_DIR).iterdir()
    )


# ======================================================================================
# 二、配置登记：模块常数 = docs/phase21_matrix.yaml；8 份配置 = 模板 + 登记的差异键
# ======================================================================================
def _flat(document: dict, prefix: str = "") -> dict:
    out: dict = {}
    for key, value in document.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.update(_flat(value, name) if isinstance(value, dict) else {name: value})
    return out


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_module_registers_the_matrix_the_contrasts_and_the_gates_verbatim() -> None:
    matrix = _yaml(DOC_DIR / "phase21_matrix.yaml")
    train = {item["code"]: item for item in matrix["stage1_train"]}
    replay = {item["code"]: item for item in matrix["stage2_db06_replay"]}
    assert cp.RUNS == {**{code: item["run_id"] for code, item in train.items()}, **{code: item["run_id"] for code, item in replay.items()}}
    assert cp.STAGE1 == tuple(train) and cp.STAGE2 == tuple(replay) and cp.CANDIDATES == (*train, *replay)
    for code, item in {**train, **replay}.items():  # Stage 2 的两个 λ 在矩阵里随复用来源（Stage 1 的条目）
        source = {entry["run_id"]: entry for entry in train.values()}[item["reuse_preds"].split("/")[-1]] if "reuse_preds" in item else item
        assert cp.MATRIX[code] == (source["lambda_gross"], source["lambda_fee"], item["entry_thresh"], item["exit_thresh"], item["rebalance_deadband"],
                                  item.get("reuse_preds", "").split("/")[-1] or None)
        assert "reuse_preds" not in item or item["reuse_preds"] == f"{cp.c9.DETAILS_DIR}/{cp.MATRIX[code][5]}"  # 矩阵里的复用来源带 outputs/ 前缀
    assert cp.CROSS == {code: code.removesuffix("-db06") for code in replay}
    assert all(cp.RUNS[cp.CROSS[code]] == replay[code]["reuse_preds"].split("/")[-1] for code in cp.STAGE2)  # 复用来源就是对应的 Stage 1 run_id
    code_of = {run_id: code for code, run_id in {**cp.RUNS, **cp.ANCHORS, **cp.REF_RUNS}.items()}
    pairs = [(code_of[left], code_of[right]) for left, right in matrix["paired_bootstrap"]["contrasts"]]
    assert len(pairs) == 16 and list(cp.CONTRAST_PAIRS.values()) == pairs
    assert cp.CONTRASTS == {name: {left: 1.0, right: -1.0} for name, (left, right) in cp.CONTRAST_PAIRS.items()}
    assert [name for group in cp.CONTRAST_GROUPS.values() for name in group] == list(cp.CONTRASTS)
    boot = matrix["paired_bootstrap"]
    assert cp.BOOT == {"block_days": boot["block_days"], "n_boot": boot["n_resamples"], "seed": boot["seed"], "confidence": boot["ci_level"]}
    gates = matrix["gates"]["g2_core"]
    assert cp.ec.G2_PROMOTION == {"sharpe_gain": gates["sharpe_gain_min"], "recent_sharpe": gates["recent_10fold_sharpe_min"], "turnover_max": gates["turnover_one_way_init_eq_max"],
                                  "abs_corr": gates["corr_abs_t3_asvol_max"], "luna_loss_cut": 0.4}
    assert gates["seed_spread_strictly_lt_ref"] is True and gates["gate1_required"] is True and cp.TURNOVER_CAP == 90.0
    gate7 = matrix["gates"]["diagnostic_gate_7_dsr"]
    assert cp.DSR_PASS == gate7["dsr_neff_median_min"] == 0.95 and gate7["report_dsr_nraw"] and gate7["report_all_groups_pass_count"]
    assert matrix["anchors"]["registered_ref"] == cp.REGISTERED_RUN and matrix["anchors"]["p0_baseline_ref"] == cp.REF_RUNS["G2-0-new"]
    assert {item["code"]: item["run_id"] for item in matrix["anchors"]["phase20_refs"]} == cp.ANCHORS
    for code, run_id in cp.ANCHORS.items():  # 锚点的执行档取 Phase 20 入库快照：T2-db06 的 exit 是 0.0004，与本阶段 Stage 2 的 0.0006 不同
        landed = cp._snapshot_flat(REPO_ROOT, run_id)
        assert cp.ANCHOR_TIERS[code] == tuple(landed[f"trading.{key}"] for key in ("entry_thresh", "exit_thresh", "rebalance_deadband")), code
    assert cp.ANCHOR_TIERS["T2-db06"][1] != matrix["stage2_db06_replay"][0]["exit_thresh"] == cp.MATRIX["G5F3-db06"][3]
    assert matrix["base_template"] == f"configs/indep_ai/{cp.TEMPLATE}.yaml" and matrix["register_doc"] == "docs/PHASE21_REGISTER.md"
    window = matrix["window"]
    assert (cp.c9.P13_N_FOLDS, cp.c9.P13_DEV_START, cp.c9.P13_DEV_END) == (window["n_folds"], window["oos_start"], window["oos_end"][:10])
    template = _flat(_yaml(AI_DIR / f"{cp.TEMPLATE}.yaml"))
    assert cp.SKELETON == {key: template[f"trading.{key}"] for key in ("entry_thresh", "exit_thresh", "rebalance_deadband")} | {
        "lambda_fee": template["model.params.cost_aware.lambda_fee"], "lambda_gross": template["model.params.cost_aware.lambda_gross"]}
    for path, expected in matrix["unified_p0_switches"].items():
        assert template[path] == expected, path
    assert (cp.GRAD_BAND, cp.SEED_RANGE_IDEAL, cp.PHASE_FLOOR_TARGET) == ((1.3, 2.2), 0.18, 0.90) and cp.GRADIENT_CODES == ("C2-fix", "T1", "T2", "T3", *cp.STAGE1)
    assert cp.TRAINING_RUNS == {"C2-fix": "p19_a3_c2_fix", "T1": "p20_t1_c2_f03", "T2": "p20_t2_c2_f06", "T3": "p20_t3_c2_f10"}


def test_the_eight_configs_match_the_register_and_reuse_only_their_own_stage1_predictions() -> None:
    template = _flat(_yaml(AI_DIR / f"{cp.TEMPLATE}.yaml"))
    seeds = (42, 1042, 2042, 1024, 2024, 3024, 2026, 3026, 4026)
    groups = ((42, 1042, 2042), (1024, 2024, 3024), (2026, 3026, 4026))
    assert not [path.name for path in AI_DIR.glob("p21_*.yaml") if path.stem not in cp.RUNS.values()]  # 没有登记之外的 p21 配置
    for code, run_id in cp.RUNS.items():
        cfg = _yaml(AI_DIR / f"{run_id}.yaml")
        flat = _flat(cfg)
        diff = {key for key in set(flat) | set(template) if flat.get(key) != template.get(key)}
        assert diff == cp.expected_diff(code), code
        params = ai.load_params(cfg)
        rules, cost_aware = params.rules, params.cost_aware
        assert params.run_id == run_id and params.run_name == run_id and params.seeds == seeds and params.ensemble_groups == groups
        assert params.fold_cache is True and params.short_slope_fixed is True and params.model_kind == "mlp_multitask" and params.cost_aware is not None
        assert (rules.deadband_post_scale, rules.order_risk_review, rules.order_review_conservative) == (True, True, True)
        assert (rules.weak_entry_filter_quantile, rules.weak_entry_filter_lookback_days, rules.phase20) == (0.0, 60, False)
        assert (cost_aware.lambda_gross, cost_aware.lambda_fee) == cp.MATRIX[code][:2]
        assert (rules.entry_thresh, rules.exit_thresh, rules.rebalance_deadband) == cp.MATRIX[code][2:5]
        assert (params.folds.n_folds, params.folds.oos_start.date().isoformat(), params.folds.oos_end.date().isoformat()) == (21, "2021-03-01", "2026-05-31")
        assert params.data_end == params.folds.oos_end and params.sealed_from == ai.DEV_SEALED_FROM
        snap = yaml.safe_load(ai.snapshot(cfg, params))
        assert "workers" not in _flatten_keys(snap) and snap["config"] == cfg and snap["resolved"]["run"]["fold_cache"] is True
        if cp.MATRIX[code][5] is not None:  # Stage 2：复用校验的六段与 Stage 1 源逐键一致
            source = _yaml(AI_DIR / f"{cp.MATRIX[code][5]}.yaml")
            reused = [cfg[section] for section in ai.REUSE_SECTIONS if section != "seeds"] + [cfg["run"]["seeds"]]  # seeds 段在 run 里
            assert reused == [source[section] for section in ai.REUSE_SECTIONS if section != "seeds"] + [source["run"]["seeds"]]
        else:
            assert cfg["run"]["fold_cache"] is True and "db06" not in run_id


def test_compare_p21_is_registered_and_stays_inside_the_ai_line() -> None:
    module = REPO_ROOT / "src" / "indep_ai" / "compare_p21.py"
    script = REPO_ROOT / "scripts" / "compare_phase21.py"
    assert module.exists() and script.exists() and "compare_p21" in src_indep_ai.__all__ and "compare_p21" in src_indep_ai.__dict__
    assert src_roots(imported_modules(module)) <= T20C.SHARED | {"src.indep_ai"}
    hits = sorted({token for token in T9.OTHER_BRANCH_TOKENS + T9.PORTFOLIO_TOKENS for text in T9.string_constants(module) if token in text})
    assert not hits, f"compare_p21.py 的字符串常量里出现了其他分支 / outputs 的路径：{hits}"
    assert src_roots(imported_modules(script)) <= T20C.SHARED | {"src.indep_ai"}
    assert cp.OUT_DIR == "reports/indep_ai/phase21_grad_balance" and cp.REPORT == "comparison" and cp.STAGE.startswith("阶段二十一")
    assert len(QUESTIONS) == len(LABELS) == 4 and tuple(cp.p21_answers.__code__.co_varnames[:1]) == ("data",)
    assert dsr.PHASES.index(("p21_", "阶段二十一")) == dsr.PHASES.index(("p22_", "阶段二十二")) - 1 and dsr.phase_of("p21_g05_f03") == "阶段二十一" and dsr.phase_of("p20_t2_c2_f06") == "阶段二十"


# ======================================================================================
# 三、合成入库树：整份报告、拒绝路径、入口与落盘复现
# ======================================================================================
GROUPS, TAG, FACTORS = T20C.GROUPS, T20C.TAG, T20C.FACTORS
N_DAYS, DATES, RECENT_DAYS = T20C.N_DAYS, T20C.DATES, T20C.RECENT_DAYS
FOLDS = {"n_folds": 21, "oos_start": "2021-03-01", "oos_end": "2026-05-31 23:00:00"}
# 代码 → (全期净夏普, 每组递增 = 极差的一半, 年化单边换手, 近 10 折净夏普)
SPEC21: dict[str, tuple[float, float, float, float]] = {
    "G5F3": (1.45, 0.05, 95.0, 1.50), "G5F5": (1.40, 0.04, 85.0, 1.40), "G3F2": (1.20, 0.08, 100.0, 0.70), "G3F3": (1.10, 0.20, 80.0, 1.30),
    "G5F3-db06": (1.30, 0.03, 70.0, 1.50), "G5F5-db06": (1.25, 0.06, 60.0, 1.45), "G3F2-db06": (1.15, 0.10, 65.0, 0.90), "G3F3-db06": (1.05, 0.25, 45.0, 1.60),
}
NORM_GROSS: dict[str, float] = {"G5F3": 0.18, "G5F5": 0.20, "G3F2": 0.15, "G3F3": 0.16}  # ‖∇pred‖ = 0.10：比值 1.8 / 2.0 / 1.5 / 1.6 都在平衡区
LOW_PHASE: dict[str, float] = {"G3F3": 0.85}  # 这些场次的 16 相位压到 0.85：6 相位下限 < 0.90
REVIEW_REGISTERED_21 = ["G5F5", "G5F3-db06", "G5F5-db06", "G3F2-db06"]  # 对正式参照（0.963 / 极差 0.274）六项全过
REVIEW_NEW_BASELINE_21 = ["G5F5"]  # 对新基线（1.162 / 极差 0.124）六项全过


def _made21(code: str) -> dict[str, Any]:
    """按 ``SPEC21`` 合成的一场（与阶段二十的合成树同一套算法）：近 10 折与全期净夏普都精确调到目标，逐组递增 ``step``。"""
    target, step, turnover, recent = SPEC21[code]
    n_recent = RECENT_DAYS
    rng = np.random.default_rng(2100 + int(target * 1000) + int(step * 10000) + int(turnover) + int(recent * 100))
    series: dict[str, list[float]] = {}
    for i, group in enumerate(GROUPS):
        past, rec = rng.normal(0.0, 0.01, N_DAYS - n_recent), rng.normal(0.0, 0.01, n_recent)
        rec = T20C._tuned(rec, recent + step * (i - 1))
        low, high = -0.02, 0.02
        for _ in range(100):
            mid = 0.5 * (low + high)
            if bt.sharpe_of(np.concatenate([past + mid, rec])) < target + step * (i - 1):
                low = mid
            else:
                high = mid
        series[group] = np.concatenate([past + 0.5 * (low + high), rec]).tolist()
    levels = {
        group: {tag: T20C._level(float(bt.sharpe_of(np.asarray(values))) * factor, turnover / 12.0, 0.8 * factor, 0.4 * factor, 0.8 * factor) for tag, factor in FACTORS.items()}
        for group, values in series.items()
    }
    for group, values in series.items():
        levels[group][TAG].update(daily_dates=DATES, daily_returns=values)
    phases = {group: {str(hour): {"metrics": {"sharpe": float(bt.sharpe_of(np.asarray(values))) + 0.05 * k}} for k, hour in enumerate(bt.PHASE_HOURS)}
              for group, values in series.items()}
    for group in GROUPS:
        phases[group]["16"]["metrics"]["sharpe"] = LOW_PHASE.get(code, phases[group]["16"]["metrics"]["sharpe"])
    return {"series": series, "levels": levels, "phases": phases, "turnover": turnover, "net": 0.8}


def _snapshot21(code: str) -> dict[str, Any]:
    """模板快照 + 登记的差异键（运行名、两个 λ；交叉重放另加执行档三项）+ 折日历。"""
    gross, fee, entry, exit_, deadband, _ = cp.MATRIX[code]
    template_code = next(key for key, run_id in cp.ANCHORS.items() if run_id == cp.TEMPLATE)  # 阶段二十合成树里的代号（T2）
    document = T20C._snapshot(template_code)
    config = document["config"]
    config["run"].update(name=cp.RUNS[code], fold_cache=True)
    config["folds"] = dict(FOLDS)
    config["model"]["params"]["cost_aware"].update(lambda_fee=fee, lambda_gross=gross)
    config["trading"].update(entry_thresh=entry, exit_thresh=exit_, rebalance_deadband=deadband)
    return document


def _write_run21(root: Path, code: str) -> None:
    made = _made21(code)
    run_id = cp.RUNS[code]
    gross, fee, source = cp.MATRIX[code][0], cp.MATRIX[code][1], cp.MATRIX[code][5]
    summary = T20C._summary(run_id, made, code=code, stage=ai.STAGE_P21, trained=source is None, execution=True)
    summary["model"]["cost_aware"] = {"lambda_fee": fee, "lambda_gross": gross, "chunk_days": 20}
    if source is None:  # 本场训练：--workers 3 的来源登记；逐折登记块带登记的 λ 与压低后的 ‖∇gross‖
        summary["workers"] = 3
        for group in summary["runs"].values():
            for folds in group["training"]["members"].values():
                for fold in folds:
                    fold["cost_aware"].update(lambda_fee=fee, lambda_gross=gross)
                    fold["cost_aware"]["grad_terms"]["median"]["norm_gross"] = NORM_GROSS[code]
    else:
        summary["reused_predictions_from"] = {"dir": f"{cp.c9.DETAILS_DIR}/{source}", "run_id": source, "granularity": "ensemble_group"}
    folder = root / cp.c9.AI_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "config_snapshot.yaml").write_text(yaml.safe_dump(_snapshot21(code), sort_keys=False), encoding="utf-8")
    T20C._write_details(root, run_id, summary)


def _fixture_tree(root: Path) -> None:
    T20C._fixture_tree(root)  # Phase 20 的 11 场、两条参照、Phase 19 的 P0 重放与 T3_ASVOL 的本地逐日净值
    for run_id in {cp.TEMPLATE, *cp.ANCHORS.values()}:  # 模板与锚点的快照补上折日历（DSR 试验池先读快照认定 21 折开发窗）与按折完成标记
        path = root / cp.c9.AI_DIR / run_id / "config_snapshot.yaml"
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        document["config"]["folds"] = dict(FOLDS)
        document["config"]["run"]["fold_cache"] = True
        path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    for code in cp.RUNS:
        _write_run21(root, code)


FIXED, SMALL_BOOT = T20C.FIXED, dict(T20C.SMALL_BOOT)


@pytest.fixture(scope="module")
def landed_p21(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    root = tmp_path_factory.mktemp("p21_tree")
    _fixture_tree(root)
    return root, cp.build_p21_report(root, created_at=FIXED, gate_1="passed", gate_1_note="fixture 通过", boot=SMALL_BOOT)


def _rebuild(root: Path, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("created_at", FIXED)
    kwargs.setdefault("boot", SMALL_BOOT)
    return cp.build_p21_report(root, **kwargs)


def _copy_tree(root: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(root, tmp_path / f"broken{len(list(tmp_path.iterdir()))}"))


def _edit(path: Path, change: Any) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.slow
def test_report_on_the_fabricated_tree_answers_the_four_questions(landed_p21: tuple[Path, dict[str, Any]]) -> None:
    _, built = landed_p21
    data, markdown = built["data"], built["markdown"]
    kpi, boot, promo, gate7 = data["kpi"], data["bootstrap"], data["promotion"], data["gate7"]
    assert data["gate_1"] == "passed" and data["gate_1_note"] == "fixture 通过" and data["sealed"] is True and data["stage"] == cp.STAGE
    assert data["window"]["n_folds"] == 21 and data["recent"] == cp.RECENT and (data["runs"], data["anchors"]) == (cp.RUNS, cp.ANCHORS)
    assert data["candidates"] == list(cp.CANDIDATES) and list(data["bootstrap"]) == list(cp.CONTRASTS) and len(data["bootstrap"]) == 16
    for code, (target, step, turnover, recent) in SPEC21.items():  # 每一场的总览数都回到 SPEC21
        view = kpi[code]
        assert view["sharpe"] == pytest.approx(target, abs=1e-6) and view["spread"] == pytest.approx(2 * step, abs=1e-6)
        assert view["turnover"] == pytest.approx(turnover, rel=1e-12) and view["recent_sharpe"] == pytest.approx(recent, abs=1e-6)
        assert view["group_sharpes"] == {group: pytest.approx(target + step * (i - 1), abs=1e-6) for i, group in enumerate(GROUPS)}
    assert data["table_codes"] == [*cp.CANDIDATES, *cp.ANCHORS, "G2-0-new", cp.REGISTERED] and data["registered_kpi"]["spread"] == pytest.approx(0.274, abs=1e-6)
    # 点估计 = 两场跨组中位数之差
    assert boot["G5F3−T2"]["full"]["sharpe"]["point"] == pytest.approx(kpi["G5F3"]["sharpe"] - kpi["T2"]["sharpe"], abs=1e-12)
    assert boot["G5F3-db06−G5F3"]["full"]["sharpe"]["point"] == pytest.approx(kpi["G5F3-db06"]["sharpe"] - kpi["G5F3"]["sharpe"], abs=1e-12)
    assert boot["G5F3-db06−G2-0-new"]["recent"]["sharpe"]["point"] == pytest.approx(kpi["G5F3-db06"]["recent_sharpe"] - kpi["G2-0-new"]["recent_sharpe"], abs=1e-12)
    assert all(item["full"]["sharpe"]["n_boot"] == 200 and item["full"]["sharpe"]["n_days"] == N_DAYS and item["recent"]["sharpe"]["n_days"] == RECENT_DAYS for item in boot.values())
    assert all(set(item["stable"]) == {"label", "code", "stable", "regression"} for item in boot.values())
    # G2 六项：两套参照分别给出复核名单，分歧逐项列出
    assert promo["review_list"] == {"vs_registered": REVIEW_REGISTERED_21, "vs_new_baseline": REVIEW_NEW_BASELINE_21}
    assert promo["vs_registered"]["sharpe"] == pytest.approx(0.963, abs=1e-6) and promo["vs_new_baseline"]["spread"] == pytest.approx(0.124, abs=1e-6)
    assert sorted(promo["divergence"]) == ["G3F2-db06", "G5F3-db06", "G5F5-db06"] and sorted(promo["item_divergence"]) == ["G3F2"]
    assert promo["candidates"]["G5F3"]["vs_registered"]["failed"] == ["turnover"] and promo["candidates"]["G5F3"]["vs_new_baseline"]["failed"] == ["turnover"]
    assert promo["candidates"]["G3F2"]["vs_registered"]["failed"] == ["recent_sharpe", "turnover"]
    assert promo["candidates"]["G3F3"]["vs_registered"]["failed"] == ["sharpe_gain", "seed_range"]
    assert promo["candidates"]["G5F3-db06"]["vs_new_baseline"]["failed"] == ["sharpe_gain"]
    assert data["correlation"]["complete"] and all(data["correlation"]["by_code"][cand]["n_days"] == len(data["correlation"]["rule"]["dates"]) for cand in cp.CANDIDATES)
    # 梯度诊断对比表、6 相位下限、第七项观察门槛
    table = {row["code"]: row for row in data["gradient_table"]}
    assert list(table) == list(cp.GRADIENT_CODES)
    assert [table[code]["in_band"] for code in cp.STAGE1] == [True] * 4 and [table[code]["in_band"] for code in ("C2-fix", "T1", "T2", "T3")] == [False] * 4
    assert [table[code]["gross_over_pred"] for code in cp.STAGE1] == pytest.approx([1.8, 2.0, 1.5, 1.6]) and table["T2"]["gross_over_pred"] == pytest.approx(4.8)
    assert [table[code]["fee_over_pred"] for code in ("C2-fix", "T1", "T2", "T3")] == pytest.approx([0.12, 0.36, 0.72, 1.2])
    assert [table[code]["lambda_gross"] for code in cp.STAGE1] == [cp.MATRIX[code][0] for code in cp.STAGE1] and table["T2"]["execution"] == cp.EXECUTION
    assert table["C2-fix"]["execution"] is None and table["G5F3"]["sharpe"] == pytest.approx(SPEC21["G5F3"][0], abs=1e-6)
    assert data["phase_floor"]["G3F3"] == pytest.approx(0.85) and data["phase_floor"]["G5F3"] == pytest.approx(SPEC21["G5F3"][0], abs=1e-6)
    assert data["workers"] == {code: 3 for code in cp.STAGE1} and data["training_rows"] == {code: 189 for code in cp.STAGE1}
    assert data["execution_tiers"] == {"db03": (0.0020, 0.0004, 0.03), "db06": (0.0030, 0.0006, 0.06)}
    assert data["anchor_tiers"] == {"T2": [0.002, 0.0004, 0.03], "T2-db06": [0.003, 0.0004, 0.06], "T3": [0.002, 0.0004, 0.03]}  # 锚点的 db06 档 exit 是 0.0004
    pool = gate7["pool"]
    assert (pool["n_runs"], pool["n_raw"], pool["n_days"]) == (11, 33, N_DAYS) and set(gate7["by_code"]) == {*cp.RUNS, *cp.ANCHORS}
    assert all(fact["passed"] == (fact["dsr_neff"] >= 0.95) and fact["n_units"] == 3 and fact["unit"] == "g2" for fact in gate7["by_code"].values())
    assert gate7["n_passed"] == sum(gate7["by_code"][code]["passed"] for code in cp.CANDIDATES)
    assert gate7["n_all_groups_passed"] == sum(gate7["by_code"][code]["all_groups_passed"] for code in cp.CANDIDATES)
    assert gate7["n_passed_nraw"] == sum(gate7["by_code"][code]["passed_nraw"] for code in cp.CANDIDATES)
    assert all(fact["dsr_neff_min"] <= fact["dsr_neff"] <= fact["dsr_neff_max"] for fact in gate7["by_code"].values())
    assert all(data["local_facts_complete"].values()) and data["anti_flat"]["G5F3"]["holding_share"] == pytest.approx(0.8) and data["anti_flat"]["G5F3"]["n_fills"] == 10
    assert data["counts"]["G5F3-db06"]["median"]["n_review_compressed"] == 300.0
    assert data["robustness"]["G5F3"]["cost"]["maker"]["sharpe"] == pytest.approx(SPEC21["G5F3"][0] * 1.1, abs=1e-6)
    assert data["robustness"]["G5F3"]["eras"][cp.RECENT]["n_days"]["median"] == RECENT_DAYS
    assert data["matrix"]["G3F3-db06"] == {"lambda_gross": 0.03, "lambda_fee": 0.3, "entry_thresh": 0.003, "exit_thresh": 0.0006, "rebalance_deadband": 0.06, "reuse": "p21_g03_f03"}
    assert data["config_diffs"]["G5F3"] == sorted(["run.name", "model.params.cost_aware.lambda_fee", "model.params.cost_aware.lambda_gross"])
    answers = data["answers"]
    assert list(answers) == list(QUESTIONS) and all(text and "**" not in text and "|" not in text for text in answers.values())
    # ① 梯度平衡的诊断与种子组极差（手算：‖∇pred‖ = 0.10，四场的 ‖∇gross‖ 0.18 / 0.20 / 0.15 / 0.16）
    assert ("是 4.800 / 4.800 / 4.800，在本阶段四场里是 G5F3（λ_g 0.05、λ_f 0.3）1.800 → G5F5（λ_g 0.05、λ_f 0.5）2.000 → "
            "G3F2（λ_g 0.03、λ_f 0.2）1.500 → G3F3（λ_g 0.03、λ_f 0.3）1.600；登记的平衡区 1.3× ~ 2.2× 内的：有 G5F3、G5F5、G3F2、G3F3。") in answers["gradient"]
    assert "目标 < 正式参照 G2-0 的 0.274，理想 < 0.18）：达到目标的：有 G5F3、G5F5、G3F2，达到理想的：有 G5F3、G5F5、G3F2。" in answers["gradient"]
    assert "种子组极差依次 0.100 / 0.080 / 0.160 / 0.400（Phase 20 的 T2 0.280、T3 0.240；" in answers["gradient"]
    # ② 16 组对照与换手 / 极差名单
    assert "8 个候选里换手 ≤ 90× 的：有 G5F5、G3F3、G5F3-db06、G5F5-db06、G3F2-db06、G3F3-db06；其中种子组极差低于正式参照 G2-0 的：有 G5F5、G5F3-db06、G5F5-db06、G3F2-db06；" in answers["results"]
    assert "Stage 1 对 Phase 20：G5F3−T2 " in answers["results"] and "；对新基线 G2-0（P0 重放）：G5F3-db06−G2-0-new " in answers["results"]
    # 锚点 T2-db06 的执行档 exit 0.0004 ≠ 本阶段 Stage 2 的 0.0006：首页必须如实写出这四组对照同时含执行档差异
    assert ("；Stage 2 对 T2-db06（锚点 T2-db06 的执行档是 entry 0.0030 / exit 0.0004 / 死区 0.06，与本阶段 Stage 2 的 entry 0.0030 / exit 0.0006 / 死区 0.06 不同"
            "——exit 0.0004 对 0.0006，登记第 5 节；这四组对照同时含执行档的差异）：G5F3-db06−T2-db06 ") in answers["results"]
    for name in cp.CONTRASTS:  # 每个对照的区间与判定都出现在首页
        assert f"{name} {cp.c19._ci(boot[name]['full']['sharpe'])}（{boot[name]['stable']['label']}）" in answers["results"], name
    # ③ G2 六项 + 第七项观察门槛 + 6 相位下限
    assert "六项全过、进入复核名单的候选 G5F5、G5F3-db06、G5F5-db06、G3F2-db06；对正式参照 p13a_base 通过 4 个，对新基线 p18_or_g2_0 通过 1 个。" in answers["gates"]
    assert "两套参照下整体判定不同的候选：G5F3-db06、G5F5-db06、G3F2-db06。" in answers["gates"] and "逐项通过项不同的候选：G3F2（见第 5 节）。" in answers["gates"]
    assert "G5F3 对正式参照 5/6（未过：换手）、对新基线 5/6（未过：换手）" in answers["gates"]
    assert "G3F3 对正式参照 4/6（未过：净夏普提升、种子组极差）、对新基线 4/6（未过：净夏普提升、种子组极差）" in answers["gates"]
    assert (f"第七项观察门槛 DSR(N_eff) ≥ 0.95（只观察、不作一票否决；试验池 11 场、n_raw 33、n_eff {pool['n_eff']:.4f}；取中位集成组）："
            f"8 个候选里通过 {gate7['n_passed']} 个，三个集成组全过的：" + ("有 " + "、".join(c for c in cp.CANDIDATES if gate7["by_code"][c]["all_groups_passed"]))) in answers["gates"]
    assert "6 相位下限 ≥ 0.90 的候选：有 G5F3、G5F5、G3F2、G5F3-db06、G5F5-db06、G3F2-db06、G3F3-db06；" in answers["gates"]
    # ④ 工程复核与下一轮建议（只差一项的候选及其差距逐项对得上 G2 六项的数值）
    review = answers["review"]
    assert "进入复核名单的候选（G5F5、G5F3-db06、G5F5-db06、G3F2-db06）只进入复核" in review and "Stage 1 四场训练用 --workers 3" in review
    assert "梯度平衡假说的两项目标诊断：比值落在平衡区的训练：有 G5F3、G5F5、G3F2、G3F3；8 个候选里种子组极差低于正式参照 G2-0 的：有 " in review
    listed = review.split("对正式参照只差一项的候选：")[1].split("；")[0].split("、")
    assert listed == ["G5F3（差换手 5.0×）"]  # 换手差距按倍数（1 位小数带 ×），其余差距 3 位小数
    new_listed = review.split("对新基线只差一项的候选：")[1].split("；")[0].split("、")
    assert [item.split("（差")[0] for item in new_listed] == ["G5F3", "G5F3-db06", "G5F5-db06"]
    for item, code in zip(new_listed[1:], ("G5F3-db06", "G5F5-db06"), strict=True):  # 差距 = 新基线净夏普 + 0.15 − 候选净夏普
        gap = promo["vs_new_baseline"]["sharpe"] + 0.15 - kpi[code]["sharpe"]
        assert item == f"{code}（差净夏普提升 {gap:.3f}）"
    for header in ("## 0. 首页直答（四问）", "## 1. 登记核对", "## 2. 对照总览", "## 3. 训练侧梯度平衡", "### 3.1 梯度诊断对比表", "### 3.2 λ 组合 × 执行档",
                   "## 4. 登记对照的配对 Bootstrap（16 组", "## 5. G2 六项核心门槛 + 第七项观察门槛", "## 6. 防空仓清单与执行计数", "## 7. 稳健性复核", "## 8. 口径说明"):
        assert header in markdown, header
    assert "| G5F3 | `p21_g05_f03` | 0.05 | 0.30 | entry 0.0020 / exit 0.0004 / 死区 0.03 | 本场训练 | 3 个 | 3 |" in markdown
    assert "| G3F3-db06 | `p21_g03_f03_db06` | 0.03 | 0.30 | entry 0.0030 / exit 0.0006 / 死区 0.06 | `p21_g03_f03` | 6 个 | - |" in markdown
    assert "| G5F3 | 0.05 | 0.3 | 统一 P0 执行基线 | 0.1000 | " in markdown and "| T2 | 0.1 | 0.6 | 统一 P0 执行基线 | " in markdown
    assert "| C2-fix | 0.1 | 0.1 | 阶段十六旧执行规则 | " in markdown
    assert "| 0.05 / 0.3（`p21_g05_f03`） | G5F3：" in markdown and "| G5F3-db06（" not in markdown  # 矩阵行按训练场次
    assert "| T2-db06：1.300（1.200；0.280；60.0×）〔Phase 20：exit 0.0004〕 |" in markdown  # 锚点的 db06 档与本阶段不同，标在格子里
    assert "- Phase 20 三个锚点的执行档取入库快照：T2 entry 0.0020 / exit 0.0004 / 死区 0.03；T2-db06 entry 0.0030 / exit 0.0004 / 死区 0.06；T3 entry 0.0020 / exit 0.0004 / 死区 0.03；" in markdown
    assert "| G5F3 对 Phase 20 | G5F3−T2 |" not in markdown and "| Stage 1 对 Phase 20 | G5F3−T2 |" in markdown
    assert "| 代码 | 决策点 | " + " | ".join(cp.COUNT_LABELS) + " |" in markdown
    assert markdown.count("| ---:") >= 9 and "**" not in "\n".join(line for line in markdown.splitlines() if line.startswith(("①", "②", "③", "④")))
    assert_tables_well_formed(markdown)


@pytest.mark.slow
def test_report_refuses_missing_tampered_or_unregistered_inputs(landed_p21: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    root, _ = landed_p21
    trained, replayed = cp.RUNS["G5F3"], cp.RUNS["G3F3-db06"]

    def tree(remove: str = "", *, summary: tuple[str, Any] | None = None, snapshot: str = "", replay: Any = None) -> Path:
        copied = _copy_tree(root, tmp_path)
        if remove:
            shutil.rmtree(copied / remove)
        if summary:
            _edit(copied / cp.c9.AI_DIR / summary[0] / "summary.json", summary[1])
        if snapshot:
            path = copied / cp.c9.AI_DIR / snapshot / "config_snapshot.yaml"
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            document["config"]["trading"]["funding_filter_24h_cap"] = 0.0009  # 快照里多出一个登记矩阵之外的键
            path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        if replay:
            _edit(copied / cp.c20.P0_DIR / f"{cp.c20.P0_REPORT}.json", replay)
        return copied

    cases: list[tuple[str, Any, str, type[Exception]]] = [
        ("缺少实验汇总", lambda: tree(remove=f"{cp.c9.AI_DIR}/{replayed}"), replayed, FileNotFoundError),
        ("缺少登记的参照", lambda: tree(replay=lambda d: d["runs"].pop("p16_c0_seq")), r"缺少登记的参照：\['C0-seq'\]", FileNotFoundError),
        ("P0 重放的规则", lambda: tree(replay=lambda d: d["rules"].update(order_review_conservative=False)), "没有同时打开", ValueError),
        ("配置差异", lambda: tree(snapshot=cp.RUNS["G5F5"]), "差异不是登记", ValueError),
        ("恒等式", lambda: tree(summary=(trained, lambda d: d["runs"]["g2"]["levels"][TAG].update(identity_error=1e-6))), "恒等式最大误差", ValueError),
        ("复用来源", lambda: tree(summary=(replayed, lambda d: d["reused_predictions_from"].update(dir="outputs/p21_g05_f03"))), "预测复用来源", ValueError),
        ("训练登记", lambda: tree(summary=(trained, lambda d: d["runs"]["g3"]["training"]["members"]["2026"][0]["cost_aware"].pop("execution"))), "没有登记训练内回放", ValueError),
        ("阶段", lambda: tree(summary=(trained, lambda d: d.update(stage="阶段二十（fixture）"))), "没有登记为阶段二十一", ValueError),
        ("封存", lambda: tree(summary=(cp.RUNS["G5F5"], lambda d: d["window"].update(panel_end="2026-12-01T23:00:00+00:00"))), "越过了封存起点", ValueError),
        ("窗口", lambda: tree(summary=(cp.RUNS["G3F2"], lambda d: d["window"].update(n_folds=20))), "不是登记的 21 折开发验证窗", ValueError),
        ("训练却复用", lambda: tree(summary=(trained, lambda d: d.update(reused_predictions_from={"dir": "outputs/x", "run_id": "x"}))), "应为本场训练，却登记了复用来源", ValueError),
        ("应当复用", lambda: tree(summary=(replayed, lambda d: d.update(reused_predictions_from=None))), "预测复用来源", ValueError),
        ("λ 与登记不符", lambda: tree(summary=(trained, lambda d: d["model"]["cost_aware"].update(lambda_gross=0.1))), "与登记不符", ValueError),
        ("弱信号滤网", lambda: tree(summary=(cp.RUNS["G5F5"], lambda d: d.update(weak_entry_filter={"quantile": 0.1, "lookback_days": 60, "rule": "x", "base": {}}))), "弱信号滤网", ValueError),
        ("缺折登记", lambda: tree(summary=(cp.RUNS["G3F3"], lambda d: d["runs"]["g1"]["training"]["members"]["42"].pop())), "逐折训练登记只有", ValueError),
    ]
    for _name, make, message, kind in cases:
        copied = make()
        with pytest.raises(kind, match=message):
            _rebuild(copied)
    with pytest.raises(ValueError, match="gate_1 只能是"):
        cp.build_p21_report(root, gate_1="green", boot=SMALL_BOOT)
    copied = _copy_tree(root, tmp_path)  # Phase 20 锚点的执行档被改动：登记核对拒绝
    path = copied / cp.c9.AI_DIR / cp.ANCHORS["T2-db06"] / "config_snapshot.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["config"]["trading"]["exit_thresh"] = 0.0006
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=r"锚点 T2-db06（p20_t2_db06）的执行档 .* 不是登记的"):
        _rebuild(copied)

    copied = _copy_tree(root, tmp_path)  # 快照里抽掉折日历：登记核对先于 DSR 扫描拒绝（比试验池的「跳过」更严）
    path = copied / cp.c9.AI_DIR / cp.RUNS["G3F2-db06"] / "config_snapshot.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["config"].pop("folds")
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="差异不是登记"):
        _rebuild(copied)
    copied = _copy_tree(root, tmp_path)  # DSR 试验池缺了一场登记的运行：第七项观察门槛拒绝出报告
    scan = dsr.scan_dev_runs(copied)
    assert cp.RUNS["G3F2-db06"] in {run["run_id"] for run in scan["included"]}
    scan["included"] = [run for run in scan["included"] if run["run_id"] != cp.RUNS["G3F2-db06"]]
    with pytest.raises(FileNotFoundError, match="DSR 试验池里没有登记的运行"):
        _rebuild(copied, scan=scan)
    copied = _copy_tree(root, tmp_path)  # 折缓存没开：八场与骨架的快照一起关掉 run.fold_cache，差异核对放行后由专门的那一条拒绝
    for run_id in (*cp.RUNS.values(), cp.TEMPLATE):
        path = copied / cp.c9.AI_DIR / run_id / "config_snapshot.yaml"
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        document["config"]["run"].pop("fold_cache")
        path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="没有打开 run.fold_cache"):
        _rebuild(copied)
    copied = _copy_tree(root, tmp_path)  # 本地明细与入库汇总对不上：防空仓清单拒绝采信
    path = copied / cp.c9.DETAILS_DIR / trained / "fills_base_g1.csv"
    fills = pl.read_csv(path)
    fills.with_columns(pl.col("notional") * 1.01).write_csv(path)
    with pytest.raises(ValueError, match="成交名义之和"):
        _rebuild(copied)


@pytest.mark.slow
def test_compare_phase21_cli_writes_the_report_under_the_registered_folder(
    landed_p21: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root, built = landed_p21
    copied = _copy_tree(root, tmp_path)
    monkeypatch.setattr(cp, "BOOT", SMALL_BOOT)
    assert cli21(["--root", str(copied), "--gate-1", "passed", "--gate-1-note", "fixture 通过"]) == 0
    out = capsys.readouterr().out
    folder = copied / cp.OUT_DIR
    assert (folder / "comparison.md").exists() and (folder / "comparison.json").exists()
    assert str(folder / "comparison.md").replace("\\", "/") in out.replace("\\", "/") and all(label in out for label in LABELS)
    landed = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] == "passed" and landed["gate_1_note"] == "fixture 通过" and landed["bootstrap"]["G5F3−T2"]["full"]["sharpe"]["n_boot"] == 200
    assert landed["answers"] == built["data"]["answers"] and list(landed["bootstrap"]) == list(cp.CONTRASTS)
    strip = lambda text_: [line for line in text_.splitlines() if not line.startswith("- 生成时间：")]  # noqa: E731  只有生成时间一行不同
    assert strip((folder / "comparison.md").read_text(encoding="utf-8")) == strip(built["markdown"])


@pytest.mark.skipif(
    not (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").exists() or not all((REPO_ROOT / cp.c9.AI_DIR / run_id / "summary.json").exists() for run_id in cp.RUNS.values()),
    reason="本机没有阶段二十一的入库汇总与对比报告（依赖不入库的本地明细）",
)
@pytest.mark.slow
@needs_rule_sources(*T3_ONLY)
def test_landed_p21_report_is_reproduced_from_the_landed_runs() -> None:
    from src.indep_ai.report import jsonable

    landed = json.loads((REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.json").read_text(encoding="utf-8"))
    assert landed["gate_1"] in ("passed", "failed"), "入库报告必须带 Gate 1 结论（unknown 的报告不能入库）"
    built = cp.build_p21_report(  # 带上入库报告的生成时间：Markdown 的「生成时间」一行也必须逐字节复现
        REPO_ROOT, created_at=datetime.fromisoformat(landed["created_at"]), gate_1=landed["gate_1"], gate_1_note=landed["gate_1_note"],
    )
    fresh = json.loads(json.dumps(jsonable(built["data"]), ensure_ascii=False))
    assert fresh == landed
    assert built["markdown"] == (REPO_ROOT / cp.OUT_DIR / f"{cp.REPORT}.md").read_text(encoding="utf-8")
    assert_tables_well_formed(built["markdown"])
