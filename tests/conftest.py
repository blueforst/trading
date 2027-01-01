"""pytest 公共夹具。仓库根目录已通过 pyproject 的 ``pythonpath`` 加入 ``sys.path``。"""
from __future__ import annotations

import importlib.util
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from src.data.synthetic import make_synthetic_panel

# --------------------------------------------------------------------------------------
# 并行运行里的显卡（阶段二十二-FIX P2-3，docs/PHASE22FIX_TASK_SPEC.md）
#
# AGENTS.md 的安排：PyTorch 的训练与冒烟跑在 RTX 3060 6G 上，训练期间不要在这张卡上并发别的任务。pytest-xdist 的每个 worker 是独立
# 进程，各有各的 CUDA 上下文，而 torch 的缓存分配器只向显卡申请、几乎不归还：2026-12-22 实测 6 个 worker 同时在显卡上训练把卡占满
# （5,912 / 6,144 MiB）。2026-12-23 逐用例记录（``PYTEST_GPU_MEM_LOG``）查清了三层原因，并行运行时相应做三件事——
# 1. 会用显卡的用例（``CUDA_TESTS``：文件名 → 测试函数名）归入同一个 xdist 分组 ``gpu``：并行必须用 ``--dist loadgroup``，同一组的
#    用例只由一个 worker 执行，整次运行只有一个 CUDA 上下文（其他 worker 分摊纯规则 / 对比 / 只读用例）。分组名是 worker 进程自己在
#    收集结束时从用例的 ``xdist_group`` 标记算出来的，而 worker 里的 ``numprocesses`` 被 xdist 置成 None——给用例打标记的条件必须
#    同时认主进程的 ``-n`` 与 worker 的 ``workerinput``，否则 worker 报上去的分组名全是空、``loadgroup`` 退化成逐条平均分配。
#    登记粒度是测试函数（``originalname``：同一函数的各个参数化用例同进同出）。2026-12-24 按逐用例体检（``PYTEST_CUDA_USE_LOG``，见
#    :func:`_cuda_use_note`）登记：原先按文件登记的 21 个文件 703 个用例里，只有 73 个（约 570 秒）在这条用例的区间里（上一条用例结束
#    到这一条结束，含夹具准备）真的让 CUDA 分配器成交过分配，其余 630 个（约 727 秒）是纯配置 / 数组 / 路径类，留在分组里只会串在
#    关键路径上（docs/PHASE22FIX_REWORK2_RECORD.md）。起过子进程的用例一律留在分组里：子进程里的显卡使用，本进程的分配器计数器看不到。
# 2. gpu 分组的用例在 worker 里整条持有一把跨进程的独占锁（夹具开头拿、收尾最后放）：同一台机器上另一次并行的运行、分组之外
#    第一次初始化 CUDA 的进程，同一时刻也只有一个在显卡上训练。分组之外的用例用了显卡——本进程第一次初始化，或在已经初始化的上下文
#    里成交过分配（收尾时逐用例比对分配器计数）——收尾报错并点名用例（``CUDA_TESTS`` 漏登记）。
# 3. 用过大块显存的用例（峰值已分配 ≥ ``GPU_HEAVY_BYTES``）结束后先做垃圾回收、再把分配器留下的空闲保留段还给显卡：一条阶段十
#    冒烟用例峰值已分配 750 MB、保留 2,168 MB，此前 worker 会带着这 2.3 GB 跑完整个会话。峰值一直在空闲水位（CUDA 上下文本身
#    约 65 MB）的用例不回收——2026-12-23 实测 593 个用过显卡的用例里 583 个属于这一类，逐用例 ``gc.collect()`` 只是白付时间。
# 用例用的设备与串行运行完全相同（不屏蔽显卡：把 torch 用例赶到 CPU 既慢，又让在 CUDA 上生成的黄金摘要失效）。串行运行不装锁。
# 诊断开关 ``PYTEST_GPU_MEM_LOG``（见 :func:`_gpu_memory_note`）每个用过显卡的用例要多花约 2 秒，只用于查显存；计时与登记
# 测试记录时不要打开（2026-12-23 实测：打开时 Gate 1 档多出约 20 分钟）。
# --------------------------------------------------------------------------------------
CUDA_TESTS: dict[str, frozenset[str]] = {  # 文件名 → 会训练 torch 模型、把张量送上显卡或起子进程跑训练的测试函数名
    "test_phase4_meta_ai.py": frozenset({
        "test_cli_smoke_test_reports_the_replay",
        "test_cli_smoke_test_runs_the_whole_file_interface_under_ten_seconds",
        "test_importing_one_branch_never_loads_the_other",
    }),
    "test_phase9_indep_ai.py": frozenset({
        "test_importing_indep_ai_loads_neither_another_branch_nor_a_heavy_dependency",
        "test_the_other_five_models_smoke_run_end_to_end",
    }),
    "test_phase10_ai_r15.py": frozenset({
        "test_indep_ai_is_still_the_nine_locked_modules_and_the_phase10_comparison_lives_in_compare_p9",
    }),
    "test_phase11_dual_audit.py": frozenset({
        "test_ai_entry_scripts_touch_only_the_shared_base_and_indep_ai",
        "test_the_phase10_locked_configs_smoke_bit_identically_and_carry_no_phase11_key",
        "test_the_r_n3_smoke_records_fold_training_losses_and_labels_the_phase",
        "test_the_rule_audit_entry_script_stays_inside_the_portfolio_layer_and_never_touches_the_ai_line",
    }),
    "test_phase13a_ai_upgrade.py": frozenset({
        "test_the_p13_compare_script_touches_only_the_shared_base_and_indep_ai",
        "test_the_panel_export_script_stays_inside_the_joint_layer_and_never_touches_the_ai_line",
    }),
    "test_phase13a2_precision_upgrade.py": frozenset({
        "test_the_p13a2_compare_script_touches_only_the_shared_base_and_indep_ai",
    }),
    "test_phase14_g2.py": frozenset({
        "test_compare_phase14_script_stays_in_indep_ai_and_prints_key_lines",
        "test_mlp_smoke_configs_run_and_register_their_switches",
    }),
    "test_phase15b_mlp_5m.py": frozenset({
        "test_aux_labels_are_computed_once_and_match_the_per_seed_recomputation",
        "test_batch1_configs_smoke_with_curves_and_unestimatable_register",
        "test_batch2_configs_smoke_end_to_end",
        "test_compare_phase15b_script_stays_in_indep_ai_and_prints_key_lines",
        "test_dual_tcn_cuda_path_uses_amp_and_pinned_batches_and_restores_the_process_flags",
        "test_fold_cache_round_trip_is_keyed_by_an_input_fingerprint",
        "test_grid_export_smoke_and_cli_write_only_under_the_given_output",
        "test_old_configs_keep_their_summary_and_snapshot_shape",
        "test_views_differ_only_through_the_minute_branch",
    }),
    "test_phase16_cost_training.py": frozenset({
        "test_c0_seq_skips_the_replay_while_c1_replays_exactly_once_per_chunk",
        "test_c2_with_a_zero_fee_coefficient_is_bitwise_c2_gross_in_the_trainer",
        "test_fit_fold_registers_the_cost_aware_diagnostics_and_the_fold_cache_round_trips_them",
        "test_seal_assertion_refuses_a_chunk_reaching_into_validation",
        "test_trainer_is_deterministic_and_replays_only_the_fit_segment",
    }),
    "test_phase17_eng_fix.py": frozenset({
        "test_c0_seq_fast_path_skips_the_replay_inputs_and_matches_the_full_replay_with_zero_coefficients",
    }),
    "test_phase18_order_review.py": frozenset({
        "test_compatibility_mode_keeps_the_task_brief_failures",
        "test_pipeline_smoke_with_order_review_registers_the_block",
        "test_replay_reports_day_phase_sensitivity_and_the_pipeline_carries_it",
    }),
    "test_phase18_train_schedule.py": frozenset({
        "test_batch_equivalence_diagnostic_smoke",
        "test_pipeline_smoke_registers_the_train_schedule",
        "test_sample_order_and_chunk_shuffle_in_the_trainers",
    }),
    "test_phase19_p0.py": frozenset({
        "test_grad_terms_are_registered_only_when_slope_fixed_is_on",
    }),
    "test_phase19_p1b.py": frozenset({
        "test_cs_loss_fit_registers_diagnostics_and_alt_predictions",
        "test_default_off_path_reproduces_the_phase16_golden_digests",
        "test_fit_fold_registers_cs_loss_and_seed_predictions_writes_alt_predictions",
        "test_smoke_pipeline_records_cs_loss_summary_and_alt_predictions",
    }),
    "test_phase20_c2_turnover.py": frozenset({
        "test_cost_aware_trading_terms_still_refuse_the_calendar_and_the_weak_filter",
        "test_cost_aware_training_runs_under_the_p0_execution_rules_and_registers_them",
        "test_pipeline_smoke_with_the_weak_filter_registers_the_block_and_saves_events",
        "test_stage2_training_config_smoke_trains_under_the_p0_execution_rules",
    }),
    "test_phase21_grad_balance.py": frozenset({
        "test_a_failing_worker_reraises_in_the_main_process",
        "test_a_worker_process_matches_the_main_process_fold_for_fold",
        "test_workers_two_on_the_single_model_and_blend_paths",
        "test_workers_two_reproduces_the_single_process_loop_bit_for_bit",
    }),
    "test_phase22_fix_boundary.py": frozenset({
        "test_test_first_hour_never_reaches_validation_loss_or_early_stopping",
        "test_with_a_72h_label_and_the_purge_equal_to_it_the_test_first_hour_stays_out_of_validation",
    }),
    "test_phase22_training.py": frozenset({
        "test_degenerate_single_phase_training_is_bitwise_the_current_path",
        "test_six_phase_training_replays_each_phase_per_chunk_and_keeps_a_parallel_checkpoint",
        "test_smoke_pipeline_writes_alt_predictions_and_reuse_alt_reads_them",
    }),
    "test_phase23_orthogonal_alpha.py": frozenset({
        "test_smoke_runs_carry_the_phase23_registrations_end_to_end",
    }),
    "test_phase24_speedup.py": frozenset({
        "test_stripping_execution_watch_inside_the_trainer_is_bit_identical",
        "test_trainer_refuses_nothing_new_when_the_watch_is_on",
        "test_the_final_out_of_sample_replay_keeps_a_complete_watch",
    }),
    "test_phase24_cs_attn.py": frozenset({
        "test_attention_never_crosses_time_is_equivariant_and_ignores_padding_content",
        "test_the_same_seed_rebuilds_the_same_weights_and_predictions",
        "test_the_formal_config_smoke_runs_on_the_single_phase_cost_aware_path",
    }),
    "test_phase28_multiscale.py": frozenset({  # 阶段二十八 Track 3：三场 mlp_multiscale 冒烟（device auto）与三场融合
        "test_smoke_runs_carry_mlp_multiscale_and_the_blends_end_to_end",
    }),
    "test_phase30_adapt.py": frozenset({  # 阶段三十 Track 2：带时间衰减的 LightGBM（CPU）与六时点成本感知 MLP（device auto）冒烟
        "test_smoke_registers_the_decay_for_lgbm_and_the_six_phase_cost_aware_mlp",
    }),
    "test_phase30_film_ctx.py": frozenset({  # 阶段三十 Track 3：FiLM × 截面上下文网络在显卡上的等价性 / 不变性与正式配置冒烟（device auto）
        "test_zero_initialised_film_ctx_reproduces_m0_bitwise_on_cuda",
        "test_section_context_and_batching_invariances_on_cuda",
        "test_the_formal_config_smoke_runs_through_the_six_phase_cost_aware_path",
    }),
    "test_phase34_orth_arch.py": frozenset({  # 阶段三十四 Track 2：五场 36d / cs_vol_orth 冒烟（三场 LightGBM 在 CPU、两场六时点成本感知 MLP device auto）
        "test_smoke_runs_carry_the_36d_and_vol_orth_registrations_end_to_end",
    }),
    "test_phase34_paper_v2.py": frozenset({  # 阶段三十四 Track 3：离线模拟盘 v2 的端到端闭环（冻结时在合成面板上训练 LightGBM 与 M0 多任务 MLP，device auto）
        "test_offline_smoke_closed_loop_for_both_templates_then_replay_booked_and_tamper",
        "test_cli_modes_run_the_closed_loop_and_report",
        "test_compare_gate_runs_the_five_live_checks_and_fault_injection_fails_closed",
    }),
}
GPU_TEST_FILES: frozenset[str] = frozenset(CUDA_TESTS)  # 登记了用显卡用例的文件
GPU_GROUP = "gpu"
# 模块级夹具建一遍要好几秒的测试文件 → xdist 分组名（见 pytest_collection_modifyitems）。模块级夹具是每个 worker 各建一份的：一个文件里的用例分给
# 几个 worker，夹具就被建几遍。2026-12-24 实测一次 Gate 1 档里重复的建树：test_phase12b_blind_and_risk 的 blind_smoke 2 遍（88 + 89 秒）、
# test_phase13a2_precision_upgrade 的 smokes 2 遍（34 + 37 秒）……合计约 207 个 worker 秒。登记的文件里用到模块级夹具的用例落在同一个 worker 上；
# 其中 gpu 分组的用例也用到同一个夹具时，其余用例跟着进 gpu 分组（否则夹具还是被建两遍）。括号里是 2026-12-24 实测的单遍秒数。
HEAVY_MODULES: dict[str, str] = {
    "test_phase22_compare.py": "p22_landed_tree",  # landed_p22：阶段二十二对比的合成基准树（42）
    "test_phase12b_blind_and_risk.py": "p12b_blind_smoke",  # blind_smoke（89）
    "test_phase13a_ai_upgrade.py": "p13a_smokes",  # p13_smokes 等（56）
    "test_phase13a2_precision_upgrade.py": "p13a2_smokes",  # smokes（37）
    "test_phase15b_mlp_5m.py": "p15b_worlds",  # p15_world / dual_world / landed_p15 / p15_report（16）
    "test_phase17_compare.py": "p17_landed",  # landed_p17（14）
    "test_phase13b_paper_runner.py": "p13b_smoke",  # smoke（14）
    "test_phase11_dual_audit.py": "p11_smokes",  # a3_smoke / audit_smoke（14、9）
    "test_phase18_exposure_audit.py": "p18_smoke",  # smoke / report（11）
    "test_phase18_compare.py": "p18_landed",  # landed_p18（10）
    "test_phase7_rp.py": "p7_worlds",  # tri_world 等（8）
    "test_phase16_cost_aware.py": "p16_smoke",  # smoke / fabricated（7）
    "test_phase21_grad_balance.py": "p21_landed",  # landed_p21（6）
    "test_phase9_indep_ai.py": "p9_world",  # world / smoke（6）
    "test_phase20_compare.py": "p20_landed",  # landed_p20（6）
    "test_phase8_audit_micro.py": "p8_worlds",  # cta_world / oi_world（5）
    "test_phase6_tri_pillar.py": "p6_world",  # world（4）
}
GPU_LOCK_NAME = "crypto_xs_quant_gpu.lock"  # 系统临时目录：所有 worker、worktree 与并行的另一次运行共用同一把锁
GPU_RELEASE_BYTES = 32 * 2**20  # 用例结束后空闲的保留段超过这个数才回收
GPU_HEAVY_BYTES = 256 * 2**20  # 用例的峰值已分配到这个数才算用过显卡的大块内存：只有这类用例结束后才做完整的垃圾回收
_TURN: dict[str, Any] = {"handle": None}
_CURRENT: dict[str, Any] = {"file": None, "grouped": False}  # 正在跑（或刚跑完）的用例：所在文件、是否在 gpu 分组里
_LAST: dict[str, Any] = {"alloc": 0, "init": False, "started": False}  # 上一条用例结束时本进程的分配器成交次数与 CUDA 初始化状态：下一条用例的区间从这里起算


def _in_gpu_group(item: Any) -> bool:
    """用例是否登记为用显卡：文件名 + 测试函数名（``originalname`` 不带参数化后缀，同一函数的各个参数化用例同进同出）。"""
    registered = CUDA_TESTS.get(os.path.basename(str(item.path)), frozenset())
    return getattr(item, "originalname", item.name) in registered


def _cuda_state() -> dict[str, Any]:
    """此刻本进程的分配器成交次数与 CUDA 初始化状态（没用过显卡 = 0 / False）。"""
    torch = sys.modules.get("torch")
    return {"alloc": _cuda_alloc_count(), "init": torch is not None and torch.cuda.is_initialized()}


# 不要给 CUDA 缓存分配器设取整档位（PYTORCH_CUDA_ALLOC_CONF=roundup_power2_divisions=…）：它确实能减少碎片，但 2026-12-23 实测会改变
# CUDA 上 TCN 冒烟的数值（阶段十 M_N2 的黄金摘要随档位变化），碰不得。减少 worker 常驻显存只靠用例结束后归还空闲的保留段
# （:func:`_release_cached_gpu_memory`）。另：这个环境变量里出现非法项时 torch 不报配置错误，而是 c10_cuda.dll 初始化失败
# （OSError WinError 1114），很容易误判成环境问题。


GPU_LOCK_POLL_SEC = 0.25
GPU_LOCK_TIMEOUT_SEC = 3600.0  # 等锁的上限（环境变量 PYTEST_GPU_LOCK_TIMEOUT_SEC 可改）：到点报错并点名持锁的进程，不在那里无声无息地等


def _gpu_lock_path() -> Path:
    return Path(tempfile.gettempdir()) / GPU_LOCK_NAME


def _lock_byte(handle: Any) -> None:
    """非阻塞地独占锁一个字节（锁的是文件偏移 0 的那一个字节）：Windows 用 ``msvcrt.locking``，其余平台用 ``fcntl.flock``。
    只在真的要拿锁时才导入平台模块——没持锁的收尾路径（串行运行、不碰显卡的用例、没有 msvcrt 的 Linux）不经过这里。"""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_byte(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _gpu_lock_note_path() -> Path:
    """持锁进程的记录文件（锁文件旁边）：Windows 的字节锁是强制锁，锁着的时候连读锁文件都会被拒，记录不能写在锁文件里。"""
    path = _gpu_lock_path()
    return path.with_name(path.name + ".holder")


def _lock_holder() -> str:
    """持锁进程留在记录文件里的那行字：等锁超时时点名用。"""
    try:
        return _gpu_lock_note_path().read_text(encoding="utf-8").strip() or "（持锁进程没有留字）"
    except OSError:
        return "（没有持锁进程的记录）"


def _acquire_gpu() -> None:
    """阻塞式独占锁：别的进程正在用显卡时在这里轮询等待；拿到之后把自己的进程号与时刻写在锁文件里（偏移 1 起）。
    超过 ``GPU_LOCK_TIMEOUT_SEC`` 仍在等即抛 :class:`TimeoutError`，带上锁文件路径与持锁进程，便于定位。"""
    handle = _gpu_lock_path().open("a+b")
    try:
        waited, limit = 0.0, float(os.environ.get("PYTEST_GPU_LOCK_TIMEOUT_SEC", GPU_LOCK_TIMEOUT_SEC))
        while True:
            try:
                _lock_byte(handle)
                break
            except OSError:
                if waited >= limit:
                    raise TimeoutError(
                        f"等显卡锁超过 {limit:.0f} 秒：{_gpu_lock_path().as_posix()} 由另一个进程持着（{_lock_holder()}）"
                    ) from None
                time.sleep(GPU_LOCK_POLL_SEC)
                waited += GPU_LOCK_POLL_SEC
        _gpu_lock_note_path().write_text(f"pid {os.getpid()} 自 {time.strftime('%Y-%m-%d %H:%M:%S')} 起持锁", encoding="utf-8")
    except BaseException:
        handle.close()
        raise
    _TURN["handle"] = handle


def _release_gpu() -> None:
    handle = _TURN["handle"]
    if handle is None:
        return  # 没持锁（串行运行、不碰显卡的用例）：什么都不导入、什么都不做
    _TURN["handle"] = None
    try:
        _unlock_byte(handle)
    finally:
        handle.close()
        try:
            _gpu_lock_note_path().unlink(missing_ok=True)
        except OSError:
            pass


def _install_gpu_turn() -> None:
    """给 ``torch.cuda._lazy_init`` 套上钩子：CUDA 在本进程的**第一次**初始化之前先排队拿锁（收集期、分组之外的用例 …）。

    钩子只在尚未初始化时拿锁。``torch.cuda`` 的统计 API（``memory_stats`` / ``memory_reserved`` …）每次都会再调一次 ``_lazy_init``，
    要是每次调用都拿锁，用例收尾里「先放锁、再统计」的顺序就会把锁悄悄拿回去、再也不放（2026-12-23 实测 GPU worker 因此几乎
    全程持锁，别的 worker 一直等）。按用例的持锁在夹具 :func:`_gpu_turn` 里做。"""
    import torch

    original = torch.cuda._lazy_init

    def lazy_init(*args: Any, **kwargs: Any) -> Any:
        if not torch.cuda.is_initialized() and _TURN["handle"] is None:
            _acquire_gpu()
        return original(*args, **kwargs)

    torch.cuda._lazy_init = lazy_init


class _TorchLockInstaller:
    """torch 第一次被导入后再装钩子：只跑纯规则用例的运行 / worker 不白付 torch 的导入时间。"""

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        if name != "torch":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("torch")
        if spec is not None and spec.loader is not None:
            original_exec = spec.loader.exec_module

            def exec_module(module: Any) -> None:
                original_exec(module)
                _install_gpu_turn()

            spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def pytest_configure(config: pytest.Config) -> None:
    workers = int(config.getoption("numprocesses", default=0) or 0)
    # worker 缺省不超过 3 个：GPU 用例归在同一个分组、只由一个 worker 串行执行，这条链是整次运行的关键路径，其余用例分给另外两个
    # worker 已经盖得住（实测耗时见 docs/PHASE22FIX_TASK_SPEC.md 的验收报告 reports/engineering/phase22_fix_verification.md）
    limit = int(os.environ.get("PYTEST_MAX_WORKERS", "3"))
    if workers > limit:
        raise pytest.UsageError(
            f"并行 worker 缺省不超过 {limit} 个（收到 -n {workers}）：GPU 用例由一个 worker 串行执行，更多的 worker 不会更快、只会多占内存；"
            "确实需要时用环境变量 PYTEST_MAX_WORKERS 放宽"
        )
    if workers > 1 and config.getoption("dist", default="no") != "loadgroup":
        raise pytest.UsageError(
            f"并行运行（-n {workers}）必须用 --dist loadgroup：会初始化 CUDA 的测试文件归在同一个分组里、只由一个 worker 执行，"
            "整次运行只有一个 CUDA 上下文；--dist worksteal 会让多个 worker 各建一份 CUDA 上下文"
        )
    if "PYTEST_XDIST_WORKER" in os.environ:
        sys.meta_path.insert(0, _TorchLockInstaller())


def _parallel_run(config: pytest.Config) -> bool:
    """是否并行运行：主进程看 ``-n`` 的数量；worker 进程里 xdist 把 ``numprocesses`` 置成 None，改看它注入的 ``workerinput``。"""
    return int(config.getoption("numprocesses", default=0) or 0) > 1 or hasattr(config, "workerinput")


def _module_fixtures(item: Any) -> frozenset[str]:
    """用例用到的模块级夹具名（pytest.Function 以外的对象、或没有夹具定义可查：空集）。"""
    definitions = getattr(getattr(item, "_fixtureinfo", None), "name2fixturedefs", None) or {}
    return frozenset(
        name for name in getattr(item, "fixturenames", ()) if name in definitions and getattr(definitions[name][-1], "scope", None) == "module"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # 分组名由 worker 在收集结束时从各用例的标记算出（xdist remote.py 的 pytest_collection_finish），所以标记必须在每个进程里都打上。
    # 一个用例只能带一个 xdist_group 标记（带两个 xdist 直接报 UsageError）。
    if _parallel_run(config):
        grouped = [item for item in items if _in_gpu_group(item)]
        for item in grouped:
            item.add_marker(pytest.mark.xdist_group(GPU_GROUP))
        if not hasattr(config, "workerinput"):
            print(f"\n[gpu] {len(grouped)} 个用例归入分组 {GPU_GROUP!r}（一个 worker、一个 CUDA 上下文）", file=sys.stderr, flush=True)
        # 重的模块级夹具（HEAVY_MODULES）：登记的文件里用到模块级夹具的用例归入同一个分组，夹具只建一遍。其中 gpu 分组的用例也用到某个模块级夹具时，
        # 用到这个夹具的其余用例跟着进 gpu 分组——否则它还是会在 gpu worker 与另一个 worker 上各建一遍。
        shared_on_gpu: dict[str, set[str]] = {}
        for item in grouped:
            name = os.path.basename(str(item.path))
            if name in HEAVY_MODULES:
                shared_on_gpu.setdefault(name, set()).update(_module_fixtures(item))
        kept = pulled = 0
        for item in items:
            if _in_gpu_group(item):
                continue
            name = os.path.basename(str(item.path))
            used = _module_fixtures(item) if name in HEAVY_MODULES else frozenset()
            if used:
                follows = bool(used & shared_on_gpu.get(name, set()))
                item.add_marker(pytest.mark.xdist_group(GPU_GROUP if follows else HEAVY_MODULES[name]))
                kept += 1
                pulled += follows
        if not hasattr(config, "workerinput"):
            print(
                f"\n[fixtures] {kept} 个用例因重的模块级夹具归入分组（其中 {pulled} 个跟着 gpu 分组走："
                f"{sum(len(v) for v in shared_on_gpu.values())} 个模块级夹具 gpu 分组的用例也在用）",
                file=sys.stderr, flush=True,
            )


def _release_cached_gpu_memory() -> None:
    """用例结束：真的用过大块显存的用例（峰值已分配 ≥ ``GPU_HEAVY_BYTES``）才先收掉循环引用里的死张量、再把分配器留着的空闲保留段
    还给显卡（``torch.cuda.empty_cache``）；或者当场就有 ≥ ``GPU_RELEASE_BYTES`` 的空闲保留段。其余用例直接返回，不付 ``gc.collect()``。"""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() < GPU_RELEASE_BYTES and torch.cuda.max_memory_allocated() < GPU_HEAVY_BYTES:
        return
    gc.collect()
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() >= GPU_RELEASE_BYTES:
        torch.cuda.empty_cache()


def _gpu_memory_note(nodeid: str) -> None:
    """诊断（环境变量 ``PYTEST_GPU_MEM_LOG`` 指向一个 jsonl 时才记）：用过显卡的用例结束时，本进程 torch 的已分配 / 已保留与
    峰值，连同操作系统看到的本进程独占显存各记一行——用来找出把 worker 的显存攒高的用例。

    每一行要起一个 PowerShell 取性能计数器，实测约 2 秒：只用来查显存，计时或登记测试记录（``--record-tests``）时不要打开。"""
    path = os.environ.get("PYTEST_GPU_MEM_LOG")
    torch = sys.modules.get("torch")
    if not path or torch is None or not torch.cuda.is_initialized():
        return
    allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    record = {
        "nodeid": nodeid, "pid": os.getpid(),
        "alloc_mb": round(allocated / 2**20, 1), "reserved_mb": round(reserved / 2**20, 1),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1), "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    try:
        out = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples"
                f" | Where-Object {{ $_.InstanceName -like 'pid_{os.getpid()}_*' }} | Measure-Object -Property CookedValue -Sum"
                " | ForEach-Object { [math]::Round($_.Sum / 1MB) }",
            ],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        record["os_mb"] = round(float(out)) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        record["os_mb"] = None
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _cuda_alloc_count() -> int:
    """本进程 torch 的 CUDA 分配器到此刻为止成交的分配次数（没用过显卡 = 0）。只读一个计数器，不同步设备、不回收，微秒级。"""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return 0
    return int(torch.cuda.memory_stats().get("allocation.all.allocated", 0))


_USE: dict[str, Any] = {"spawned": 0, "counters": False}
# 诊断打开时给子进程计数（用例里起的子进程 / 进程池里的显卡使用，本进程的分配器计数器看不到）
_SPAWN_SITES: tuple[tuple[str, str], ...] = (("subprocess", "Popen"), ("multiprocessing.process", "BaseProcess"))


def _install_spawn_counters() -> None:
    if _USE["counters"]:
        return
    _USE["counters"] = True
    for module_name, class_name in _SPAWN_SITES:
        owner = getattr(importlib.import_module(module_name), class_name)
        original = owner.__init__ if class_name == "Popen" else owner.start

        def counted(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            _USE["spawned"] += 1
            return _original(self, *args, **kwargs)

        setattr(owner, "__init__" if class_name == "Popen" else "start", counted)


def _cuda_use_note(path: str, nodeid: str, before: dict[str, Any], after: dict[str, Any]) -> None:
    """诊断（环境变量 ``PYTEST_CUDA_USE_LOG`` 指向一个 jsonl 时才记）：每个用例结束时记一行——它是否在 gpu 分组里、从上一条用例结束到
    这一条结束之间（**含这条用例的夹具准备**）CUDA 分配器成交了几次分配、起过几个子进程、是不是这段里本进程第一次初始化了 CUDA。用来体检 gpu
    分组里哪些用例其实不碰显卡（纯配置 / 数组 / 路径类），可以迁出分组分给别的 worker。与 ``PYTEST_GPU_MEM_LOG`` 不同，这里每条用例只多两次
    计数器读取（2026-12-24 实测可忽略），计时也可以开。"""
    record = {
        "nodeid": nodeid, "file": _CURRENT["file"], "gpu_group": _CURRENT["grouped"],
        "initialized_here": not before["init"] and after["init"],
        "alloc_calls": after["alloc"] - before["alloc"], "spawned": _USE["spawned"] - before["spawned"],
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@pytest.fixture(autouse=True)
def _gpu_turn(request: pytest.FixtureRequest):
    """并行运行的 worker 里：gpu 分组的用例整条持锁（训练期间别的进程不进显卡），其余用例不拿锁；收尾先回收空闲保留段、记显存，
    **最后**才放锁。收尾再核对一次：分组之外的用例在这条用例的区间里（上一条用例结束到这一条结束，含模块级夹具的准备）用过显卡即报错。"""
    grouped = _in_gpu_group(request.node)
    _CURRENT.update(file=os.path.basename(str(request.path)), grouped=grouped)
    if not _LAST["started"]:  # 本进程第一条用例：区间从现在起算，收集期不算在用例头上
        _LAST.update(_cuda_state(), started=True)
    if hasattr(request.config, "workerinput") and grouped:
        _acquire_gpu()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
    use_log = os.environ.get("PYTEST_CUDA_USE_LOG")
    if use_log:
        _install_spawn_counters()
    before = {**_LAST, "spawned": _USE["spawned"]}  # 区间起点取上一条用例结束时的状态：这条用例的模块级夹具准备发生在这之间
    yield
    try:
        if torch is not None and torch.cuda.is_initialized():
            _release_cached_gpu_memory()  # 分配器只留不还：用例之间把空闲的保留段还给显卡
            _gpu_memory_note(request.node.nodeid)
        if use_log:
            _cuda_use_note(use_log, request.node.nodeid, before, _cuda_state())
    finally:
        _release_gpu()  # 最后放锁：下一个要用显卡的用例（任何进程）重新排队
    after = _cuda_state()
    used_gpu = after["alloc"] > before["alloc"] or after["init"] and not before["init"]
    _LAST.update(alloc=after["alloc"], init=after["init"])
    _CURRENT["grouped"] = False  # 到下一条用例的夹具准备之前不在任何用例里
    if not grouped and used_gpu:
        pytest.fail(
            f"用例在 gpu 分组之外用了显卡：把 {request.node.path.name}::{getattr(request.node, 'originalname', request.node.name)} "
            "登记进 tests/conftest.py 的 CUDA_TESTS",
            pytrace=False,
        )


# --------------------------------------------------------------------------------------
# 合成入库树里的纯规则参照（阶段二十二-FIX 返工 05）
#
# compare_p9.rule_source_verdict 只认登记在册的可信开发期专用来源：三件文件（配置快照 / 入库汇总 / 本地逐日净值）的大小与 SHA-256 与登记
# 逐一相同，才打开内容。pytest 临时目录下由测试自己拼出来的参照在这里登记：session 级 autouse 夹具把查登记册的那一步换成「合成树首次被核验时
# 记下当时的身份」——之后文件被改过照样拒绝。真实检出不走这条路；要验严格路径的用例用 strict_rule_sources 换回只查登记册的实现。
# 夹具是 session 级的：模块级夹具（比如 test_phase22_compare 的 landed_p22）在任何一个用例的函数级夹具之前就会装配，那时也要认合成树。
# --------------------------------------------------------------------------------------
_RULE_SOURCES = "src.indep_ai.compare_p9"


@pytest.fixture(scope="session", autouse=True)
def _fixture_rule_sources(request: pytest.FixtureRequest) -> Iterator[None]:
    module = sys.modules.get(_RULE_SOURCES)  # 用例模块在收集期就导入了 compare_p9；没有导入的会话（比如只跑纯规则用例）什么都不用做
    if module is None:
        yield
        return
    base = Path(request.config._tmp_path_factory.getbasetemp()).resolve()  # type: ignore[attr-defined]
    cache: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    def lookup(root: Path, run_id: str) -> dict[str, dict[str, Any]] | None:
        resolved = Path(root).resolve()
        if not resolved.is_relative_to(base) or run_id in module.RULE_DEV_SOURCES:
            return module._strict_rule_source(resolved, run_id)
        return cache.setdefault((resolved.as_posix(), run_id), {name: module.file_identity(path) for name, path in module.rule_source_files(resolved, run_id).items()})

    patcher = pytest.MonkeyPatch()
    patcher.setattr(module, "_registered_source", lookup)
    registry: dict[str, dict[str, dict[str, Any]]] = {}
    patcher.setattr(module, "RULE_DEV_SOURCES", registry)
    request.addfinalizer(patcher.undo)
    yield


@pytest.fixture
def strict_rule_sources(monkeypatch: pytest.MonkeyPatch) -> Any:
    """换回只查登记册的严格实现（合成树不自动登记）；用例里用 ``c9.RULE_DEV_SOURCES[run_id] = …`` 登记可信来源，用例结束恢复原登记册
    （阶段二十三起生产登记册里有 ``p23_ref_t3_dev``，不能清空——同一 worker 里之后依赖它的用例要照常读到）。"""
    module = sys.modules[_RULE_SOURCES]
    monkeypatch.setattr(module, "_registered_source", module._strict_rule_source)
    original = dict(module.RULE_DEV_SOURCES)
    yield module
    module.RULE_DEV_SOURCES.clear()
    module.RULE_DEV_SOURCES.update(original)


@pytest.fixture
def production_rule_sources() -> Any:
    """用生产登记册（随代码入库的那一份）核验真实检出里的纯规则参照——只有读登记在册的真实产物（阶段二十三的 ``p23_ref_t3_dev``）的用例才用；
    用例结束换回 session 级夹具的合成树登记册。"""
    module = sys.modules[_RULE_SOURCES]
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, "_registered_source", module._strict_rule_source)
        patcher.setattr(module, "RULE_DEV_SOURCES", module._PRODUCTION_RULE_DEV_SOURCES)
        yield module


@pytest.fixture(scope="session")
def small_panel():
    """约 30 个合约 × 100 天的合成 1H 面板（会话级复用）。"""
    return make_synthetic_panel(n_symbols=30, n_hours=24 * 100, seed=1)
