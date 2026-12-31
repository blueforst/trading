#!/usr/bin/env python
"""【独立 AI 线 · 阶段三十二】K32-7 的逐位对账与计时门记录：从 bench 产物生成 ``reports/joint/phase32_arch_breakthrough/fast_fit_parity.json``。

bench 产物由 ``E:/E_workspace/_scratch/p32/realfold_bench_p32.py``（折 10 / 种子 42 / 2 轮，``TRADING_FAST_FIT=0``（模式 B）对 ``=1``（模式 C）；计时门
3 进程 × 折 0 / 10 / 20 × 种子 42 / 1042 / 2042 × 2 轮，6 相位）落盘；本脚本只读它们：逐字段比较两份指纹（样本行 / 测试预测 / 并行检查点预测 /
梯度诊断 / 权重 / 挤空概率）、记两边的耗时、计时门的逐折秒数与 ``T_proj_6ph`` 推算，另读两场正式训练汇总里的耗时。只描述、不改任何数值。

二次返工 V2-P0-3（fail-closed）：按模型与路径显式声明 ``summary`` 必需哈希键集合（:data:`REQUIRED_SUMMARY_HASHES`，每个都必须是非空字符串）与
pkl 必需载荷（:data:`PKL_ITEMS` 七元指纹元组，``diag`` / ``params`` 必须是非空字典，``p32_mlp_asym_ls`` 另须有挤空概率数组）；空字典、两侧同缺
必需键一律 ``INCOMPLETE``，严禁标 ``ALL IDENTICAL``；两边的耗时必须是有限正数；全部校验完成后再决定输出——有问题先报 ``FAIL-CLOSED``、退出 1，
不打印成功字样、不覆写上一版正式记录。

用法：
    uv run python scripts/run_phase32_fast_fit_record.py --bench E:/E_workspace/_scratch/p32/bench
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.joint import compare_p32 as cp  # noqa: E402

OUT_PATH = f"{cp.OUT_DIR}/fast_fit_parity.json"
MODELS: tuple[str, ...] = ("p32_mlp_asym_ls", "p32_tcn_ca")
# 每个模型的逐位对账：(模式 B 的 tag, 模式 C 的 tag, 这一对覆盖的训练路径)。tcn_ca 有两对——正式训练走的 Branch B 单时点路径，与计时门配置的六相位路径
PARITY_TAGS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "p32_mlp_asym_ls": (("asym_B", "asym_C", "六相位 trade_phases [0, 4, 8, 12, 16, 20] + 并行选轮（正式训练用的路径）"),),
    "p32_tcn_ca": (("tcn_B", "tcn_C", "Branch B：trade_phases [0] + 并行选轮（正式训练用的路径）"), ("tcn_B6", "tcn_C6", "六相位 trade_phases [0, 4, 8, 12, 16, 20]（计时门的配置）")),
}
PARITY_SEED, PARITY_FOLD, PARITY_EPOCHS = 42, 10, 2
GATE_SEEDS, GATE_FOLDS, GATE_WEIGHTS = (42, 1042, 2042), (0, 10, 20), {0: 0.1519, 10: 0.3407, 20: 0.5075}
AVG_EPOCHS, BRANCH_A_MAX_HOURS = 14, 6.5
# bench 汇总 ``hashes[种子][折]`` 里逐位对账必需的指纹键（realfold_bench_p32.py fp_hashes 的前五项），每个都必须是非空字符串
REQUIRED_SUMMARY_HASHES: tuple[str, ...] = ("rows", "pred", "alt", "diag", "params")
# pkl 指纹文件必需的七元载荷（realfold_bench_p32.py fingerprint(fp) 的元组）：样本行 / 测试预测 / 并行检查点预测 / 训练诊断 / 权重张量字节 / 挤空概率 / 并行检查点挤空概率
PKL_ITEMS: tuple[str, ...] = ("rows", "pred", "alt", "diag", "params", "sq", "sq_alt")
PKL_REQUIRES_PROBABILITY: dict[str, bool] = {"p32_mlp_asym_ls": True, "p32_tcn_ca": False}  # tcn_ca 不产出挤空概率（required_cache_arrays 为空）


def _arr(a: Any) -> tuple[str, tuple[int, ...], bytes]:
    x = np.ascontiguousarray(a)
    return x.dtype.str, x.shape, x.tobytes()


def _diff(a: Any, b: Any, path: str = "") -> list[str]:
    """两份指纹的逐字段差异（ndarray 按字节；float 按位，NaN == NaN）。"""
    out: list[str] = []
    if type(a) is not type(b):
        return [f"{path}: type {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            out += [f"{path}.{key}: missing on one side"] if key not in a or key not in b else _diff(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: len {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                out += _diff(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        if _arr(a) != _arr(b):
            out.append(f"{path}: ndarray bytes differ")
    elif isinstance(a, float):
        if a != b and not (np.isnan(a) and np.isnan(b)):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def positive_seconds(value: Any) -> float | None:
    """有限正数才是有效耗时（``None / NaN / inf / <= 0 / bool / 非数值`` 一律 ``None``）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
        return None
    return float(value)


def summary_hash_problems(hb: Any, hc: Any, what: str) -> list[str]:
    """两侧汇总指纹的完整性：必需键齐全、每个都是非空字符串；返回问题清单（不含「两侧是否相同」）。"""
    problems: list[str] = []
    for side, block in (("模式 B", hb), ("模式 C", hc)):
        block = block if isinstance(block, dict) else {}
        missing = [key for key in REQUIRED_SUMMARY_HASHES if key not in block]
        blank = [key for key in REQUIRED_SUMMARY_HASHES if key in block and not (isinstance(block[key], str) and block[key].strip())]
        if missing:
            problems.append(f"{what} {side} 的汇总指纹缺必需键 {missing}")
        if blank:
            problems.append(f"{what} {side} 的汇总指纹键不是非空字符串 {blank}")
    return problems


def pkl_problems(payload: Any, model: str, side: str) -> list[str]:
    """pkl 指纹载荷的完整性：恰是 :data:`PKL_ITEMS` 七元，``rows`` 非空、``pred`` / ``alt`` 与之同形，``diag`` / ``params`` 非空字典，
    需要挤空概率的模型 ``sq`` / ``sq_alt`` 是同形数组。空字典 / 空元组 / 两侧同缺都算残缺。"""
    what = f"{model} {side} 的 pkl 指纹"
    if not isinstance(payload, (tuple, list)):
        return [f"{what}不是七元指纹元组（得到 {type(payload).__name__}）"]
    if len(payload) != len(PKL_ITEMS):
        return [f"{what}长度 {len(payload)} ≠ {len(PKL_ITEMS)}（缺 {list(PKL_ITEMS[len(payload):]) if len(payload) < len(PKL_ITEMS) else '多出的项'}）"]
    rows, pred, alt, diag, params, sq, sq_alt = payload
    problems: list[str] = []
    if not (isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.size > 0):
        return [f"{what}的 rows 不是非空一维数组（{type(rows).__name__}）"]
    for name, item in (("pred", pred), ("alt", alt)):
        if not (isinstance(item, np.ndarray) and item.shape == rows.shape):
            problems.append(f"{what}的 {name} 不是与测试段同形的数组")
    for name, item in (("diag", diag), ("params", params)):
        if not (isinstance(item, dict) and item):
            problems.append(f"{what}的 {name} 不是非空字典（{type(item).__name__}{'' if isinstance(item, dict) else ''}，{len(item) if hasattr(item, '__len__') else '-'} 项）")
    for name, item in (("sq", sq), ("sq_alt", sq_alt)):
        if item is None:
            if PKL_REQUIRES_PROBABILITY[model]:
                problems.append(f"{what}的 {name} 缺失（{model} 必须产出挤空概率）")
        elif not (isinstance(item, np.ndarray) and item.shape == rows.shape):
            problems.append(f"{what}的 {name} 不是与测试段同形的数组")
    return problems


def build(bench: Path, root: Path) -> dict[str, Any]:
    parity = []
    for model in MODELS:
      for tag_b, tag_c, path_label in PARITY_TAGS[model]:
        c_path = bench / f"summary_{model}_C_{tag_c}.json"  # 对账两遍的 tag（realfold_bench_p32.py --tag）
        b_path = bench / f"summary_{model}_B_{tag_b}.json"
        sb = json.loads(b_path.read_text(encoding="utf-8")) if b_path.is_file() else {}
        sc = json.loads(c_path.read_text(encoding="utf-8")) if c_path.is_file() else {}
        if not sb or not sc:
            parity.append({"model": model, "path": path_label, "fold": PARITY_FOLD, "seed": PARITY_SEED, "epochs": PARITY_EPOCHS, "verdict": "MISSING", "summary_hash_identical": False,
                           "summary_hash_fields": [], "summary_hash_differences": [], "pkl_compared": False, "pkl_n_differences": None, "pkl_differences": None,
                           "mode_b_seconds": None, "mode_c_seconds": None, "problems": [f"bench 里没有 tag {tag_b} / {tag_c} 的两份汇总"],
                           "pkl_note": f"bench 里没有 tag {tag_b} / {tag_c} 的两份汇总"})
            continue
        # 1) 两份 bench 汇总里的指纹（样本行 / 测试预测 / 并行检查点预测 / 梯度诊断 / 参数量的 SHA-256）
        hb, hc = (sb.get("hashes") or {}).get(str(PARITY_SEED), {}).get(str(PARITY_FOLD)) or {}, (sc.get("hashes") or {}).get(str(PARITY_SEED), {}).get(str(PARITY_FOLD)) or {}
        hash_diffs = [key for key in sorted(set(hb) | set(hc)) if hb.get(key) != hc.get(key)]
        problems = summary_hash_problems(hb, hc, f"{model}（{path_label}）")
        # 2) 逐字段字节比较（pkl 指纹：另含权重 state_dict 与挤空概率）；pkl 文件名带 tag，另须 tag_map 登记为带标记的对账运行产出
        sec_b = positive_seconds((sb.get("fold_seconds", {}).get(str(PARITY_SEED), {}) or {}).get(str(PARITY_FOLD)))
        sec_c = positive_seconds((sc.get("fold_seconds", {}).get(str(PARITY_SEED), {}) or {}).get(str(PARITY_FOLD)))
        for side, seconds in (("模式 B", sec_b), ("模式 C", sec_c)):
            if seconds is None:
                problems.append(f"{model}（{path_label}） {side} 的耗时不是有限正数")
        pkl_b, pkl_c = (bench / f"fp_{model}_{mode}_{tag}_{PARITY_SEED}_fold{PARITY_FOLD}.pkl" for mode, tag in (("B", tag_b), ("C", tag_c)))  # 文件名带 tag
        tag_map_path = bench / "tag_map.json"
        tag_map = json.loads(tag_map_path.read_text(encoding="utf-8")) if tag_map_path.is_file() else {}
        usable = pkl_b.is_file() and pkl_c.is_file() and all(tag_map.get(p.name, {}).get("parity") for p in (pkl_b, pkl_c))  # 两份 pkl 都由带标记的对账运行产出
        fields, diffs, incomplete = [], [], False
        if usable:
            with open(pkl_b, "rb") as handle:
                fb = pickle.load(handle)
            with open(pkl_c, "rb") as handle:
                fc = pickle.load(handle)
            incomplete = bool(pkl_problems(fb, model, "模式 B") or pkl_problems(fc, model, "模式 C"))
            problems += pkl_problems(fb, model, "模式 B") + pkl_problems(fc, model, "模式 C")
            fields = list(PKL_ITEMS) if not incomplete else sorted({str(item) for item in fb} if isinstance(fb, dict) else [])
            diffs = _diff(fb, fc)
        else:
            problems.append(f"{model}（{path_label}）的 pkl 指纹没有做字节比较（文件缺或未登记为对账产物）")
        verdict = ("PKL_NOT_COMPARED" if not usable else "INCOMPLETE" if problems else "DIFFERENT" if hash_diffs or diffs else "ALL IDENTICAL")
        parity.append({
            "model": model, "path": path_label, "fold": PARITY_FOLD, "seed": PARITY_SEED, "epochs": PARITY_EPOCHS, "mode_b_seconds": sec_b, "mode_c_seconds": sec_c,
            "mode_b_env": "TRADING_FAST_FIT=0", "mode_c_env": "TRADING_FAST_FIT=1",
            "summary_hash_fields": sorted(hb), "summary_hash_differences": hash_diffs, "summary_hash_identical": bool(hb) and not hash_diffs and not summary_hash_problems(hb, hc, ""),
            "pkl_fields": fields, "pkl_n_differences": len(diffs) if usable else None, "pkl_differences": diffs[:20] if usable else None,
            "pkl_note": None if usable else "pkl 指纹文件名不带 tag、无法确认两份都是这次对账的产物（后来的计时探针会覆盖同名文件）；权重 / 挤空概率的字节比较待带 tag 的重跑，先只按汇总指纹判定",
            # 修订 01 Part B P0-2 → 二次返工 V2-P0-3：只有 pkl 字节比较真做了、两侧汇总指纹与 pkl 载荷都齐全且无差异才是 ALL IDENTICAL；
            # 残缺（INCOMPLETE）/ 没比（PKL_NOT_COMPARED）/ 汇总缺（MISSING）/ 有差异（DIFFERENT）各有自己的判定
            "verdict": verdict,
            "pkl_compared": usable,
            "peak_gpu_mb_b": sb.get("peak_gpu_mb_max"), "peak_gpu_mb_c": sc.get("peak_gpu_mb_max"),
            "problems": problems,
        })
    gate_path = next(iter(sorted(bench.glob("summary_*_tcn_warmup.json"))), None)
    branch_b = next(iter(sorted(bench.glob("summary_*_tcn_B1.json"))), None)
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path else {}
    # 修订 01 Part B P0-2：计时门的种子完整性——每个登记种子 × 每个登记折都必须有有限的正秒数，缺一个计时门就不成立（缺的种子 / 折不参与均值，也不崩）
    def _seconds(seed: int, fold: int) -> float | None:
        return positive_seconds((gate.get("fold_seconds", {}).get(str(seed)) or {}).get(str(fold)))

    timing_complete = bool(gate) and all(_seconds(seed, fold) is not None for seed in GATE_SEEDS for fold in GATE_FOLDS)
    per_fold = {fold: float(np.mean([_seconds(seed, fold) for seed in GATE_SEEDS])) for fold in GATE_FOLDS} if timing_complete else {}
    weighted = sum(GATE_WEIGHTS[f] * per_fold[f] for f in GATE_FOLDS) if timing_complete else None
    t_proj = 189 * weighted * (AVG_EPOCHS / 2) / 3 / 3600 if weighted else None
    single = json.loads(branch_b.read_text(encoding="utf-8")) if branch_b else {}
    timing = {
        "config": "tcn_ca，6 相位 trade_phases [0, 4, 8, 12, 16, 20]，TRADING_FAST_FIT=1，机器空闲，3 个进程各跑折 0 / 10 / 20 × 种子 42 / 1042 / 2042 × 2 轮",
        "seeds": list(GATE_SEEDS), "folds": list(GATE_FOLDS), "epochs": 2, "n_procs": gate.get("n_procs"), "fold_seconds": {str(f): round(v, 1) for f, v in per_fold.items()},
        "fold_weights": {str(k): v for k, v in GATE_WEIGHTS.items()}, "avg_epochs": AVG_EPOCHS, "weighted_two_epoch_seconds": weighted, "t_proj_6ph_hours": t_proj,
        "branch_a_max_hours": BRANCH_A_MAX_HOURS, "branch": "Branch B（trade_phases: [0]）" if (t_proj or 0) > BRANCH_A_MAX_HOURS else "Branch A", "seeds_complete": timing_complete,
        "peak_gpu_mb_max": gate.get("peak_gpu_mb_max"), "gpu_note": "3 进程 6 相位时显存 5,810 / 6,144 MiB、GPU 利用率 72%（nvidia-smi 2026-12-30 03:22），单进程单折对照折 10 每 2 轮 40.4 秒",
        "branch_b_single_process_fold10_two_epoch_seconds": positive_seconds((single.get("fold_seconds", {}).get("42", {}) or {}).get("10")),
        "branch_b_peak_gpu_mb": single.get("peak_gpu_mb_max"),
    }
    formal: dict[str, Any] = {}
    for run in (cp.ce.P32_ASYM_RUN, cp.ce.P32_TCN_RUN):
        path = root / "reports" / "indep_ai" / run / "summary.json"
        if path.is_file():
            summary = json.loads(path.read_text(encoding="utf-8"))
            formal[run] = {"elapsed_sec": summary.get("elapsed_sec"), "workers": summary.get("workers"), "trade_phases": ((summary.get("model") or {}).get("trade_phases") or {}).get("hours"),
                           "created_at": summary.get("created_at")}
    return {"rule": "K32-7（docs/PHASE32_REGISTER.md）：两次逐位对账 ALL IDENTICAL 才放行；计时门按早 / 中 / 晚折权重与平均 14 轮推算 T_proj_6ph，≤ 6.5h 走 Branch A", "parity": parity,
            "required_summary_hash_keys": list(REQUIRED_SUMMARY_HASHES), "required_pkl_items": list(PKL_ITEMS),
            "timing_gate": timing, "formal": formal}


def record_problems(record: Mapping[str, Any]) -> list[str]:
    """正式记录的全部放行条件（二次返工 V2-P0-3 fail-closed）：每一对对账都是 ``ALL IDENTICAL`` 且 pkl 字节比较真做了、两侧耗时都是有限正数、
    计时门种子齐全且字段齐全。返回问题清单，空 = 可以落盘。"""
    problems: list[str] = []
    if not record.get("parity"):
        problems.append("parity 为空")
    for item in record.get("parity", []):
        if item.get("verdict") != "ALL IDENTICAL":
            problems.append(f"{item.get('model')}（{item.get('path')}）: verdict={item.get('verdict')!r}" + (f"，{'; '.join(item.get('problems') or [])}" if item.get("problems") else ""))
        if item.get("verdict") == "ALL IDENTICAL" and item.get("pkl_compared") is not True:
            problems.append(f"{item.get('model')}: 判了 ALL IDENTICAL 但 pkl_compared != True")
        for key in ("summary_hash_differences", "pkl_n_differences", "mode_b_seconds", "mode_c_seconds"):
            if key not in item:
                problems.append(f"{item.get('model')}: 缺字段 {key}")
        for key in ("mode_b_seconds", "mode_c_seconds"):
            if positive_seconds(item.get(key)) is None:
                problems.append(f"{item.get('model')}: {key}={item.get(key)!r} 不是有限正数")
    timing = record.get("timing_gate") or {}
    if timing.get("t_proj_6ph_hours") is None or not timing.get("branch"):
        problems.append("计时门字段缺失")
    if timing.get("seeds_complete") is not True:
        problems.append(f"计时门种子 / 折不全（{timing.get('seeds')} × {timing.get('folds')}）")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", type=Path, required=True, help="realfold_bench_p32.py 的产物目录")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    out = args.root / OUT_PATH
    try:
        record = build(args.bench, args.root)
    except (OSError, ValueError, KeyError, TypeError, pickle.UnpicklingError) as error:  # bench 产物不成器：同样 FAIL-CLOSED，不落盘
        print(f"FAIL-CLOSED: bench 产物读不出（{type(error).__name__}: {error}）；上一版正式记录原样保留")
        return 1
    problems = record_problems(record)  # 全部校验完成后再决定输出与落盘
    if problems:  # 不合格：先报 FAIL-CLOSED，不打印任何成功字样、不落盘（上一版正式记录原样保留）
        print("FAIL-CLOSED: " + "; ".join(problems))
        return 1
    for item in record["parity"]:
        print(f"  {item['model']}（{item['path']}）: {item['verdict']}（汇总指纹差异 {len(item['summary_hash_differences'])} 项、pkl 字节比较 {'已做' if item['pkl_compared'] else '未做'}；B {item['mode_b_seconds']:.1f} 秒 / C {item['mode_c_seconds']:.1f} 秒）")
    t_proj = record["timing_gate"]["t_proj_6ph_hours"]
    print("  T_proj_6ph = " + ("—" if t_proj is None else f"{t_proj:.2f}h") + f" → {record['timing_gate']['branch']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.writing")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, out)  # 原子替换：不留半截记录
    print(out.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
