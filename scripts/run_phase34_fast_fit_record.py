#!/usr/bin/env python
"""【独立 AI 线 · 阶段三十四 Track 2】K34-5 的前置门禁：``TRADING_FAST_FIT=0`` 对 ``=1`` 的逐位对账记录 → ``fast_fit_parity_p34.json``。

bench 产物由 ``E:/E_workspace/_scratch/p34/realfold_bench_p34.py``（阶段三十二 bench 的副本；折 10 / 种子 42 / 2 轮，模式 B = ``TRADING_FAST_FIT=0``、
模式 C = ``TRADING_FAST_FIT=1``；两对配置取自 ``docs/phase34_matrix.yaml`` 的 ``track2_orth_arch.fast_fit_parity_gate.pairs``：``p34_mlp_36d_res``（36d × cs_residual）
与 ``p34_mlp_36d_vorth``（36d × cs_vol_orth））落盘；本脚本只读它们：逐字段比较两份指纹（样本行 / 测试预测 / 并行检查点预测 / 训练诊断 / 权重字节），
记两边的耗时与配置文件 SHA-256。只描述、不改任何数值。两对都 ``ALL IDENTICAL`` 才放行正式 GPU 训练（fail-closed：残缺 / 没比 / 有差异各有自己的判定，
有问题先报 ``FAIL-CLOSED``、退出 1、不覆写上一版正式记录）。

用法：
    uv run python scripts/run_phase34_fast_fit_record.py --bench E:/E_workspace/_scratch/p34/bench
    uv run python scripts/run_phase34_fast_fit_record.py --bench ... --check   # 只核对、不落盘（GPU 训练前的放行检查）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.joint import compare_p34 as cp  # noqa: E402

OUT_PATH = cp.FAST_FIT_PARITY_PATH
MATRIX = "docs/phase34_matrix.yaml"
PARITY_SEED, PARITY_FOLD, PARITY_EPOCHS = 42, 10, 2
REQUIRED_SUMMARY_HASHES: tuple[str, ...] = ("rows", "pred", "alt", "diag", "params")  # 每个都必须是非空字符串（select_by_trade 打开 → alt 必有）
PKL_ITEMS: tuple[str, ...] = ("rows", "pred", "alt", "diag", "params", "sq", "sq_alt")  # bench 的七元指纹元组（MLP 多任务不产出挤空概率：sq / sq_alt 两侧都是 None）


def gate_pairs(root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """登记的两对（矩阵 ``fast_fit_parity_gate``）：``config`` = ``p34_`` + 矩阵的 ``name``。"""
    gate = yaml.safe_load((root / MATRIX).read_text(encoding="utf-8"))["track2_orth_arch"]["fast_fit_parity_gate"]
    if (int(gate["fold"]), int(gate["seed"]), int(gate["epochs"])) != (PARITY_FOLD, PARITY_SEED, PARITY_EPOCHS) or gate["required_verdict"] != "ALL IDENTICAL":
        raise ValueError(f"矩阵 fast_fit_parity_gate 的登记与本脚本不符：{gate}")
    return [{**pair, "config": f"p34_{pair['name']}"} for pair in gate["pairs"]]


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
    """pkl 指纹载荷的完整性：恰是 :data:`PKL_ITEMS` 七元，``rows`` 非空、``pred`` / ``alt`` 与之同形，``diag`` / ``params`` 非空字典；
    ``sq`` / ``sq_alt`` 对多任务 MLP 必须是 ``None``（挤空概率只在阶段三十二的 ``mlp_asym_ls`` 产出）。空字典 / 空元组 / 两侧同缺都算残缺。"""
    what = f"{model} {side} 的 pkl 指纹"
    if not isinstance(payload, (tuple, list)):
        return [f"{what}不是七元指纹元组（得到 {type(payload).__name__}）"]
    if len(payload) != len(PKL_ITEMS):
        return [f"{what}长度 {len(payload)} ≠ {len(PKL_ITEMS)}"]
    rows, pred, alt, diag, params, sq, sq_alt = payload
    problems: list[str] = []
    if not (isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.size > 0):
        return [f"{what}的 rows 不是非空一维数组（{type(rows).__name__}）"]
    for name, item in (("pred", pred), ("alt", alt)):
        if not (isinstance(item, np.ndarray) and item.shape == rows.shape):
            problems.append(f"{what}的 {name} 不是与测试段同形的数组")
    for name, item in (("diag", diag), ("params", params)):
        if not (isinstance(item, dict) and item):
            problems.append(f"{what}的 {name} 不是非空字典（{type(item).__name__}）")
    for name, item in (("sq", sq), ("sq_alt", sq_alt)):
        if item is not None:
            problems.append(f"{what}的 {name} 应为 None（多任务 MLP 不产出挤空概率）")
    return problems


def _git_head(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=False).stdout.strip()

    head = run("rev-parse", "HEAD")
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"head": head or None, "dirty_tracked": dirty}


def build(bench: Path, root: Path = REPO_ROOT) -> dict[str, Any]:
    pairs = []
    for pair in gate_pairs(root):
        config, name = pair["config"], pair["name"]
        tag_b = tag_c = name  # 两遍的 tag = 矩阵的 name（realfold_bench_p34.py --tag）
        b_path, c_path = bench / f"summary_{config}_B_{tag_b}.json", bench / f"summary_{config}_C_{tag_c}.json"
        sb = json.loads(b_path.read_text(encoding="utf-8")) if b_path.is_file() else {}
        sc = json.loads(c_path.read_text(encoding="utf-8")) if c_path.is_file() else {}
        item: dict[str, Any] = {"name": name, "config": config, "xsec_struct_features": bool(pair["xsec_struct_features"]), "label_mode": pair["label_mode"],
                                "fold": PARITY_FOLD, "seed": PARITY_SEED, "epochs": PARITY_EPOCHS, "mode_b_env": "TRADING_FAST_FIT=0", "mode_c_env": "TRADING_FAST_FIT=1",
                                "config_sha256": hashlib.sha256((root / "configs" / "indep_ai" / f"{config}.yaml").read_bytes()).hexdigest()}
        if not sb or not sc:
            item.update({"verdict": "MISSING", "summary_hash_identical": False, "summary_hash_fields": [], "summary_hash_differences": [], "pkl_compared": False,
                         "pkl_n_differences": None, "pkl_differences": None, "mode_b_seconds": None, "mode_c_seconds": None,
                         "problems": [f"bench 里没有 tag {tag_b} / {tag_c} 的两份汇总"]})
            pairs.append(item)
            continue
        # 0) 两份 bench 汇总的登记必须就是这一对：模型 / 模式 / 种子 / 折 / 轮数
        problems: list[str] = []
        for side, summary, mode in (("模式 B", sb, "B"), ("模式 C", sc, "C")):
            if summary.get("model") != config or summary.get("mode") != mode or summary.get("epochs") != PARITY_EPOCHS \
                    or summary.get("seeds") != [PARITY_SEED] or summary.get("folds") != [PARITY_FOLD]:
                problems.append(f"{name} {side} 的 bench 汇总不是 {config} 模式 {mode} / 种子 {PARITY_SEED} / 折 {PARITY_FOLD} / {PARITY_EPOCHS} 轮")
        # 1) 两份 bench 汇总里的指纹（样本行 / 测试预测 / 并行检查点预测 / 训练诊断 / 权重字节 的 SHA-256）
        hb = (sb.get("hashes") or {}).get(str(PARITY_SEED), {}).get(str(PARITY_FOLD)) or {}
        hc = (sc.get("hashes") or {}).get(str(PARITY_SEED), {}).get(str(PARITY_FOLD)) or {}
        hash_diffs = [key for key in sorted(set(hb) | set(hc)) if hb.get(key) != hc.get(key)]
        problems += summary_hash_problems(hb, hc, name)
        # 2) 逐字段字节比较（pkl 指纹）；pkl 文件名带 tag，另须 tag_map 登记为带标记的对账运行产出
        sec_b = positive_seconds((sb.get("fold_seconds", {}).get(str(PARITY_SEED), {}) or {}).get(str(PARITY_FOLD)))
        sec_c = positive_seconds((sc.get("fold_seconds", {}).get(str(PARITY_SEED), {}) or {}).get(str(PARITY_FOLD)))
        for side, seconds in (("模式 B", sec_b), ("模式 C", sec_c)):
            if seconds is None:
                problems.append(f"{name} {side} 的耗时不是有限正数")
        pkl_b, pkl_c = (bench / f"fp_{config}_{mode}_{tag}_{PARITY_SEED}_fold{PARITY_FOLD}.pkl" for mode, tag in (("B", tag_b), ("C", tag_c)))
        tag_map_path = bench / "tag_map.json"
        tag_map = json.loads(tag_map_path.read_text(encoding="utf-8")) if tag_map_path.is_file() else {}
        usable = pkl_b.is_file() and pkl_c.is_file() and all(tag_map.get(p.name, {}).get("parity") and tag_map.get(p.name, {}).get("model") == config for p in (pkl_b, pkl_c))
        fields, diffs = [], []
        if usable:
            with open(pkl_b, "rb") as handle:
                fb = pickle.load(handle)
            with open(pkl_c, "rb") as handle:
                fc = pickle.load(handle)
            problems += pkl_problems(fb, config, "模式 B") + pkl_problems(fc, config, "模式 C")
            fields = list(PKL_ITEMS)
            diffs = _diff(fb, fc)
        else:
            problems.append(f"{name} 的 pkl 指纹没有做字节比较（文件缺或未登记为这一场的对账产物）")
        verdict = "PKL_NOT_COMPARED" if not usable else "INCOMPLETE" if problems else "DIFFERENT" if hash_diffs or diffs else "ALL IDENTICAL"
        item.update({
            "mode_b_seconds": sec_b, "mode_c_seconds": sec_c, "summary_hash_fields": sorted(hb), "summary_hash_differences": hash_diffs,
            "summary_hash_identical": bool(hb) and not hash_diffs and not summary_hash_problems(hb, hc, ""), "pkl_fields": fields,
            "pkl_n_differences": len(diffs) if usable else None, "pkl_differences": diffs[:20] if usable else None, "pkl_compared": usable,
            "peak_gpu_mb_b": sb.get("peak_gpu_mb_max"), "peak_gpu_mb_c": sc.get("peak_gpu_mb_max"),
            "world_seconds_b": sb.get("world_seconds_max"), "world_seconds_c": sc.get("world_seconds_max"),
            "verdict": verdict, "problems": problems,
        })
        pairs.append(item)
    verdicts = [item["verdict"] for item in pairs]
    return {
        "rule": "K34-5（docs/PHASE34_REGISTER.md）：折 10 / 种子 42 / 2 轮，36d × cs_residual 与 36d × cs_vol_orth 各一对 TRADING_FAST_FIT=0 对 =1，两对都 ALL IDENTICAL 才启动正式 GPU 训练",
        "required_summary_hash_keys": list(REQUIRED_SUMMARY_HASHES), "required_pkl_items": list(PKL_ITEMS), "fold": PARITY_FOLD, "seed": PARITY_SEED, "epochs": PARITY_EPOCHS,
        "bench": bench.as_posix(), "code": _git_head(root), "pairs": pairs, "verdict": "ALL IDENTICAL" if verdicts and all(v == "ALL IDENTICAL" for v in verdicts) else "NOT PASSED",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def record_problems(record: Mapping[str, Any]) -> list[str]:
    """正式记录的全部放行条件（fail-closed）：登记的两对齐全、每一对都是 ``ALL IDENTICAL`` 且 pkl 字节比较真做了、两侧耗时都是有限正数，
    且记录来自**干净的工作树**（返工 P1-2：``code.dirty_tracked`` 必须恰为 False，没有记录 / 录自脏树一律不能落盘）。返回问题清单，空 = 可以落盘。"""
    problems: list[str] = []
    pairs = record.get("pairs") or []
    if len(pairs) != len(gate_pairs()):
        problems.append(f"对账对数 {len(pairs)} ≠ 登记的 {len(gate_pairs())}")
    if (record.get("code") or {}).get("dirty_tracked") is not False:
        problems.append(f"code.dirty_tracked={(record.get('code') or {}).get('dirty_tracked')!r}：正式记录必须录自干净的工作树（dirty_tracked == False）")
    for item in pairs:
        if item.get("verdict") != "ALL IDENTICAL":
            problems.append(f"{item.get('config')}: verdict={item.get('verdict')!r}" + (f"，{'; '.join(item.get('problems') or [])}" if item.get("problems") else ""))
        if item.get("verdict") == "ALL IDENTICAL" and item.get("pkl_compared") is not True:
            problems.append(f"{item.get('config')}: 判了 ALL IDENTICAL 但 pkl_compared != True")
        for key in ("summary_hash_differences", "pkl_n_differences", "mode_b_seconds", "mode_c_seconds", "config_sha256"):
            if key not in item:
                problems.append(f"{item.get('config')}: 缺字段 {key}")
        for key in ("mode_b_seconds", "mode_c_seconds"):
            if positive_seconds(item.get(key)) is None:
                problems.append(f"{item.get('config')}: {key}={item.get(key)!r} 不是有限正数")
        if not (isinstance(item.get("config_sha256"), str) and len(item["config_sha256"]) == 64):
            problems.append(f"{item.get('config')}: config_sha256 不是 SHA-256")
    if record.get("verdict") != "ALL IDENTICAL":
        problems.append(f"总判定 {record.get('verdict')!r} 不是 ALL IDENTICAL")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", type=Path, required=True, help="realfold_bench_p34.py 的产物目录")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--check", action="store_true", help="只核对、不落盘（GPU 训练前的放行检查）")
    args = parser.parse_args(argv)
    out = args.root / OUT_PATH
    try:
        record = build(args.bench, args.root)
    except (OSError, ValueError, KeyError, TypeError, pickle.UnpicklingError) as error:  # bench 产物不成器：同样 FAIL-CLOSED，不落盘
        print(f"FAIL-CLOSED: bench 产物读不出（{type(error).__name__}: {error}）；上一版正式记录原样保留")
        return 1
    problems = record_problems(record)  # 全部校验完成后再决定输出与落盘
    for item in record["pairs"]:
        print(f"  {item['config']}（{item['label_mode']}）: {item['verdict']}（汇总指纹差异 {len(item.get('summary_hash_differences') or [])} 项、"
              f"pkl 字节比较 {'已做' if item.get('pkl_compared') else '未做'}；B {item.get('mode_b_seconds') or 0:.1f} 秒 / C {item.get('mode_c_seconds') or 0:.1f} 秒）")
    if problems:  # 不合格：先报 FAIL-CLOSED，不打印任何成功字样、不落盘（上一版正式记录原样保留）
        print("FAIL-CLOSED: " + "; ".join(problems))
        return 1
    if args.check:
        print("PASS: 两对都是 ALL IDENTICAL（--check：不落盘）")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.writing")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, out)  # 原子替换：不留半截记录
    print(f"PASS: 两对都是 ALL IDENTICAL → {out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
