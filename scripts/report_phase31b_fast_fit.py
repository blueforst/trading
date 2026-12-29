"""Phase 31B 工程线报告：基准表 / 剖析热点 / A-B-C 消融（由 reports/indep_ai/phase31b_fast_fit/raw/ 下入库的基准 JSON 机械汇总）。

用法：``uv run python scripts/report_phase31b_fast_fit.py``。输入全部是只读的：真实折基准的 summary / result JSON（三个候选版本与最终四对配对计时）、
指纹对账记录 ``fingerprint_checks.json``、cProfile 顶层清单 ``profile_top.json``。加权口径按 docs/PHASE31B_REGISTER.md 第 1 节
（早 / 中 / 晚三段权重从入库 ``reports/indep_ai/p30_*/summary.json`` 的逐折耗时重算，取未舍入值）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "indep_ai" / "phase31b_fast_fit"
RAW = OUT / "raw"
MODELS = ("p30_mlp_adapt", "p30_mlp_film_ctx")
MODEL_LABEL = {"p30_mlp_adapt": "`p30_mlp_adapt`（MLP）", "p30_mlp_film_ctx": "`p30_mlp_film_ctx`（FiLM）"}
FOLDS = (0, 10, 20)
FOLD_LABEL = {0: "早（折 0）", 10: "中（折 10）", 20: "晚（折 20）"}
CANDIDATES = (("C0", "base1", "补丁原样（`2656747`）"), ("C1", "c1", "+ 订单复核二分提前退出 / `_worst_case` 内联 / 训练尾部跳过（`fa1db1b`）"),
              ("C2", "c2", "+ 辅助标签复用 / 训练内稀疏账本 / `vol_scale` 尾部（本提交）"))
FINGERPRINT_DEF = ("测试行索引、样本外预测、并行选轮预测、训练诊断（去掉耗时 / 峰值内存）与每个权重的张量字节（`scripts/benchmark_fast_fit.fingerprint`）；"
                   "折 0 / 10 / 20 × 种子 42 / 1042 / 2042 × 两模型 = 36 项逐字节")


def weights(model: str) -> tuple[float, float, float]:
    s = json.loads((ROOT / "reports" / "indep_ai" / model / "summary.json").read_text(encoding="utf-8"))
    per_fold: dict[int, list[float]] = {}
    for run in s["runs"].values():
        for members in run["training"]["members"].values():
            for m in members:
                per_fold.setdefault(int(m["fold"]), []).append(float(m["seconds"]))
    totals = [sum(per_fold[k]) for k in sorted(per_fold)]
    whole = sum(totals)
    return sum(totals[0:7]) / whole, sum(totals[7:14]) / whole, sum(totals[14:21]) / whole


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def per_seed_seconds(summary: dict[str, Any]) -> dict[int, float]:
    """每个折的平均单进程耗时（三进程同时跑，各进程各自计时）。"""
    folds = sorted(int(k) for k in next(iter(summary["fold_seconds"].values())))
    return {f: float(np.mean([float(v[str(f)]) for v in summary["fold_seconds"].values()])) for f in folds}


def summary_path(folder: str, model: str, mode: str, tag: str) -> Path:
    return RAW / folder / f"summary_{model}_{mode}_{tag}.json"


def weighted(w: tuple[float, float, float], r0: float, r10: float, r20: float) -> float:
    return w[0] * r0 + w[1] * r10 + w[2] * r20


def build_benchmark() -> dict[str, Any]:
    checks = load(RAW / "fingerprint_checks.json")
    out: dict[str, Any] = {"protocol": {
        "control": "A = 对照树 a8e96d6（阶段三十收工、无补丁）；B = 分支 + TRADING_FAST_FIT=0（逐小时路径）；C = 分支 + TRADING_FAST_FIT=1（冻结候选）",
        "benchmark": "真实开发面板折 0 / 10 / 20，种子 42 / 1042 / 2042 各一个 spawn 子进程（三进程共同起跑，torch_threads = 8），各 2 轮；"
                     "主计时 = 最后一进程完成验证 / 预测 / CUDA 同步（wall = max t1 − max t0）；每折耗时 = 各进程该折拟合计时",
        "final": "每个模型先各跑一次预热（A、C），再 4 对配对（奇数对 A 先、偶数对 C 先），同一次只有一条路径在跑，两模型串行",
        "weights": {m: {"early": weights(m)[0], "mid": weights(m)[1], "late": weights(m)[2]} for m in MODELS},
        "fingerprint": FINGERPRINT_DEF,
    }, "fingerprint_checks": checks["checks"], "fingerprint_tool": checks["tool"], "candidates": {}, "final": {}}
    out["protocol"]["fingerprint"] = checks["definition"]
    for model in MODELS:
        w = weights(model)
        a = per_seed_seconds(load(summary_path("base1", model, "A", f"{model}_A")))
        rows = []
        for key, folder, _ in CANDIDATES:
            tag = f"{model}_C" if key != "C0" else f"{model}_C"
            c_summary = load(summary_path(folder, model, "C", tag))
            c = per_seed_seconds(c_summary)
            r = {f: c[f] / a[f] for f in FOLDS}
            rows.append({"candidate": key, "a_per_seed": a, "c_per_seed": c, "ratio": {f: r[f] for f in FOLDS},
                         "weighted_ratio_excl_fold0_cold": weighted(w, r[0], r[10], r[20]),
                         "peak_gpu_mb_max_c": c_summary.get("peak_gpu_mb_max")})
        out["candidates"][model] = rows
        pairs, warm = [], {}
        for mode in ("A", "C"):
            ws = load(summary_path("final", model, mode, "warm"))
            warm[mode] = {"per_seed": per_seed_seconds(ws), "wall": ws["wall_seconds"], "peak_gpu_mb_max": ws.get("peak_gpu_mb_max")}
        for k in range(1, 5):
            sa, sc = load(summary_path("final", model, "A", f"pair{k}")), load(summary_path("final", model, "C", f"pair{k}"))
            fa, fc = per_seed_seconds(sa), per_seed_seconds(sc)
            r = {f: fc[f] / fa[f] for f in FOLDS}
            pairs.append({"pair": k, "order": "A 先" if k % 2 else "C 先", "a_per_seed": fa, "c_per_seed": fc, "ratio": {f: r[f] for f in FOLDS},
                          "weighted_ratio": weighted(w, r[0], r[10], r[20]), "speedup": 1.0 / weighted(w, r[0], r[10], r[20]),
                          "wall_a": sa["wall_seconds"], "wall_c": sc["wall_seconds"],
                          "peak_gpu_mb_max_a": sa.get("peak_gpu_mb_max"), "peak_gpu_mb_max_c": sc.get("peak_gpu_mb_max")})
        med = lambda key, pairs=pairs: float(np.median([p[key] for p in pairs]))  # noqa: E731
        med_fold = {f: float(np.median([p["ratio"][f] for p in pairs])) for f in FOLDS}
        gates = {
            "pass_1_25": med("speedup") >= 1.25, "challenge_1_50": med("speedup") >= 1.50,
            "long_folds_improved": sum(1 for p in pairs if p["ratio"][20] < 1.0) >= 3,
            "no_fold_worse_than_5pct": all(v <= 1.05 for v in med_fold.values()),
            "gpu_within_110pct": all((p["peak_gpu_mb_max_c"] or 0.0) <= 1.1 * (p["peak_gpu_mb_max_a"] or 1e-9) for p in pairs),
        }
        gates["all_pass"] = all(gates.values())
        out["final"][model] = {"warmup": warm, "pairs": pairs, "median_speedup": med("speedup"), "speedups": [p["speedup"] for p in pairs],
                               "median_fold_ratio": med_fold, "median_wall_a": med("wall_a"), "median_wall_c": med("wall_c"), "gates": gates}
    return out


def render_benchmark(d: dict[str, Any]) -> str:
    L = ["# Phase 31B · 工程线基准表：训练内快速路径的真实折计时与逐位对账", "",
         f"- 对照：{d['protocol']['control']}。", f"- 基准：{d['protocol']['benchmark']}。", f"- 最终配对：{d['protocol']['final']}。",
         "- 加权耗时比 = 早 / 中 / 晚三段权重 × 该折 C 耗时 ÷ A 耗时，提速 = 1 / 加权耗时比（权重按登记第 1 节从入库逐折耗时重算，未舍入）。", "",
         "## 1. 最终四对配对计时（预热之后）", "",
         "| 模型 | 对 | 次序 | 折 0 A / C（s） | 折 10 A / C（s） | 折 20 A / C（s） | 耗时比 折 0 / 10 / 20 | 加权提速 | wall A / C（s） | 峰值显存 A / C（MB） |",
         "|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        f = d["final"][model]
        for p in f["pairs"]:
            L.append(f"| {MODEL_LABEL[model]} | {p['pair']} | {p['order']} | {p['a_per_seed'][0]:.1f} / {p['c_per_seed'][0]:.1f} | {p['a_per_seed'][10]:.1f} / {p['c_per_seed'][10]:.1f} | "
                     f"{p['a_per_seed'][20]:.1f} / {p['c_per_seed'][20]:.1f} | {p['ratio'][0]:.3f} / {p['ratio'][10]:.3f} / {p['ratio'][20]:.3f} | **{p['speedup']:.3f}×** | "
                     f"{p['wall_a']:.0f} / {p['wall_c']:.0f} | {p['peak_gpu_mb_max_a']:.0f} / {p['peak_gpu_mb_max_c']:.0f} |")
    L += ["", "## 2. 判定（4 对中位数）", "", "| 模型 | 预热 A / C 折 0 / 10 / 20（s） | 加权提速 4 对 | 中位提速 | 折耗时比中位 0 / 10 / 20 | 达标 ≥ 1.25× | 挑战 ≥ 1.50× | 长折均改善 | 无折增幅 > 5% | 显存 ≤ 110% | 全部 |", "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    yn = lambda b: "是" if b else "否"  # noqa: E731
    for model in MODELS:
        f = d["final"][model]
        wa, wc = f["warmup"]["A"]["per_seed"], f["warmup"]["C"]["per_seed"]
        g = f["gates"]
        L.append(f"| {MODEL_LABEL[model]} | {wa[0]:.1f} / {wc[0]:.1f}；{wa[10]:.1f} / {wc[10]:.1f}；{wa[20]:.1f} / {wc[20]:.1f} | "
                 f"{' / '.join(f'{s:.3f}' for s in f['speedups'])} | **{f['median_speedup']:.3f}×** | {f['median_fold_ratio'][0]:.3f} / {f['median_fold_ratio'][10]:.3f} / {f['median_fold_ratio'][20]:.3f} | "
                 f"{yn(g['pass_1_25'])} | {yn(g['challenge_1_50'])} | {yn(g['long_folds_improved'])} | {yn(g['no_fold_worse_than_5pct'])} | {yn(g['gpu_within_110pct'])} | {yn(g['all_pass'])} |")
    L += ["", "## 3. 候选版本递进（同一基准，折 10 / 20 的单进程耗时比；折 0 的 A 首跑含 CUDA 冷启动，不计）", "",
          "| 模型 | 候选 | 折 0 A / C（s） | 折 10 A / C（s） | 折 20 A / C（s） | 耗时比 折 10 / 20 |", "|:---|:---|---:|---:|---:|---:|"]
    for model in MODELS:
        for row in d["candidates"][model]:
            label = dict((k, t) for k, _, t in CANDIDATES)[row["candidate"]]
            a, c = row["a_per_seed"], row["c_per_seed"]
            L.append(f"| {MODEL_LABEL[model]} | {row['candidate']}：{label} | {a[0]:.1f} / {c[0]:.1f} | {a[10]:.1f} / {c[10]:.1f} | {a[20]:.1f} / {c[20]:.1f} | {row['ratio'][10]:.3f} / {row['ratio'][20]:.3f} |")
    L += ["", "## 4. 正确性核验清单（逐位对账）", "", f"- 指纹 = {FINGERPRINT_DEF}。", "",
          "| 候选 | 模型 | 对照 | 项数 | 结果 |", "|:---|:---|:---|---:|:---|"]
    for c in d["fingerprint_checks"]:
        L.append(f"| {c['candidate']} | {MODEL_LABEL.get(c['model'], c['model'])} | {c['against']} | {c['n']} | {c['result']} |")
    L += ["", "- 合成面板对账（`tests/test_fast_fit_replay.py`）：跨缺线 / 换月 / 顺延成交 / 缺线强平 / 块首 / 续跑 / 未来数据扰动 / 缓存指纹隔离 / 成本感知交易项的值与梯度，"
          "快速路径与逐小时路径逐字段相同（稀疏账本在事件小时逐位相同、非事件小时两边流量恰为 0）。", ""]
    return "\n".join(L) + "\n"


def build_profile() -> dict[str, Any]:
    top = load(RAW / "profile_top.json")
    return {"note": "cProfile（折 10 / 折 20、种子 42、1 轮，带剖析开销，只看占比）；share = tottime / 总剖析时间，selected 里 = cumtime / 总剖析时间", "profiles": top}


def render_profile(d: dict[str, Any]) -> str:
    L = ["# Phase 31B · 剖析热点占比（修订 2：逐小时循环的尾部到底有多贵）", "", f"- {d['note']}。", ""]
    labels = list(d["profiles"])
    L += ["## 1. 关键函数的累计占比", "", "| 函数 | " + " | ".join(labels) + " |", "|:---|" + "---:|" * len(labels)]
    names = ["run_backtest", "_phase10_decision", "_review_orders_conservative", "_worst_case", "chunk_cost", "forward_aux_labels", "run_backward", "from_rows", "_train_events", "_restore_flat_marks", "vol_scale"]
    for name in names:
        cells = []
        for label in labels:
            s = d["profiles"][label]["selected"].get(name)
            cells.append(f"{s['share']:.1%}（{s['cumtime']:.2f}s，{s['ncalls']:,} 次）" if s else "—")
        L.append(f"| `{name}` | " + " | ".join(cells) + " |")
    L += ["", "## 2. 自身耗时前 15（每个剖析各取前 15）", ""]
    for label in labels:
        p = d["profiles"][label]
        L += [f"### {label}（总剖析时间 {p['total_tt']:.2f}s，{p['n_calls']:,} 次调用）", "", "| # | 函数 | 文件:行 | 调用次数 | 自身耗时（s） | 占比 | 累计（s） |", "|---:|:---|:---|---:|---:|---:|---:|"]
        for r in p["top"][:15]:
            L.append(f"| {r['rank']} | `{r['name']}` | {r['file']}:{r['line']} | {r['ncalls']:,} | {r['tottime']:.2f} | {r['share']:.1%} | {r['cumtime']:.2f} |")
        L.append("")
    return "\n".join(L) + "\n"


def build_ablation() -> dict[str, Any]:
    out: dict[str, Any] = {"columns": {
        "A": "对照树 a8e96d6（逐小时路径，无补丁）", "B": "分支代码 + TRADING_FAST_FIT=0（逐小时路径；只含与开关无关的改动：订单复核二分提前退出 / 内联、辅助标签复用、vol_scale 尾部）",
        "C": "分支代码 + TRADING_FAST_FIT=1（冻结候选：A/B 之上的训练内快速路径——空仓合约跳过盯市、训练尾部跳过、稀疏账本）"}, "rows": {}}
    for model in MODELS:
        runs_a = [per_seed_seconds(load(summary_path("final", model, "A", f"pair{k}"))) for k in range(1, 5)] + [per_seed_seconds(load(summary_path("final", model, "A", "warm")))]
        a = {f: float(np.median([r[f] for r in runs_a])) for f in FOLDS}  # 预热之后的 A（最终配对计时的 5 次运行取中位）
        b = per_seed_seconds(load(summary_path("c2", model, "B", "adaptB" if model == "p30_mlp_adapt" else "filmB")))
        c = per_seed_seconds(load(summary_path("final", model, "C", "warm")))
        w = weights(model)
        out["rows"][model] = {"A": a, "B": b, "C": c, "ratio_B": {f: b[f] / a[f] for f in FOLDS}, "ratio_C": {f: c[f] / a[f] for f in FOLDS},
                               "speedup_B_weighted": 1.0 / weighted(w, b[0] / a[0], b[10] / a[10], b[20] / a[20]),
                               "speedup_C_weighted": 1.0 / weighted(w, c[0] / a[0], c[10] / a[10], c[20] / a[20])}
    return out


def render_ablation(d: dict[str, Any]) -> str:
    L = ["# Phase 31B · A / B / C 三列消融：提速来自哪里", "", f"- A = {d['columns']['A']}。", f"- B = {d['columns']['B']}（种子 42 单进程）。", f"- C = {d['columns']['C']}（三进程各折平均）。", "",
         "| 模型 | 折 | A（s） | B（s） | C（s） | B / A | C / A | 训练内快速路径的份额 (B − C) ÷ (A − C) |", "|:---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        r = d["rows"][model]
        for f in FOLDS:
            share = (r["B"][f] - r["C"][f]) / (r["A"][f] - r["C"][f]) if r["A"][f] != r["C"][f] else None
            L.append(f"| {MODEL_LABEL[model]} | {FOLD_LABEL[f]} | {r['A'][f]:.1f} | {r['B'][f]:.1f} | {r['C'][f]:.1f} | {r['ratio_B'][f]:.3f} | {r['ratio_C'][f]:.3f} | {share:.0%} |" if share is not None else
                     f"| {MODEL_LABEL[model]} | {FOLD_LABEL[f]} | {r['A'][f]:.1f} | {r['B'][f]:.1f} | {r['C'][f]:.1f} | {r['ratio_B'][f]:.3f} | {r['ratio_C'][f]:.3f} | — |")
    L += ["", "- 注：最后一列 = (B − C) ÷ (A − C)，即与开关无关的改动之外、训练内快速路径（默认关闭的 `TRADING_FAST_FIT`）贡献的耗时下降份额；A 取最终配对计时预热之后 5 次运行的中位、C 取预热运行，B 是单次运行（种子 42）。"]
    L += ["", "| 模型 | 加权提速 A → B（与开关无关的改动） | 加权提速 A → C（冻结候选） |", "|:---|---:|---:|"]
    for model in MODELS:
        r = d["rows"][model]
        L.append(f"| {MODEL_LABEL[model]} | {r['speedup_B_weighted']:.3f}× | {r['speedup_C_weighted']:.3f}× |")
    L.append("")
    return "\n".join(L) + "\n"


def write(name: str, payload: dict[str, Any], text: str) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (OUT / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    bench = build_benchmark()
    write("benchmark", bench, render_benchmark(bench))
    prof = build_profile()
    write("profile", prof, render_profile(prof))
    abl = build_ablation()
    write("ablation", abl, render_ablation(abl))
    for model in MODELS:
        f = bench["final"][model]
        print(f"{model}: median speedup {f['median_speedup']:.4f}x  pairs {[round(s, 3) for s in f['speedups']]}  gates {f['gates']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
