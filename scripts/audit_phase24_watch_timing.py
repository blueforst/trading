"""【独立 AI 线 · 阶段二十四 Track 0】训练内回放剥离 ``execution_watch`` 的真实数据耗时对比（只读诊断；docs/PHASE24_REGISTER.md 第 3.2 节与第 5 节第 4 条）。

Track 0 只改了 ``fit_predict_cost_aware`` 里两处训练内回放（时间块循环与 ``_validation_trade_terms``）：传进去的规则把只读的事后敞口观测
``trading.execution_watch`` 关掉，交易项的算式不读它（逐位等价由 ``tests/test_phase24_speedup.py`` 锁住）。本脚本在真实开发面板上量这件事的代价：
取 ``p24_mlp_cs_attn`` 配置的最后一折拟合段（历史最长的一折），按训练时同一套时间块（``chunk_days`` 天一块）逐块调用训练内回放用的同一个
``run_backtest(..., return_state=True)``（状态逐块接力），同一份固定的伪预测分别用观测开 / 关两套规则各回放两遍（开 → 关 → 关 → 开，
抵消机器快慢的漂移），记录每块的回放秒数、成交笔数，并核对四遍的逐笔成交与逐小时账本逐位相同、观测只在开的那两遍出现。不训练、不读任何绩效数字
（伪预测只用来产生与真实预测同量级的成交密度），不读封存盲测集与实盘前瞻封存区。

用法::

    uv run python scripts/audit_phase24_watch_timing.py                 # 写 reports/indep_ai/phase24_research/track0_watch_timing.{md,json}
    uv run python scripts/audit_phase24_watch_timing.py --chunks 6      # 缩小到最后 6 块（约 120 天）；--no-write 只打印不写报告
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT, load_config  # noqa: E402
from src.indep_ai import backtester as bt  # noqa: E402
from src.indep_ai import cells as ce  # noqa: E402
from src.indep_ai import cost_aware as ca  # noqa: E402
from src.indep_ai import models_mlp as mlp  # noqa: E402
from src.indep_ai import pipeline as ai  # noqa: E402
from src.indep_ai import train_schedule as ts  # noqa: E402

CONFIG = "configs/indep_ai/p24_mlp_cs_attn.yaml"
OUT_DIR = ce.P24_OUT_DIR
OUT_NAME = "track0_watch_timing"
SEED = 20261226
N_CHUNKS = 36  # 最后 36 块 × 20 天 = 720 天的拟合段
SCORE_SIGMA = 0.004  # 伪预测的标准差：与真实样本外预测同量级（只为产生同量级的成交密度）
ORDER = ("on", "off", "off", "on")


def one_pass(
    dense: Any, pools: dict[Any, list[str]], items: list[ca.PreparedChunk], scores: np.ndarray, rows_of_fit: np.ndarray,
    rules: bt.TradingRules, cost: bt.CostSpec,
) -> dict[str, Any]:
    """一遍逐块回放（状态逐块接力，与训练内的时间块循环逐步相同）；返回每块秒数 / 成交笔数、逐笔成交与逐小时账本、是否带观测。"""
    state, seconds, fills, fill_frames, ledger_frames, watched = None, [], [], [], [], []
    for item in items:
        phase = item.phase_inputs[0]
        raw = scores[rows_of_fit[np.asarray(phase.decisions)]]
        trace: list[tuple] = []
        clock = time.perf_counter()
        result = bt.run_backtest(
            dense, pools, bt.Predictions(phase.hours, phase.symbols, raw, phase.sigma), rules, cost,
            start=dense.time_of(item.chunk.start), end=dense.time_of(item.chunk.end), init_state=state, return_state=True, decision_trace=trace,
        )
        seconds.append(time.perf_counter() - clock)
        state = result.state
        fills.append(int(result.fills.height))
        fill_frames.append(result.fills)
        ledger_frames.append(result.ledger)
        watched.append(result.watch_coverage is not None)
    return {"seconds": seconds, "fills": fills, "fill_frames": fill_frames, "ledger_frames": ledger_frames, "watched": watched}


def audit(root: Path, *, n_chunks: int, config: str = CONFIG) -> dict[str, Any]:
    started = time.perf_counter()
    params = ai.load_params(load_config(root / config), run_id="p24_watch_timing")
    if not params.rules.execution_watch or params.model_kind != ai.CS_ATTN or params.cost_aware is None or not params.cost_aware.enabled:
        raise ValueError(f"{config} 不是 Track 0 的对象：execution_watch 必须为 true、模型必须是 mlp_cs_attn 且配成本感知训练")
    clock = time.perf_counter()
    world = ai.build_world(params, smoke=False)
    world_build = time.perf_counter() - clock
    table, dense, pools = world.table, world.dense, world.universe.pools
    fold = len(world.folds) - 1  # 最后一折：拟合段历史最长
    fit, _, _ = ts.split_rows(table, world.codes, world.folds[fold], getattr(params, "train_schedule", None), params.window.hold_hours)
    chunks = ca.build_chunks(table.hour_idx[fit], ca.panel_start_day(dense), params.cost_aware.chunk_days)
    items = ca.prepare_chunks(chunks[-n_chunks:], table, fit, np.ones((int(fit.size), len(mlp.AUX_NAMES)), dtype=bool), "cpu")  # 辅助头掩码只进 picks，回放不读它
    scores = np.random.default_rng(SEED).normal(0.0, SCORE_SIGMA, size=int(table.n))
    cost = params.cost.levels[params.cost.base_tag]
    rules = {"on": params.rules, "off": dataclasses.replace(params.rules, execution_watch=False)}
    passes: dict[str, list[dict[str, Any]]] = {"on": [], "off": []}
    for label in ORDER:  # 开 → 关 → 关 → 开：抵消机器快慢的漂移
        passes[label].append(one_pass(dense, pools, items, scores, fit, rules[label], cost))

    def stats(label: str) -> dict[str, Any]:
        per_chunk = [float(np.median([item["seconds"][i] for item in passes[label]])) for i in range(len(items))]
        totals = [float(np.sum(item["seconds"])) for item in passes[label]]
        return {
            "total_seconds": totals, "median_total_seconds": float(statistics.median(totals)),
            "median_seconds_per_chunk": float(np.median(per_chunk)), "mean_seconds_per_chunk": float(np.mean(per_chunk)),
            "max_seconds_per_chunk": float(np.max(per_chunk)), "n_fills": passes[label][0]["fills"],
        }

    on, off = stats("on"), stats("off")
    reference = passes["off"][0]  # 第一遍「关」是参照：其余每一遍的逐笔成交与逐小时账本都与它逐位比较
    fills_equal = {
        f"{label}{k + 1}": [bool(frame.equals(ref)) for frame, ref in zip(pass_["fill_frames"], reference["fill_frames"], strict=True)]
        for label, group in passes.items() for k, pass_ in enumerate(group)
    }
    ledger_equal = {
        f"{label}{k + 1}": [bool(frame.equals(ref)) for frame, ref in zip(pass_["ledger_frames"], reference["ledger_frames"], strict=True)]
        for label, group in passes.items() for k, pass_ in enumerate(group)
    }
    identical = all(all(flags) for flags in fills_equal.values()) and all(all(flags) for flags in ledger_equal.values())
    same_fills = passes["on"][0]["fills"] == passes["off"][0]["fills"]
    first, last = items[0].chunk, items[-1].chunk
    return {
        "stage": ce.P24_STAGE, "track": "0", "config": config, "fold": fold, "n_folds": len(world.folds), "n_fit_rows": int(fit.size),
        "chunk_days": int(params.cost_aware.chunk_days), "n_chunks": len(items),
        "window_hours": [int(first.start), int(last.end)], "window": [dense.time_of(first.start).isoformat(), dense.time_of(last.end).isoformat()],
        "n_decision_samples": int(sum(item.n_decisions for item in items)), "seed": SEED, "score_sigma": SCORE_SIGMA, "order": list(ORDER),
        "watch_on": on, "watch_off": off, "overhead_ratio": on["median_total_seconds"] / off["median_total_seconds"],
        "overhead_share": on["median_total_seconds"] / off["median_total_seconds"] - 1.0,
        "fills_bit_identical": identical, "fills_counts_equal": same_fills,
        "fills_equal_to_first_off": fills_equal, "ledger_equal_to_first_off": ledger_equal,
        # 观测是否出现：开的两遍每一块都有、关的两遍每一块都没有，才算与开关一致
        "watch_present": {"on": any(any(item["watched"]) for item in passes["on"]), "off": any(any(item["watched"]) for item in passes["off"])},
        "watch_as_switched": all(all(item["watched"]) for item in passes["on"]) and not any(any(item["watched"]) for item in passes["off"]),
        "world_build_sec": world_build, "elapsed_sec": time.perf_counter() - started,
    }


def markdown(data: dict[str, Any]) -> str:
    on, off = data["watch_on"], data["watch_off"]
    lines = [
        "# 阶段二十四 Track 0 · 训练内回放剥离 execution_watch 的真实数据耗时对比", "",
        "> 只读诊断：不训练、不读任何绩效数字（伪预测只用来产生与真实预测同量级的成交密度）；封存盲测集与实盘前瞻封存区一个字节都没有读。", "",
        f"- 配置 `{data['config']}`：第 {data['fold'] + 1} / {data['n_folds']} 折的拟合段（{data['n_fit_rows']:,} 行）取最后 {data['n_chunks']} 个时间块"
        f"（每块 {data['chunk_days']} 天，{data['window'][0][:10]} ~ {data['window'][1][:10]}，{data['n_decision_samples']:,} 个 UTC 00 主决策样本）",
        f"- 每一遍逐块回放的状态逐块接力，与训练内的时间块循环是同一个 ``run_backtest(..., return_state=True)``；开 / 关的次序 {' → '.join(data['order'])}，"
        "每块秒数取同类两遍的中位数",
        "",
        "| 训练内回放的规则 | 每块秒数：中位 / 均值 / 最大 | 全部块合计秒数（两遍） | 成交笔数合计 | 逐块事后敞口观测 |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| `execution_watch: true`（阶段二十三的做法） | {on['median_seconds_per_chunk']:.4f} / {on['mean_seconds_per_chunk']:.4f} / {on['max_seconds_per_chunk']:.4f} | "
        f"{' / '.join(f'{value:.2f}' for value in on['total_seconds'])} | {sum(on['n_fills']):,} | {'有' if data['watch_present']['on'] else '无'} |",
        f"| `execution_watch: false`（Track 0：训练内回放关掉） | {off['median_seconds_per_chunk']:.4f} / {off['mean_seconds_per_chunk']:.4f} / {off['max_seconds_per_chunk']:.4f} | "
        f"{' / '.join(f'{value:.2f}' for value in off['total_seconds'])} | {sum(off['n_fills']):,} | {'有' if data['watch_present']['off'] else '无'} |",
        "",
        f"观测让训练内的逐块回放慢 {data['overhead_share']:+.1%}（开 / 关 = {data['overhead_ratio']:.3f}×）；同一份伪预测下四遍回放（开 → 关 → 关 → 开）的逐笔成交与逐小时账本"
        f"{'全部逐位相同' if data['fills_bit_identical'] else '**不相同**'}（{data['n_chunks']} 块逐块与第一遍「关」比较），观测"
        f"{'只在开的两遍出现' if data['watch_as_switched'] else '**出现的情况与开关不一致**'}。",
        "",
        "口径说明：伪预测 ~ N(0, 0.004)（种子 20261226）只决定成交密度；这里量的是回放本身，不含模型前向与 ``chunk_cost``；"
        "逐位等价（测试段预测、并行选轮预测、验证损失、梯度诊断与登记块）由 ``tests/test_phase24_speedup.py`` 在合成面板上锁住，"
        "完整的样本外评估照常带观测（覆盖完整）。耗时只在同一台机器、同一时段内可比。", "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段二十四 Track 0：训练内回放剥离 execution_watch 的真实数据耗时对比（只读诊断）")
    parser.add_argument("--chunks", type=int, default=N_CHUNKS, help=f"取拟合段最后多少个时间块（缺省 {N_CHUNKS}）")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录（测试时指向临时目录）")
    parser.add_argument("--no-write", action="store_true", help="只打印，不写报告")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    data = audit(root, n_chunks=args.chunks)
    text = markdown(data)
    print(text)
    if not args.no_write:
        target = root / OUT_DIR
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{OUT_NAME}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=ce._jsonable) + "\n", encoding="utf-8", newline="\n")
        (target / f"{OUT_NAME}.md").write_text(text, encoding="utf-8", newline="\n")
        print(f"已写入 {(target / f'{OUT_NAME}.md').as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
