"""用 Phase 30 合成面板对照两种训练路径。零外网、零行情读取、零正式实验写入。"""
from __future__ import annotations

import argparse
import dataclasses
import os
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.indep_ai import pipeline as ai


def parameters(name, device):
    cfg = load_config(ROOT / "configs" / "indep_ai" / (name + ".yaml"))
    params = ai.smoke_params(ai.load_params(cfg))
    return dataclasses.replace(params, model_params=dataclasses.replace(params.model_params, device=device))


def fingerprint(result):
    """保留测试预测、并行选轮预测、完整训练登记和每个权重的二进制内容。"""
    rows, pred, info, model = result
    diag = {k: v for k, v in info.items() if k not in ("seconds", "peak_rss_mb", "peak_gpu_mb")}
    alt = diag.pop("_cs_loss_alt_pred", None)
    def binary(array):
        x = np.ascontiguousarray(array)
        return x.dtype.str, x.shape, x.tobytes()
    params = {name: binary(v.detach().cpu().numpy()) for name, v in model.state_dict().items()}
    return (binary(rows), binary(pred), None if alt is None else binary(alt), diag, params)


def capture_fit(w, p, fold, seed):
    # 正式入口有意释放模型。只在基准脚本里保留构造器返回的同一个实例到对账结束。
    from src.indep_ai import models_mlp, models_film_ctx
    module, attr = ((models_film_ctx, "build_film_ctx") if p.model_kind == "mlp_film_ctx"
                    else (models_mlp, "build_mlp"))
    build = getattr(module, attr)
    captured = []
    def capture(*args, **kwargs):
        model = build(*args, **kwargs)
        captured.append(model)
        return model
    with patch.object(module, attr, capture):
        rows, pred, info, _ = ai.fit_fold(w, p, fold, seed)
    if len(captured) != 1:
        raise RuntimeError("预期每折仅构造一个模型")
    return rows, pred, info, captured[0]


def rotating_world(p):
    """加大币池轮换的压力样本。各合约的期望成交额相同，由最近 30 天实现值决定排名。"""
    from src.data.synthetic import make_synthetic_panel

    end = p.data_end.replace(year=2025, month=1, day=31)
    folds = dataclasses.replace(p.folds, oos_start=p.folds.oos_start.replace(month=12, day=1), oos_end=end)
    p = dataclasses.replace(p, data_end=end, folds=folds)
    n_hours = int((end - p.data_start).total_seconds() // 3600) + 1
    panel = make_synthetic_panel(n_symbols=90, n_hours=n_hours, start=p.data_start, seed=7, log_quote_volume=(7.0, 7.0))
    return p, ai.build_world(p, smoke=True, panel=panel)


def benchmark(name, device, rounds, fold, rotating):
    import torch
    p = parameters(name, device)
    if rotating:
        p, w = rotating_world(p)
    else:
        w = ai.build_world(p, smoke=True)
    print(f"panel={w.dense.valid.shape} rotating={rotating}", flush=True)

    def run(mode):
        os.environ["TRADING_FAST_FIT"] = mode
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = capture_fit(w, p, fold, 42)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return elapsed, fingerprint(result)
    old = os.environ.get("TRADING_FAST_FIT")
    try:
        reference = run("0")[1]
        if run("1")[1] != reference:
            raise RuntimeError("预热阶段结果不一致")
        elapsed = {"0": [], "1": []}
        for k in range(rounds):
            for mode in ("01" if k % 2 == 0 else "10"):
                seconds, result = run(mode)
                if result != reference:
                    raise RuntimeError(f"{name} fold={fold} mode={mode} 第 {k+1} 轮结果不一致")
                elapsed[mode].append(seconds)
        a, b = (statistics.median(xs) for xs in elapsed.values())
        print(f"{name} device={device} fold={fold} seed=42 repeats={rounds} "
              f"before={a:.4f}s after={b:.4f}s speedup={a/b:.3f}x bitwise=PASS", flush=True)
        print({k: [round(v, 4) for v in lst] for k, lst in elapsed.items()}, flush=True)
    finally:
        if old is None:
            os.environ.pop("TRADING_FAST_FIT", None)
        else:
            os.environ["TRADING_FAST_FIT"] = old


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="兼容仓库脚本接口，本脚本始终只跑合成数据")
    parser.add_argument("--rotating", action="store_true", help="使用 90 个合约的合成轮换压力样本")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--fold", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(1)
    for name in ("p30_mlp_adapt", "p30_mlp_film_ctx"):
        benchmark(name, args.device, args.rounds, args.fold, args.rotating)


if __name__ == "__main__":
    main()
