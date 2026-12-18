#!/usr/bin/env python
"""阶段十八 P1 · 批量与更新频率等价性诊断（只读；docs/PHASE18_REGISTER.md 第 3 节；任务书 docs/TASK_BRIEF_PHASE18_EXPOSURE_AND_LOW_TURNOVER.md 第 4 节）。

同一小段拟合数据（指定折的拟合段里样本最多的一个 20 日时间块）、关闭 Dropout、同一份初始权重，对比三种训练安排各走一步：

  (a) 整块一步        —— 时间块的纯监督快速路径（C0-seq）在一个块上的实际做法：整块作一个批，一次梯度裁剪 + AdamW；
  (b) 累计梯度一步    —— 同一块按时间顺序切成 256 行的小批量，主头与各辅助头分别按全块有效样本数归一后把梯度累加，
                         梯度裁剪与 AdamW 只做一次；
  (c) 每 256 行立即更新 —— 同样的小批量，每批各做一次梯度裁剪 + AdamW。

(a) 与 (b) 的梯度、裁剪后的更新、一步后的权重应在浮点容差内一致（float32 与 float64 各算一遍）；(c) 只报每轮样本数、更新步数、
一步后的块内损失。另做一次自检：把 (a) 在全部时间块上按时间顺序走一轮，与真实训练器（max_epochs = 1）的测试段预测比较，
证明这里复刻的确实是一条训练路径（不是另一个模型）。

用法：
    uv run python scripts/diagnose_phase18_batch_equivalence.py               # 真实开发面板的最后一折，写 reports/indep_ai/phase18/
    uv run python scripts/diagnose_phase18_batch_equivalence.py --smoke-test   # 合成面板，只写 outputs/_p18_smoke/
    uv run python scripts/diagnose_phase18_batch_equivalence.py --fold 10      # 指定折（缺省最后一折）

退出码：报告写成即 0；自检不过（与训练器的预测对不上）直接报错（非 0）。不训练正式模型、不写任何训练产物、不看样本外绩效。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import REPO_ROOT  # noqa: E402
from src.indep_ai.report import jsonable  # noqa: E402

OUT_DIR = "reports/indep_ai/phase18"
REPORT = "batch_equivalence"  # reports/indep_ai/phase18/batch_equivalence.{md,json}
SMOKE_DIR = "outputs/_p18_smoke"
CONFIG = "configs/indep_ai/p18_or_c0_seq.yaml"  # C0-seq 骨架 + 新基线的执行规则（诊断只用它的模型与切分）
TOLERANCE = 1e-5  # 「浮点容差内一致」的相对误差上限（梯度差向量的范数 / 梯度范数）
EQUIVALENCE_TEXT = "两条路径应在浮点容差内一致"


def prepare(world: Any, params: Any, fold: int, seed: int, *, dropout_off: bool = True) -> SimpleNamespace:
    """复刻 :func:`src.indep_ai.cost_aware.fit_predict_cost_aware` 的数据准备、初始化与优化器（到准备时间块为止，一轮都还没训）。
    ``dropout_off`` 为假时保持训练器的训练模式（自检用），为真时关闭 Dropout（等价性对比用）。"""
    import torch

    from src.indep_ai import models_mlp as mlp
    from src.indep_ai.cost_aware import build_chunks, panel_start_day, prepare_chunks
    from src.indep_ai.dataset import AUX_LABEL_NAMES, forward_aux_labels, split_indices
    from src.indep_ai.models_mlp import _scale_target
    from src.indep_ai.models_tcn import pick_device

    spec, table, ca_params = params.model_params, world.table, params.cost_aware
    fit, val, test = split_indices(table, world.codes, fold)
    target = table.y_fit
    aux_labels = forward_aux_labels(world.dense, table.symbol_idx, table.hour_idx, window=params.window.hold_hours)
    tab = np.asarray(table.tab)
    device = pick_device(spec.device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    scaler = mlp.TableScaler.fit(tab, fit, params.window.table_clip, zero_unestimatable=True)
    rows = np.concatenate([fit, val, test])
    x_all = scaler.transform(tab[rows]).astype(np.float32)
    main_raw, mu_main, std_main = _scale_target(target, fit, (mlp.MAIN_CLIP_FLOOR, mlp.MAIN_CLIP_CEIL))
    main_norm = (main_raw[rows] - mu_main) / (std_main + 1e-8)
    n_fit, n_val = int(fit.size), int(val.size)
    y_main = torch.from_numpy(np.where(np.isfinite(main_norm), main_norm, 0.0).astype(np.float32))
    matrix = np.full((rows.size, len(AUX_LABEL_NAMES)), np.nan, dtype=np.float64)
    for h, name in enumerate(AUX_LABEL_NAMES):
        clipped, mu, std = _scale_target(aux_labels[name], fit, mlp.AUX_CLIPS[name])
        matrix[:, h] = (clipped[rows] - mu) / (std + 1e-8)
    y_aux = torch.from_numpy(np.nan_to_num(matrix, nan=0.0).astype(np.float32))
    x = torch.from_numpy(np.ascontiguousarray(x_all))
    x_fit, x_val, x_test = x[:n_fit].to(device), x[n_fit:n_fit + n_val].to(device), x[n_fit + n_val:].to(device)
    y_fit_main, y_fit_aux = y_main[:n_fit].to(device), y_aux[:n_fit].to(device)
    mask_fit = np.isfinite(matrix)[:n_fit]
    model = mlp.build_mlp(mlp.MLP_MULTITASK, spec, in_features=int(tab.shape[1])).to(device)
    state0 = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.train()
    if dropout_off:  # 关闭 Dropout（其余层没有训练 / 推断差异），权重初始化与训练器逐位相同
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    chunks = prepare_chunks(
        build_chunks(table.hour_idx[fit], panel_start_day(world.dense), ca_params.chunk_days), table, fit, mask_fit, device, replay=False
    )
    return SimpleNamespace(
        model=model, optimizer=optimizer, state0=state0, chunks=chunks, x_fit=x_fit, y_fit_main=y_fit_main, y_fit_aux=y_fit_aux, mask_fit=mask_fit,
        x_val=x_val, x_test=x_test, mu_main=mu_main, std_main=std_main, spec=spec, device=device, batch=int(spec.batch_size),
        n_fit=n_fit, n_val=n_val, n_test=int(test.size), y_val_main=y_main[n_fit:n_fit + n_val],
    )


# --------------------------------------------------------------------------------------
# 三种训练安排各走一步
# --------------------------------------------------------------------------------------
def _terms(F: Any, out: Any, y_main: Any, y_aux: Any, rows_h: list[Any], beta: float) -> tuple[Any, list[Any]]:
    """一个批的监督项：主头 SmoothL1 均值 + 各辅助头在批内有效标签上的 SmoothL1 均值（批内没有有效标签的头记 None）。
    与 :func:`src.indep_ai.cost_aware.fit_predict_cost_aware` 的 ``loss_of`` 同一算式。``y_aux`` 与 ``rows_h`` 都必须是**这个批自己**的
    （辅助目标先按批的行下标取出来，位置才是批内的位置）——训练器是先 ``yb_aux = y_fit_aux[index]`` 再按 ``item.picks`` 取。"""
    main = F.smooth_l1_loss(out[:, 0], y_main, beta=beta)
    aux = [None if rows.numel() == 0 else F.smooth_l1_loss(out[rows, h + 1], y_aux[rows, h], beta=beta) for h, rows in enumerate(rows_h)]
    return main, aux


def _chunk_rows(item: Any) -> list[Any]:
    """整块时各辅助头的有效标签在块内的位置（与训练器的 ``item.picks`` 同一份）。"""
    padded, counts = item.picks
    return [padded[0, h, : int(counts[0, h])] for h in range(padded.shape[1])]


def _slice_rows(p: SimpleNamespace, item: Any, low: int, high: int) -> list[Any]:
    """块内 ``[low, high)`` 这一段（时间顺序）里各辅助头的有效标签在段内的位置。"""
    import torch

    positions = item.index.detach().cpu().numpy()[low:high]
    return [torch.from_numpy(np.flatnonzero(p.mask_fit[positions, h])).to(p.device) for h in range(p.mask_fit.shape[1])]


def _compare(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    import torch

    names = sorted(left)
    diff = torch.cat([(left[name].double() - right[name].double()).flatten() for name in names])
    base = torch.cat([left[name].double().flatten() for name in names])
    norm = float(base.norm())
    return {"max_abs": float(diff.abs().max()), "norm": norm, "norm_rel": float(diff.norm()) / norm if norm else 0.0}


def _fresh(p: SimpleNamespace, dtype: Any) -> tuple[Any, Any, dict[str, Any]]:
    """从同一份初始权重出发的一份模型与优化器（``p.state0`` 是准备时的初始权重）；输入与目标张量按 ``dtype`` 转换。"""
    import copy

    import torch

    model = copy.deepcopy(p.model).to(dtype)
    model.load_state_dict({name: tensor.to(dtype) for name, tensor in p.state0.items()})
    for module in model.modules():  # 诊断全程关闭 Dropout
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=p.spec.lr, weight_decay=p.spec.weight_decay)
    tensors = {name: getattr(p, name).to(dtype) for name in ("x_fit", "y_fit_main", "y_fit_aux", "x_val", "y_val_main", "x_test")}
    return model, optimizer, tensors


def _chunk_loss(model: Any, tensors: dict[str, Any], item: Any, rows_h: list[Any], beta: float, aux_weight: float) -> float:
    import torch

    model.eval()
    with torch.no_grad():
        out = model(tensors["x_fit"][item.index])
        main, aux = _terms(torch.nn.functional, out, tensors["y_fit_main"][item.index], tensors["y_fit_aux"][item.index], rows_h, beta)
        total = main + sum(aux_weight * value for value in aux if value is not None)
    return float(total)


def one_step(p: SimpleNamespace, item: Any, dtype: Any) -> dict[str, Any]:
    """在同一个时间块上走一步：整块一步 / 累计梯度一步 / 每 256 行立即更新（同一份初始权重）。"""
    import torch
    import torch.nn.functional as F

    beta, aux_weight = p.spec.smooth_l1_beta, p.spec.aux_weight
    rows_h = _chunk_rows(item)
    n_chunk, count_chunk = int(item.rows), [int(rows.numel()) for rows in rows_h]
    result: dict[str, Any] = {"n_rows": n_chunk, "n_aux_valid": count_chunk, "batch": p.batch, "n_slices": (n_chunk + p.batch - 1) // p.batch}

    model_a, opt_a, t = _fresh(p, dtype)  # (a) 整块一步
    out = model_a(t["x_fit"][item.index])
    main, aux = _terms(F, out, t["y_fit_main"][item.index], t["y_fit_aux"][item.index], rows_h, beta)
    loss_a = main + sum(aux_weight * value for value in aux if value is not None)
    opt_a.zero_grad(set_to_none=True)
    loss_a.backward()
    grads_a = {name: parameter.grad.detach().clone() for name, parameter in model_a.named_parameters()}
    torch.nn.utils.clip_grad_norm_(model_a.parameters(), p.spec.grad_clip)
    clipped_a = {name: parameter.grad.detach().clone() for name, parameter in model_a.named_parameters()}
    opt_a.step()
    weights_a = {name: parameter.detach().clone() for name, parameter in model_a.named_parameters()}
    result["loss_before_a"], result["loss_after_a"] = float(loss_a.detach()), _chunk_loss(model_a, t, item, rows_h, beta, aux_weight)

    model_b, opt_b, t = _fresh(p, dtype)  # (b) 累计梯度一步：各批按全块有效样本数归一
    opt_b.zero_grad(set_to_none=True)
    total = None
    for k in range(result["n_slices"]):
        low, high = k * p.batch, min((k + 1) * p.batch, n_chunk)
        index = item.index[low:high]
        rows = _slice_rows(p, item, low, high)
        out = model_b(t["x_fit"][index])
        main, aux = _terms(F, out, t["y_fit_main"][index], t["y_fit_aux"][index], rows, beta)
        piece = main * ((high - low) / n_chunk)
        for h, value in enumerate(aux):
            if value is not None and count_chunk[h]:
                piece = piece + aux_weight * value * (int(rows[h].numel()) / count_chunk[h])
        total = piece if total is None else total + piece
    total.backward()
    grads_b = {name: parameter.grad.detach().clone() for name, parameter in model_b.named_parameters()}
    torch.nn.utils.clip_grad_norm_(model_b.parameters(), p.spec.grad_clip)
    clipped_b = {name: parameter.grad.detach().clone() for name, parameter in model_b.named_parameters()}
    opt_b.step()
    weights_b = {name: parameter.detach().clone() for name, parameter in model_b.named_parameters()}
    result["loss_before_b"], result["loss_after_b"] = float(total.detach()), _chunk_loss(model_b, t, item, rows_h, beta, aux_weight)
    result["grads"], result["clipped_grads"], result["weights_after"] = _compare(grads_a, grads_b), _compare(clipped_a, clipped_b), _compare(weights_a, weights_b)
    result["loss_gap_a_b"] = abs(result["loss_before_a"] - result["loss_before_b"])

    model_c, opt_c, t = _fresh(p, dtype)  # (c) 每 256 行立即更新：各批自己归一、自己裁剪、自己更新
    for k in range(result["n_slices"]):
        low, high = k * p.batch, min((k + 1) * p.batch, n_chunk)
        index = item.index[low:high]
        rows = _slice_rows(p, item, low, high)
        out = model_c(t["x_fit"][index])
        main, aux = _terms(F, out, t["y_fit_main"][index], t["y_fit_aux"][index], rows, beta)
        loss = main + sum(aux_weight * value for value in aux if value is not None)
        opt_c.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_c.parameters(), p.spec.grad_clip)
        opt_c.step()
    result["immediate"] = {
        "n_updates": result["n_slices"], "samples_per_epoch": int(p.n_fit), "updates_per_epoch": (int(p.n_fit) + p.batch - 1) // p.batch,
        "loss_after_c": _chunk_loss(model_c, t, item, rows_h, beta, aux_weight),
    }
    return result


# --------------------------------------------------------------------------------------
# 自检、报告与入口
# --------------------------------------------------------------------------------------
def _one_epoch_like_trainer(p: SimpleNamespace) -> Any:
    """按训练器的做法（Dropout 打开、时间顺序、整块一步）把全部时间块走一轮，返回测试段预测。"""
    import torch
    import torch.nn.functional as F

    from src.indep_ai.models_mlp import _predict
    from src.indep_ai.models_tcn import device_info

    model, optimizer = p.model, p.optimizer
    beta = p.spec.smooth_l1_beta
    for item in p.chunks:
        model.train()
        out = model(p.x_fit[item.index])
        main, aux = _terms(F, out, p.y_fit_main[item.index], p.y_fit_aux[item.index], _chunk_rows(item), beta)
        loss = main + sum(p.spec.aux_weight * value for value in aux if value is not None)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p.spec.grad_clip)
        optimizer.step()
    return np.asarray(_predict(model, p.x_test, p.device)[:, 0], dtype=np.float64) * p.std_main + p.mu_main, device_info(p.device)


def build(world: Any, params: Any, fold: int, seed: int, *, created_at: str | None = None) -> dict[str, Any]:
    """等价性诊断的全部数字（只读；不训练正式模型、不写训练产物、不看样本外绩效）。"""
    import datetime as dt

    import torch

    from src.indep_ai import cost_aware as ca

    created = created_at or dt.datetime.now(dt.timezone.utc).isoformat()
    p = prepare(world, params, fold, seed, dropout_off=True)
    item = max(p.chunks, key=lambda chunk: chunk.rows)
    dense = world.dense
    data: dict[str, Any] = {
        "created_at": created, "config": CONFIG, "run_config": params.run_name, "fold": int(fold), "n_folds": len(world.folds), "seed": int(seed),
        "device": p.device, "n_fit": p.n_fit, "n_val": p.n_val, "n_test": p.n_test, "n_chunks": len(p.chunks), "chunk_days": params.cost_aware.chunk_days,
        "chunk": {
            "rows": int(item.rows), "n_decisions": int(item.n_decisions), "start": str(dense.time_of(item.chunk.start)), "end": str(dense.time_of(item.chunk.end)),
            "n_tied": int(sum(int(chunk.rows) == int(item.rows) for chunk in p.chunks)),  # 行数并列最多的块数（并列时取时间最早的一块）
            "rows_min": int(min(chunk.rows for chunk in p.chunks)), "rows_max": int(max(chunk.rows for chunk in p.chunks)),
        },
        "tolerance": TOLERANCE,
    }
    data["float32"] = one_step(p, item, torch.float32)
    data["float64"] = one_step(p, item, torch.float64)
    # 自检：复刻的训练路径（全部时间块走一轮）与真实训练器 max_epochs = 1 的测试段预测比较
    q = prepare(world, params, fold, seed, dropout_off=False)
    mine, info = _one_epoch_like_trainer(q)
    one_epoch = dataclasses.replace(params, model_params=dataclasses.replace(params.model_params, max_epochs=1))
    real = ca.fit_predict_cost_aware(world, one_epoch, fold, seed, curves=False)
    gap = float(np.max(np.abs(mine - real.pred_test))) if mine.size else 0.0
    data["self_check"] = {"max_abs_pred_diff": gap, "n_test": int(mine.size), "passed": gap <= 1e-9, "device_name": info.get("device_name")}
    data["verdict"] = {
        name: {
            "grads": data[name]["grads"]["norm_rel"] <= TOLERANCE, "clipped_grads": data[name]["clipped_grads"]["norm_rel"] <= TOLERANCE,
            "weights_after": data[name]["weights_after"]["norm_rel"] <= TOLERANCE, "loss": data[name]["loss_gap_a_b"] <= 1e-6 * max(1.0, abs(data[name]["loss_before_a"])),
        }
        for name in ("float32", "float64")
    }
    for name in ("float32", "float64"):
        data["verdict"][name]["consistent"] = all(data["verdict"][name].values())
    data["passed"] = data["self_check"]["passed"] and data["verdict"]["float32"]["consistent"] and data["verdict"]["float64"]["consistent"]
    return data


def render(data: dict[str, Any]) -> str:
    def row(name: str) -> str:
        part = data[name]
        return (
            f"| {name} | {part['grads']['norm_rel']:.2e}（最大 {part['grads']['max_abs']:.2e}） | {part['clipped_grads']['norm_rel']:.2e} | "
            f"{part['weights_after']['norm_rel']:.2e} | {part['loss_before_a']:.8f} / {part['loss_before_b']:.8f} | {part['loss_after_a']:.8f} / {part['loss_after_b']:.8f} | "
            f"{'一致' if data['verdict'][name]['consistent'] else '不一致'} |"
        )

    lines = [
        "# 阶段十八 P1 · 批量与更新频率等价性诊断", "",
        f"- 生成时间：{data['created_at'][:19].replace('T', ' ')} UTC ｜ 配置：`{data['config']}`（C0-seq 骨架）｜ 第 {data['fold']} 折 ｜ 种子 {data['seed']} ｜ 设备 {data['device']}",
        f"- 拟合段 {data['n_fit']:,} 个样本、{data['n_chunks']} 个 {data['chunk_days']} 日时间块（每块 {data['chunk']['rows_min']:,} ~ {data['chunk']['rows_max']:,} 行）；取样本最多的一块："
        f"{data['chunk']['rows']:,} 行" + (f"（并列最多的有 {data['chunk']['n_tied']} 块，取时间最早的一块）" if data["chunk"]["n_tied"] > 1 else "")
        + f"（{data['chunk']['start'][:16].replace('T', ' ')} ~ {data['chunk']['end'][:16].replace('T', ' ')} UTC，{data['chunk']['n_decisions']:,} 个 UTC 00 主决策），"
        f"按 {data['float32']['batch']} 行切成 {data['float32']['n_slices']} 批。",
        "- 三种安排都从同一份初始权重出发、关闭 Dropout、在同一块上走一步：(a) 整块一步（C0-seq 的实际做法）；(b) 256 行小批量、各批按全块有效样本数归一后"
        "累计梯度、裁剪与 AdamW 各只做一次；(c) 每 256 行立即裁剪并更新。只读诊断：不训练正式模型、不看样本外绩效。", "",
        "## 结论", "",
        f"- 自检（复刻的训练路径在全部时间块上走一轮，与真实训练器 `max_epochs = 1` 的测试段预测比较）：最大绝对差 {data['self_check']['max_abs_pred_diff']:.2e}"
        f"（{data['n_test']:,} 个测试样本）——{'通过' if data['self_check']['passed'] else '未通过'}。",
        f"- (a) 与 (b)：float32 {'一致' if data['verdict']['float32']['consistent'] else '不一致'}、float64 "
        f"{'一致' if data['verdict']['float64']['consistent'] else '不一致'}（相对误差 ≤ {data['tolerance']:g} 记一致）。{EQUIVALENCE_TEXT}——"
        + ("实测成立：整块一步等价于按时间顺序的 256 行小批量累计梯度后只更新一次，C0-seq 与标准小批量训练的差别只在「多久更新一次」，不在损失或归一口径。"
           if data["verdict"]["float32"]["consistent"] and data["verdict"]["float64"]["consistent"] else "实测不成立，见下表。"),
        f"- (c) 每 256 行立即更新：一轮 {data['float32']['immediate']['samples_per_epoch']:,} 个样本对应 {data['float32']['immediate']['updates_per_epoch']:,} 次更新"
        f"（整块一步是 {data['n_chunks']} 次）；这一块上连续更新 {data['float32']['immediate']['n_updates']} 次之后的块内损失 "
        f"{data['float32']['immediate']['loss_after_c']:.6f}，(a) 一步之后是 {data['float32']['loss_after_a']:.6f}。",
        "- 各场实际训练的最佳轮与累计更新步数（最佳轮 × 每轮步数）来自逐折登记，在横向对比报告 "
        "`reports/indep_ai/phase18/comparison.md` 的「训练安排」一节报告；本诊断只有一步，不产生这两项。", "",
        "## 数字", "",
        "| 精度 | 梯度 相对误差（最大绝对差） | 裁剪后梯度 相对误差 | 一步后权重 相对误差 | 一步前块内损失 (a) / (b) | 一步后块内损失 (a) / (b) | 判定 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        row("float32"),
        row("float64"),
        "",
        "相对误差 = 差向量范数 / 原向量范数（全部可训练参数拼接）。float32 的差异来自求和次序不同（整块一次均值 vs 分批加权累加）。", "",
    ]
    return "\n".join(lines)


def write(root: Path, data: dict[str, Any], markdown: str, *, smoke: bool) -> Path:
    folder = Path(root) / (SMOKE_DIR if smoke else OUT_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / REPORT
    stem.with_suffix(".json").write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8", newline="\n")
    return stem.with_suffix(".md")


def main(argv: list[str] | None = None) -> int:
    import yaml

    from src.indep_ai import pipeline as ai

    parser = argparse.ArgumentParser(description="阶段十八 P1 批量与更新频率等价性诊断（只读）")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板，只写 outputs/_p18_smoke/")
    parser.add_argument("--fold", default=None, help="拟合段所在的折（缺省最后一折）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录（测试时指向临时目录）")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    cfg = yaml.safe_load((Path(args.root) / CONFIG).read_text(encoding="utf-8"))
    params = ai.load_params(cfg)
    params = ai.smoke_params(params) if args.smoke_test else params
    world = ai.build_world(params, smoke=args.smoke_test)
    fold = len(world.folds) - 1 if args.fold is None else int(args.fold)
    data = build(world, params, fold, args.seed)
    path = write(Path(args.root), data, render(data), smoke=args.smoke_test)
    print(path)
    print(f"自检：{'通过' if data['self_check']['passed'] else '未通过'}（最大绝对差 {data['self_check']['max_abs_pred_diff']:.2e}）")
    for name in ("float32", "float64"):
        part = data[name]
        print(f"{name}: 梯度相对误差 {part['grads']['norm_rel']:.2e}，一步后权重相对误差 {part['weights_after']['norm_rel']:.2e}，{'一致' if data['verdict'][name]['consistent'] else '不一致'}")
    return 0 if data["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
