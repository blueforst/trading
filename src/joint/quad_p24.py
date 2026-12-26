"""【联合统一账户层 · 阶段二十四 Track 3】四支柱联合统一账户 ``Q_v2`` 在编排层的那一半（docs/PHASE24_REGISTER.md 第 3.6 节、口径 K17 ~ K22）。

三项升级全部默认关闭，关闭时 :mod:`src.joint.quad_pipeline` 的代码路径与阶段十二-A / 十二-B 逐位相同：

* **配置键**（:func:`pop_phase24_keys`）：``carry.account.internal_netting``（跨支柱内部轧差，缺省 ``false``）与 ``cost.maker_fill_model``
  （``ideal`` / ``bar_touch_fallback``，缺省 ``ideal``）由联合层自己取出，不进入三支柱各段自己的解析器；``ai.group_preds_mode`` /
  ``ai.reuse_preds_sha256`` 是 ``ai`` 段新增的两个键（:mod:`src.joint.quad_pipeline` 解析）；
* **K18 组级预测的尾部子窗闸**（:func:`tail_subwindow` / :func:`group_predictions`）：联合 AI 段是预测源配置的尾部子窗——第一道闸把本场配置里
  ``data.start`` / ``folds.fit_start`` / ``folds.oos_start`` / ``folds.n_folds`` 四个键换成源配置的取值后，六段（``data / universe / folds / window /
  model / seeds``）必须与源运行逐键相同，且本场窗口是源窗口的尾部（折号偏移为整数、末折对齐、``folds.fit_start == data.start``）；第二道闸用
  **源运行自己的数据世界**过 AI 线既有的组级复用闸 :func:`src.indep_ai.pipeline.load_reused_groups`（主键逐条对齐、``y_true`` 逐一相同、预测与
  波动全部有限、集成员的逐折训练诊断完整），再取尾部折并核对它与回放世界（AI 腿实际读的规则三腿面板）在 ``(决策时点, 合约, 折号)`` 上逐行
  相同、标签与波动率只差 ``VARIANT_TOL`` 以内的浮点尾差；三份组级文件的 SHA-256 写进汇总（配置里钉了期望值时逐个核对）。
  与登记 K18 原文的两处出入（都记在登记文末的勘误）：① ``folds.fit_start`` 是「与源逐键一致」之外的第四个键——拟合段起点不能早于面板读取
  起点（早于时月度币池刷新直接报错），而它只决定拟合段的起点，对已经落盘的预测、对本场每一折测试段的行都没有任何影响；② 闸世界取源运行的
  窗口而不是「源面板 + 本场数据窗口」——24H 标签里的资金费累计和随面板截断改变求和次序，截断后的面板上重算的标签与落盘的 ``y_true``
  有约四成的行差在最后一位，「逐一相同」无法精确成立；源世界上重算的标签与落盘时逐位相同。
* **AI 腿的 Regime 序列**（:func:`ai_regime`）：``trading.regime_scale_mode`` 打开时由 :func:`src.indep_ai.pipeline.load_regime` 读 Batch 2 市场级面板
  生成与 AI 腿稠密面板同一小时轴的序列（关闭时 ``None``）。

跨支柱轧差与触价撮合模型本身在 :mod:`src.joint.quad_pillar`（账户与引擎探针）。
"""
from __future__ import annotations

import copy
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..indep_ai import backtester as bt
from ..indep_ai import pipeline as ai
from . import quad_pillar as qp

GROUP_GATE_KEYS: tuple[str, ...] = ("data.start", "folds.fit_start", "folds.oos_start", "folds.n_folds")  # K18：尾部子窗允许与源不同的四个键（见模块文档）
GROUP_MODE = "ensemble_group_tail_subwindow"
VARIANT_TOL = 1e-12  # 回放世界 ↔ 源世界：标签与波动率只允许的浮点尾差（与阶段十二-B 修订 3 的 quad_pipeline.VARIANT_TOL 同值，测试核对）


def sha256_of(path: Path) -> str:
    """文件内容的 SHA-256（十六进制；分块读，组级预测文件有几十 MB）。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pop_phase24_keys(cfg: dict[str, Any]) -> tuple[dict[str, Any], bool, str]:
    """取出 ``carry.account.internal_netting`` 与 ``cost.maker_fill_model`` 并校验；返回 ``(去掉这两个键的配置副本, 是否轧差, maker 档撮合模型)``。

    原配置字典不被改动（快照里写的仍是运行时读到的原始配置）。两个键缺省即关闭。"""
    out = copy.deepcopy(cfg)
    account = out.get("carry", {}).get("account") if isinstance(out.get("carry"), dict) else None
    netting = account.pop("internal_netting", False) if isinstance(account, dict) else False
    if not isinstance(netting, bool):
        raise ValueError(f"carry.account.internal_netting 只能是 true / false，得到 {netting!r}")
    cost = out.get("cost")
    model = cost.pop("maker_fill_model", qp.MAKER_IDEAL) if isinstance(cost, dict) else qp.MAKER_IDEAL
    if model not in qp.MAKER_FILL_MODELS:
        raise ValueError(f"cost.maker_fill_model 只能是 {qp.MAKER_FILL_MODELS} 之一，得到 {model!r}")
    return out, netting, model


def _months_between(later: datetime, earlier: datetime) -> int:
    return (later.year - earlier.year) * 12 + (later.month - earlier.month)


def tail_subwindow(cfg_ai: dict[str, Any], params: ai.AiParams, source: Path, *, smoke: bool) -> dict[str, Any]:
    """K18 第一道闸：本场 AI 段必须是源运行配置的**尾部子窗**。返回 ``{"fold_offset", ...}``（本场第 k 折 = 源第 ``k + fold_offset`` 折）。

    六段逐键相同由 :func:`src.indep_ai.pipeline.check_reuse_config` 判定，判定的对象是「本场配置把四个允许不同的键换成源配置取值」的复原配置——
    它与源逐键相同，就说明本场与源之间除这四个键外没有任何差别。尾部关系另要求：本场 ``data.start`` 不早于源、``folds.fit_start == data.start``、
    折号偏移是 ``test_months`` 的整数倍、末折对齐（``n_folds + fold_offset`` 等于源的折数）、样本外终点相同。"""
    theirs_raw = ai._source_config(source)
    restored = copy.deepcopy(cfg_ai)
    if params.folds.fit_start != params.data_start:
        raise ValueError(f"group_preds_mode 拒绝：尾部子窗的 folds.fit_start（{params.folds.fit_start}）必须等于 data.start（{params.data_start}）")
    for section, key in (("data", "start"), ("folds", "fit_start"), ("folds", "oos_start"), ("folds", "n_folds")):
        theirs = theirs_raw.get(section) or {}
        if key in theirs:
            restored.setdefault(section, {})[key] = copy.deepcopy(theirs[key])
        else:
            restored.get(section, {}).pop(key, None)
    ai.check_reuse_config(ai.load_params(restored, run_id="reuse_source"), source, smoke=smoke)
    theirs = ai.load_params(theirs_raw, run_id="reuse_source")
    mine = params
    months = _months_between(mine.folds.oos_start, theirs.folds.oos_start)
    step = int(mine.folds.test_months)
    offset, remainder = divmod(months, step)
    problems = []
    if mine.data_start < theirs.data_start:
        problems.append(f"data.start（{mine.data_start}）早于源运行（{theirs.data_start}），不是尾部子窗")
    if months < 0 or remainder:
        problems.append(f"folds.oos_start（{mine.folds.oos_start}）与源运行（{theirs.folds.oos_start}）相差 {months} 个自然月，不是 test_months = {step} 的整数倍")
    if int(mine.folds.n_folds) + offset != int(theirs.folds.n_folds):
        problems.append(f"折数不对齐：本场 {mine.folds.n_folds} 折 + 偏移 {offset} ≠ 源 {theirs.folds.n_folds} 折")
    if mine.folds.oos_end != theirs.folds.oos_end:
        problems.append(f"folds.oos_end（{mine.folds.oos_end}）与源运行（{theirs.folds.oos_end}）不同，不是尾部子窗")
    if problems:
        raise ValueError(f"group_preds_mode 拒绝：{source.as_posix()} 不是本场预测源的尾部子窗：" + "；".join(problems))
    return {
        "fold_offset": int(offset), "source_run_id": theirs.run_name, "source_data_start": theirs.data_start.isoformat(),
        "source_window": [theirs.folds.oos_start.isoformat(), theirs.folds.oos_end.isoformat()], "source_n_folds": int(theirs.folds.n_folds),
        "allowed_differences": list(GROUP_GATE_KEYS),
    }


def group_predictions(
    replay_world: ai.World, source: Path, *, fold_offset: int, n_folds: int, expected_sha256: dict[str, str] | None, smoke: bool, window: list[str],
) -> tuple[dict[str, bt.Predictions], list[dict[str, Any]], dict[str, Any]]:
    """K18 第二道闸：用**源运行自己的数据世界**过 AI 线既有的组级复用闸，再取尾部折并核对它与回放世界逐行同构。

    返回 ``(各集成组的样本外预测, 集成分组登记, 来源登记)``。任何一项不符立即报错拒绝。

    闸世界取源运行的配置（源面板 + 源窗口、源折数）而不是「源面板 + 本场数据窗口」：24H 标签里的资金费累计和随面板截断改变求和次序，
    截断后的面板上重算的标签与落盘的 ``y_true`` 有约四成的行差在最后一位（相对 ``1e-15``），「逐一相同」无法精确成立；源世界重算的标签与
    落盘时逐位相同，:func:`src.indep_ai.pipeline.load_reused_groups` 的精确核对（主键对齐、``y_true`` 相等、预测与波动有限、集成员诊断完整、
    Batch 2 面板身份）因此原样适用（登记文末的勘误）。尾部折与回放世界（AI 腿实际读的规则三腿面板）的核对：本样本外窗口的每一折，回放世界的
    测试行与源世界对应折（``k + fold_offset``）的测试行在 ``(决策时点下标, 合约下标, 折号)`` 上逐行相同（整数键，精确），标签与波动率只允许
    ``VARIANT_TOL`` 以内的浮点尾差（与阶段十二-B 修订 3 的 :func:`variant_world_check` 同一容差）。"""
    theirs = ai.load_params(ai._source_config(source), run_id="reuse_source")  # 源运行自己的配置：面板、窗口、折数都与落盘时相同
    if theirs.ensemble_groups is None:
        raise ValueError("group_preds_mode 只支持声明了 run.ensemble_groups 的预测源（单模型运行没有 predictions_g<组>.parquet）")
    for rep in theirs.repetitions:
        path = source / f"predictions_{rep}.parquet"
        if not path.exists():
            raise ValueError(f"group_preds_mode 拒绝：{source.as_posix()} 里缺少 {path.name}")
    digests = {rep: sha256_of(source / f"predictions_{rep}.parquet") for rep in theirs.repetitions}
    if expected_sha256:
        for rep, digest in expected_sha256.items():
            if rep not in digests:
                raise ValueError(f"group_preds_mode 拒绝：ai.reuse_preds_sha256 里的组代号 {rep!r} 不是预测源的集成组 {list(digests)}")
            if digest != digests[rep]:
                raise ValueError(f"group_preds_mode 拒绝：predictions_{rep}.parquet 的 SHA-256 与配置钉的期望值不符（实际 {digests[rep]}，期望 {digest}）")
    gate_world = ai.build_world(theirs, smoke=smoke)
    groups, reuse_info = ai.load_reused_groups(gate_world, theirs, source, smoke=smoke)  # 源世界上的精确核对（AI 线既有的第二道闸）
    source_table = gate_world.table
    offset = int(fold_offset)
    if offset + int(n_folds) != len(gate_world.folds):
        raise ValueError(f"group_preds_mode 拒绝：折号偏移 {offset} + 本场 {n_folds} 折 ≠ 源 {len(gate_world.folds)} 折")
    table, codes = replay_world.table, replay_world.codes
    tests = [ai.split_indices(table, codes, k)[2] for k in range(int(n_folds))]
    rows = np.concatenate(tests) if tests else np.zeros(0, dtype=np.int64)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int64) for k, part in enumerate(tests)]) if tests else np.zeros(0, dtype=np.int64)
    predictions: dict[str, bt.Predictions] = {}
    counts: dict[str, int] = {}
    for rep in theirs.repetitions:
        item = groups[rep]
        source_rows, source_fold = np.asarray(item["rows"]), np.asarray(item["fold_ids"]).astype(np.int64)
        keep = source_fold >= offset
        tail_rows, tail_fold = source_rows[keep], source_fold[keep]
        problems: list[str] = []
        # 两个世界的合约下标 / 小时下标各自相对自己的面板（源面板从 2020 年铺起、回放面板从规则三腿的读取起点铺起）：比较的是合约名与时刻
        shift = (table.start - source_table.start).total_seconds() / 3600.0
        if tail_rows.size != rows.size:
            problems.append(f"尾部 {n_folds} 折的行数 {tail_rows.size:,} ≠ 回放世界的样本外币种窗口数 {rows.size:,}")
        elif not (
            shift.is_integer() and shift >= 0.0
            and np.array_equal(source_table.hour_idx[tail_rows].astype(np.int64) - int(shift), table.hour_idx[rows])
            and np.array_equal(np.asarray(source_table.symbols)[source_table.symbol_idx[tail_rows]], np.asarray(table.symbols)[table.symbol_idx[rows]])
            and np.array_equal(tail_fold, fold_ids + offset)
        ):
            problems.append("尾部各折测试段的 (决策时点, 合约, 折号) 与回放世界逐行不相同")
        else:
            for name, mine, theirs_values in (("24H 标签", table.y[rows], source_table.y[tail_rows]), ("波动率", table.sigma_day[rows], source_table.sigma_day[tail_rows])):
                gap = np.abs(np.nan_to_num(mine, nan=0.0) - np.nan_to_num(theirs_values, nan=0.0))
                missing = np.isnan(mine) != np.isnan(theirs_values)
                if bool(missing.any()) or bool((gap > VARIANT_TOL).any()):
                    problems.append(f"回放世界与源世界的{name}不一致（最大偏差 {float(gap.max()) if gap.size else 0.0:.3e}，缺失不一致 {int(missing.sum())} 行）")
        if problems:
            raise ValueError(f"group_preds_mode 拒绝：predictions_{rep}.parquet 的尾部子窗未通过核对：" + "；".join(problems))
        predictions[rep] = bt.Predictions(table.hour_idx[rows], table.symbol_idx[rows], np.asarray(item["pred"])[keep], table.sigma_day[rows])
        counts[rep] = int(source_rows.size)
    registered = [
        {
            "id": rep, "seeds": list(group), "n_predictions": int(rows.size), "n_predictions_source": counts[rep],
            "members": [
                {"seed": int(member["seed"]), "source": member.get("source"), "n_predictions": member.get("n_predictions"), "rank_ic": member.get("rank_ic")}
                for member in groups[rep]["member_info"]
            ],
        }
        for rep, group in zip(theirs.repetitions, theirs.ensemble_groups, strict=True)
    ]
    info = {
        "mode": GROUP_MODE, "dir": reuse_info["dir"], "run_id": reuse_info["run_id"], "created_at": reuse_info["created_at"],
        "config_sections": list(ai.REUSE_SECTIONS), "allowed_differences": list(GROUP_GATE_KEYS), "fold_offset": offset,
        "n_folds": int(n_folds), "n_folds_source": len(gate_world.folds), "window": list(window),
        "gate_world": "源运行自己的数据世界（源面板 + 源窗口 + 源折数）：AI 线既有的组级复用闸 load_reused_groups 在它上面精确核对",
        "n_predictions_per_group": int(rows.size), "n_predictions_per_group_source": counts, "granularity": "ensemble_group",
        "variant_tol": VARIANT_TOL, "sha256": digests, "sha256_pinned": bool(expected_sha256),
        "checked": [
            "源配置的六段（本场只允许 data.start / folds.fit_start / folds.oos_start / folds.n_folds 不同；tail_subwindow）",
            "源世界上的组级复用闸：主键逐条对齐、y_true 逐一相同、预测与波动全部有限、集成员逐折训练诊断完整、Batch 2 面板身份（load_reused_groups）",
            "尾部各折测试段的 (决策时点, 合约, 折号) 与回放世界逐行相同", "回放世界与源世界的标签 / 波动率只差浮点尾差（<= variant_tol）",
            "组级文件 SHA-256" + ("（与配置钉的期望值逐个核对）" if expected_sha256 else "（登记）"),
        ],
    }
    return predictions, registered, info

def ai_regime(params: ai.AiParams, dense: Any, *, smoke: bool) -> tuple[Any, dict[str, Any] | None]:
    """AI 腿的因果 Regime 缩放序列（``trading.regime_scale_mode`` 打开时由 AI 线的 :func:`load_regime` 生成，与 AI 腿稠密面板同一小时轴）；关闭时 ``(None, None)``。"""
    if params.rules.regime_scale_mode == bt.REGIME_OFF:
        return None, None
    return ai.load_regime(dense, params, smoke=smoke)


__all__ = [
    "GROUP_GATE_KEYS", "GROUP_MODE", "VARIANT_TOL", "ai_regime", "group_predictions", "pop_phase24_keys", "sha256_of", "tail_subwindow",
]
