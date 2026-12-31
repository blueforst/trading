"""【独立 AI 线 · 公共底座】与具体阶段无关的评估工具（阶段十七-ENG 从 :mod:`src.indep_ai.compare_p9` 抽出，零行为改动）。

这里只有各阶段的横向对比模块共用的只读工具：

* **入库汇总读取与完整性校验**：:func:`_read_summary`、:func:`load_ai_run`、:func:`_p11_public` 与训练耗时 / 显存诊断；
* **循环区块配对 Bootstrap**：:func:`block_bootstrap`、:func:`paired_block_bootstrap`、:func:`_paired_boot`（10 天循环区块、10,000 次、
  种子 20261215、90% 区间）及共同日期对齐 :func:`align_series`；
* **G2 六项核心门槛的纯函数判定**：:func:`g2_core_checks`（阶段十四规格书 5.2 的六项，阶段十五 / 十六 / 十七沿用）；
* **统计与跨组汇总**：日收益 / 月收益 / 回撤段、种子组统计、切片统计与跨组中位数；
* **Markdown 表格格式化**：带符号、占位、区间与中位数的单元格渲染；
* **DSR 评估（re-export）**：:mod:`src.indep_ai.dsr` 里与阶段无关的评估函数（:func:`probabilistic_sharpe_ratio`、:func:`expected_max_sharpe`、
  :func:`effective_num_trials`、:func:`deflated_sharpe_ratio`、:func:`sharpe_moments`、:func:`summarize_dev_trial_pool`）原样转出，
  ``compare_p9`` 同步 re-export；扫描与报告逻辑只住在 ``dsr`` 模块里。

分支隔离：本模块与 :mod:`src.indep_ai.compare_p9` 受同一条双向 AST 隔离约束——字符串常量里不得出现其他分支、组合层与
``outputs/`` 的路径记号（读纯规则实验本地逐日净值的例外只留在 ``compare_p9``）；本模块不导入 ``compare_p9``。
:mod:`src.indep_ai.compare_p9` 把这里全部名字原样 re-export，既有的 ``compare_p9.<名字>`` 导入路径与行为不变。
"""
from __future__ import annotations

import hashlib
import json
import os
import math
import re
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any
import numpy as np
import polars as pl

from ..config import DEV_SEALED_FROM, REPO_ROOT, UTC
from . import backtester as bt
from .dsr import (  # noqa: F401  DSR 评估：与阶段无关的评估函数原样 re-export（dsr 不反向导入本模块）
    deflated_sharpe_ratio,
    effective_num_trials,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_moments,
    summarize_dev_trial_pool,
)
from .report import fmt, jsonable, span


AI_DIR = "reports/indep_ai"


GATE_1_STATUSES: tuple[str, ...] = ("passed", "failed", "unknown")


GATE_1_LABELS = {"passed": "通过", "failed": "未通过", "unknown": "未知"}


DASH = "-"


LEVELS: tuple[tuple[str, float | str], ...] = (
    ("0.0500%", 0.0005), ("0.0800%", 0.0008), ("0.1000%", 0.001), ("0.1500%", 0.0015), ("maker", "maker"),
)


LEVEL_LABELS = {"0.0500%": "0.05%", "0.0800%": "0.08%（基准）", "0.1000%": "0.10%", "0.1500%": "0.15%", "maker": "Maker"}


BASE_TAG, STRESS_TAG = "0.0800%", "0.1000%"


NAV_COLUMN = "portfolio_0.0008"  # 本地逐日净值里的基准成本档


BLOCK_DAYS, BOOT_B, BOOT_SEED, BOOT_CONFIDENCE = 10, 1000, 42, 0.90  # 规格书 4.3：10 天区块、B = 1000、种子 42


SEED_KEYS = ("sharpe", "ann_return", "ann_vol", "max_drawdown", "max_drawdown_hourly", "calmar", "worst_month")


TRAIN_KEYS = ("fold", "best_epoch", "n_epochs", "val_loss", "seconds", "peak_gpu_mb", "peak_rss_mb")


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def _read_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少实验汇总: {path}（该实验尚未运行，或 run_id 不符）")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("smoke"):
        raise ValueError(f"{path} 的汇总来自冒烟测试（合成数据），不能进入对比报告")
    return summary


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def _signed(value: Any, render) -> str:
    """带正号的差值文本：``+0.16`` / ``-0.63%``。"""
    return DASH if _blank(value) else ("+" if value > 0 else "") + render(value)


def _gap(left: Any, right: Any) -> Any:
    return None if _blank(left) or _blank(right) else left - right


def _plain(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _clock(value: Any) -> str:
    return datetime.fromisoformat(str(value)).astimezone(UTC).isoformat()


def _month_returns(dates: list[str], nav: np.ndarray) -> dict[str, float]:
    """逐月复利收益：当月最后一个净值 / 上月最后一个净值 − 1（首月的上期净值取初始净值 1）。"""
    out: dict[str, float] = {}
    base, start = 1.0, 0
    for i in range(1, len(dates) + 1):
        if i == len(dates) or dates[i][:7] != dates[start][:7]:
            out[dates[start][:7]] = float(nav[i - 1] / base - 1.0)
            base, start = float(nav[i - 1]), i
    return out


def _daily_returns(nav: np.ndarray) -> np.ndarray:
    return nav / np.concatenate(([1.0], nav[:-1])) - 1.0


def _drawdown_episode(nav: np.ndarray) -> tuple[int, int, float]:
    """日线最大回撤的峰值日、谷值日（下标）与深度。"""
    trough = int(np.argmin(nav / np.maximum.accumulate(nav) - 1.0))
    return int(np.argmax(nav[: trough + 1])), trough, float(nav[trough] / nav[: trough + 1].max() - 1.0)


DEV_END_DATE = DEV_SEALED_FROM.date() - timedelta(days=1)  # 开发与内部验证池的右端 2026-05-31


class SealedSourceError(RuntimeError):
    """来源的登记窗口或内容越过了开发窗右端 ``2026-05-31``（封存起点 ``2026-06-01`` 之前一天）：按封存红线拒绝使用。
    ``code`` 是证据代号：``late_last_date``（末日越界）/ ``middle_date``（中段夹着窗外日期）/ ``sealed``（登记窗口越界）。"""

    def __init__(self, message: str, *, code: str = "sealed") -> None:
        super().__init__(message)
        self.code = code


SEALED_DATE_CODES: tuple[str, ...] = ("late_last_date", "middle_date")  # 日期向量越过开发窗右端的两种证据代号


def date_vector_problems(dates: Sequence[str], dev_end: date) -> dict[str, Any]:
    """逐日净值完整日期向量的核验（阶段二十二-FIX 返工 05；只看日期列，不碰任何净值数值）：返回 ``{"ok": bool, "code": …, "reason": …, …}``。

    * ``late_last_date`` / ``middle_date``：最后一个日期、或中段任何一个日期晚于 ``dev_end``——事后取日期交集也消不掉前一日净值带来的污染，一律拒绝；
    * ``dates``：日期非空、可识别且严格逐日连续（无重复、无缺口、不乱序）。"""
    if not dates:
        return {"ok": False, "code": "dates", "reason": "逐日净值没有日期"}
    try:
        parsed = [date.fromisoformat(str(day)) for day in dates]
    except ValueError as error:
        return {"ok": False, "code": "dates", "reason": f"逐日净值的日期列无法识别：{error}"}
    n = len(parsed)
    if parsed[-1] > dev_end:
        return {"ok": False, "code": "late_last_date", "reason": f"late_last_date：逐日净值的最后一个日期 {dates[-1]} 越过开发窗右端 {dev_end}：拒绝读取"}
    outside = [day for day in parsed[:-1] if day > dev_end]
    if outside:
        return {"ok": False, "code": "middle_date", "reason": f"middle_date：逐日净值的中段有 {len(outside)} 个日期越过开发窗右端 {dev_end}（如 {outside[0]}）：拒绝读取，严禁事后取日期交集"}
    gaps = [index for index in range(1, n) if (parsed[index] - parsed[index - 1]).days != 1]
    if gaps:
        return {"ok": False, "code": "dates", "reason": f"逐日净值的日期不连续 / 重复 / 乱序（第 {gaps[0]} 个：{dates[gaps[0] - 1]} → {dates[gaps[0]]}）"}
    return {"ok": True, "code": "", "reason": "", "n_days": n, "first": str(dates[0]), "last": str(dates[-1])}


def daily_nav_problems(dates: Sequence[str], nav: np.ndarray, dev_end: date) -> dict[str, Any]:
    """:func:`date_vector_problems` 加上净值本身（阶段二十二-FIX 返工 05）：净值与日期等长、全部有限且为正；样本数与首末日期随 ``ok`` 一起返回。"""
    verdict = date_vector_problems(dates, dev_end)
    if not verdict["ok"]:
        return verdict
    if len(nav) != verdict["n_days"]:
        return {"ok": False, "code": "dates", "reason": f"逐日净值的日期 {verdict['n_days']} 个、净值 {len(nav)} 个：长度不一致"}
    values = np.asarray(nav, dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        return {"ok": False, "code": "nav", "reason": "逐日净值里有非有限或不为正的值"}
    return verdict


def csv_date_bounds(path: Path) -> tuple[str, str]:
    """一份逐日净值 CSV 首末数据行的日期（``YYYY-MM-DD``）：只做有界的二进制读取——表头一行、首行与末行各只保留日期列的 10 个字节
    （末行从文件尾逐字节回扫到行首），不解析任何净值数值。空文件或日期列无法识别即报错。"""
    with path.open("rb") as handle:
        header = handle.readline()
        if not header.strip():
            raise ValueError(f"{path.as_posix()} 没有表头，物理时间边界无法核验")
        first = handle.read(10)
        size = handle.seek(0, 2)
        position = size
        while position > 0:
            position -= 1
            handle.seek(position)
            if handle.read(1) not in (b"\n", b"\r"):
                break
        end = position + 1
        while position > 0:
            position -= 1
            handle.seek(position)
            if handle.read(1) in (b"\n", b"\r"):
                position += 1
                break
        handle.seek(position)
        last = handle.read(min(10, end - position))
    bounds = []
    for text in (first, last):
        try:
            bounds.append(date.fromisoformat(text.decode("ascii").strip()).isoformat())
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(f"{path.as_posix()} 的日期列 {text!r} 无法识别，物理时间边界无法核验") from error
    return bounds[0], bounds[1]


def _daily_nav(path: Path, summary: dict[str, Any]) -> dict[str, Any] | None:
    """一场纯规则实验的本地逐日净值（基准成本档），与入库汇总交叉核对；文件不在时返回 None。读任何净值之前先核验文件的物理时间边界
    （:func:`csv_date_bounds`）：首末数据行都在 ``2026-05-31`` 及之前才打开，越过封存起点即抛 :class:`SealedSourceError`。"""
    if not path.exists():
        return None
    first, last = csv_date_bounds(path)
    if date.fromisoformat(first) > DEV_END_DATE or date.fromisoformat(last) > DEV_END_DATE:
        raise SealedSourceError(f"{path.as_posix()} 的物理时间边界 {first} ~ {last} 越过开发窗右端 {DEV_END_DATE}：拒绝读取（封存红线）", code="late_last_date")
    # 返工 05：完整日期向量，不只看首末两行。先只读日期列——中段夹着窗外日期的文件（首末两行都看不出来）在这里拒绝，净值数值一个都不解析。
    dates = [str(day) for day in pl.read_csv(path, columns=["date"])["date"].to_list()]
    verdict = date_vector_problems(dates, DEV_END_DATE)
    if not verdict["ok"]:
        if verdict["code"] in SEALED_DATE_CODES:
            raise SealedSourceError(f"{path.as_posix()}：{verdict['reason']}", code=verdict["code"])
        raise ValueError(f"{path.as_posix()} {verdict['reason']}，不能用作参照")
    frame = pl.read_csv(path, columns=["date", NAV_COLUMN])
    nav = frame[NAV_COLUMN].to_numpy().astype(float)
    verdict = daily_nav_problems(dates, nav, DEV_END_DATE)
    if not verdict["ok"]:
        raise ValueError(f"{path.as_posix()} {verdict['reason']}，不能用作参照")
    metrics, window = summary["metrics"], summary["window"]
    end = 1.0 + float(metrics["total_return"])
    if len(nav) != int(window["n_days"]) or abs(float(nav[-1]) - end) > 1e-9:
        raise ValueError(f"{path.as_posix()} 与入库汇总对不上（天数 {len(nav)} vs {window['n_days']}；期末净值 {nav[-1]!r} vs {end!r}）")
    return {"dates": dates, "nav": nav}


# --------------------------------------------------------------------------------------
# Part A 报告
# --------------------------------------------------------------------------------------
def _ratio(part: Any, whole: Any) -> Any:
    return None if _blank(part) or _blank(whole) or whole == 0 else part / whole


# --------------------------------------------------------------------------------------
# Part B 读取与统计
# --------------------------------------------------------------------------------------
def load_ai_run(code: str, run_id: str, root: Path) -> dict[str, Any]:
    """一组 AI 模型的入库汇总：3 种子中位 / 区间、5 档成本、6 相位、逐种子指标、逐折训练诊断与基准档日收益序列。"""
    summary = _read_summary(root / AI_DIR / run_id / "summary.json")
    order = [str(tag) for tag in summary["cost"]["order"]]
    seeds = [str(seed) for seed in summary["seeds"]]
    runs = summary["runs"]
    base_tag = str(summary["cost"]["base_tag"])
    daily = {}
    for seed in seeds:
        level = runs[seed]["levels"][base_tag]
        returns = np.asarray(level["daily_returns"], dtype=float)
        if abs(bt.sharpe_of(returns) - float(level["metrics"]["sharpe"])) > 1e-9:  # 入库的日收益必须复现入库的净夏普
            raise ValueError(f"{run_id} 种子 {seed} 的基准档日收益序列与入库净夏普对不上，不能用于相关性与重采样")
        daily[seed] = ([str(day) for day in level["daily_dates"]], [float(value) for value in returns])
    return {
        "code": code, "run_id": run_id, "label": summary["model"]["label"], "kind": summary["model"]["kind"],
        "n_params": summary["model"]["n_params"], "detail": summary["model"]["detail"],
        "seeds": seeds, "median_seed": str(summary["median_seed"]), "window": dict(summary["window"]),
        "base_tag": str(summary["cost"]["base_tag"]),
        "levels": {tag: summary["aggregate"]["levels"][tag] for tag in order},
        "phases": {str(hour): summary["aggregate"]["phases"][str(hour)] for hour in summary["phase_order"]},
        "diagnostics": summary["aggregate"]["diagnostics"], "yearly": summary["aggregate"]["yearly"],
        "seed_levels": {
            seed: {tag: {key: runs[seed]["levels"][tag]["metrics"].get(key) for key in SEED_KEYS} for tag in order} for seed in seeds
        },
        "seed_net": {seed: runs[seed]["levels"][base_tag]["pnl"].get("net") for seed in seeds},  # 基准档净损益（含期末浮动）：集中度占比的分母
        "training": {
            seed: [{key: fold.get(key) for key in TRAIN_KEYS} for fold in runs[seed]["training"]["folds"]] for seed in seeds
        },
        "daily": daily,
    }


def align_series(series: dict[str, tuple[list[str], list[float]]]) -> tuple[list[str], dict[str, np.ndarray]]:
    """把多条日收益序列对齐到共同日期（取交集，按日期升序）。"""
    common: set[str] | None = None
    for dates, _ in series.values():
        common = set(dates) if common is None else common & set(dates)
    if not common:
        raise ValueError("各条日收益序列没有共同日期")
    order = sorted(common)
    out: dict[str, np.ndarray] = {}
    for name, (dates, values) in series.items():
        position = {day: i for i, day in enumerate(dates)}
        out[name] = np.asarray(values, dtype=float)[[position[day] for day in order]]
    return order, out


def correlation_matrix(returns: dict[str, np.ndarray]) -> dict[str, dict[str, float | None]]:
    """日收益的 Pearson 相关系数矩阵（对角线记 null）。"""
    out: dict[str, dict[str, float | None]] = {}
    for left, values in returns.items():
        out[left] = {}
        for right, other in returns.items():
            if left == right:
                out[left][right] = None
                continue
            value = float(np.corrcoef(values, other)[0, 1])
            out[left][right] = None if not math.isfinite(value) else value
    return out


def _block_sharpes(values: np.ndarray, index: np.ndarray, n_boot: int) -> np.ndarray:
    """一条日收益序列在每个重采样样本上的净夏普（与 :func:`src.indep_ai.backtester.sharpe_of` 同一公式；样本标准差为 0 的重采样记 NaN）。
    阶段九的 :func:`block_bootstrap` 与阶段十的 :func:`paired_block_bootstrap` 共用它：两侧各只有 1 个种子时，两者的差值区间逐位相同。"""
    sample = values[index]
    std = sample.std(axis=1, ddof=1)
    return np.divide(sample.mean(axis=1), std, out=np.full(n_boot, np.nan), where=std > 0) * math.sqrt(365.0)


def block_bootstrap(
    returns: dict[str, np.ndarray], *, block_days: int = BLOCK_DAYS, n_boot: int = BOOT_B, seed: int = BOOT_SEED,
    confidence: float = BOOT_CONFIDENCE,
) -> dict[str, Any]:
    """共同日期的循环区块重采样（口径见模块文档）：每次有放回抽 ``ceil(n / block_days)`` 个连续日期区块（首尾相接），
    截回 ``n`` 天后对每条序列重算净夏普；所有序列共用同一组区块。返回各序列净夏普的置信区间与每一对序列的净夏普差。"""
    names = list(returns)
    n = len(returns[names[0]])
    if n < 2 or any(len(values) != n for values in returns.values()):
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    index = _block_index(n, block_days, n_boot, seed)
    alpha = (1.0 - confidence) / 2.0
    sharpe, level = {}, {}
    for name, values in returns.items():
        sharpe[name] = _block_sharpes(values, index, n_boot)
        level[name] = {"point": bt.sharpe_of(values), **_interval(sharpe[name], alpha)}
    diffs = {}
    for left, right in combinations(names, 2):
        bounds = _interval(sharpe[left] - sharpe[right], alpha)
        low, high = bounds["ci_low"], bounds["ci_high"]
        diffs[f"{left}|{right}"] = {
            "left": left, "right": right, "point": level[left]["point"] - level[right]["point"],
            "ci_low": low, "ci_high": high, "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
        }
    return {
        "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence, "levels": level, "diffs": diffs,
    }


def _interval(values: np.ndarray, alpha: float) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"ci_low": None, "ci_high": None}
    return {"ci_low": float(np.quantile(finite, alpha)), "ci_high": float(np.quantile(finite, 1.0 - alpha))}


# --------------------------------------------------------------------------------------
# 预登记裁决（规格书第 5.2 节，运行前锁定；这里只做判定，不含任何可调口径）
# --------------------------------------------------------------------------------------
def _median(model: dict[str, Any], tag: str, group: str, key: str) -> Any:
    return ((model["levels"][tag].get(group) or {}).get(key) or {}).get("median")


def _two(value: Any) -> str:
    return fmt(value, 2)


def _four(value: Any) -> str:
    return fmt(value, 4)


def _cell(model: dict[str, Any], tag: str, group: str, key: str, render) -> str:
    """``中位 [min, max]``；汇总里没有这一项时记 -。"""
    return span((model["levels"][tag].get(group) or {}).get(key), render)


def _gate_text(gate_1: str, gate_1_note: str) -> str:
    return f"{GATE_1_LABELS[gate_1]}（{gate_1}{'；' + gate_1_note if gate_1_note else ''}）"


REPORT_VERSION_FILE = "comparison.version.json"  # 配对元信息 / 版本指针：report_version + json_sha256 + markdown_sha256（二次返工 V2-P1-3）


def _publish_lock(out_dir: Path) -> Any:
    """报告目录的发布锁（同目录互斥），锁文件放在 ``outputs/_report_locks/`` 下（按目录路径取摘要命名，不往入库的报告目录里留锁文件）；
    锁本体复用写格的 ``exclusive_lock``（延迟导入：``cells`` 反向依赖 ``pipeline``，不能在本模块顶层导入）。"""
    from . import cells as ce

    digest = hashlib.sha256(os.path.normcase(str(out_dir.resolve())).encode("utf-8")).hexdigest()[:16]
    return ce.exclusive_lock(Path(REPO_ROOT) / ce.LOCAL_ROOT / "_report_locks" / f"{digest}.lock", who=f"write_report[{out_dir.name}]")


def verify_report_pair(out_dir: Path) -> dict[str, Any]:
    """核验一份已发布报告的两个文件是否属于同一次发布：版本指针 ``comparison.version.json`` 在时，``comparison.json`` / ``comparison.md`` 的 SHA-256
    必须都与它相同（``paired`` 为真 / 假）；指针不在（历史报告）时 ``pointer`` 为假、``paired`` 为 ``None``——如实说「无从核对」，不假称一致。"""
    pointer = out_dir / REPORT_VERSION_FILE
    if not pointer.is_file():
        return {"pointer": False, "paired": None, "report_version": None}
    try:
        record = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {"pointer": True, "paired": False, "error": f"版本指针读不出（{error}）"}
    paired = True
    for name, key in (("comparison.json", "json_sha256"), ("comparison.md", "markdown_sha256")):
        path = out_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record.get(key):
            paired = False
    return {"pointer": True, "paired": paired, "report_version": record.get("report_version"), "published_at": record.get("published_at")}


def write_report(report: dict[str, Any], out_dir: Path) -> Path:
    """写一张报告的 ``comparison.md`` / ``comparison.json``，返回 Markdown 的路径（阶段三十三 P0-3：先写临时文件再 os.replace 原子替换，
    读方永远不会看到半截的报告）。

    二次返工 V2-P1-3：整次发布在同目录发布锁下进行；两份临时文件写完先各算 SHA-256，先替换 JSON、再替换 Markdown——第二步失败即把 JSON
    回滚到上一版（没有上一版就删掉），不留「新 JSON + 旧 Markdown」的撕裂态；最后原子写入版本指针 :data:`REPORT_VERSION_FILE`
    （``report_version`` / ``json_sha256`` / ``markdown_sha256``），:func:`verify_report_pair` 据此核验两个文件属于同一次发布。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_text, json_text = report["markdown"], json.dumps(jsonable(report["data"]), ensure_ascii=False, indent=2)
    md_sha, json_sha = hashlib.sha256(md_text.encode("utf-8")).hexdigest(), hashlib.sha256(json_text.encode("utf-8")).hexdigest()
    with _publish_lock(out_dir):
        md_tmp, json_tmp = out_dir / f"comparison.md.{os.getpid()}.writing", out_dir / f"comparison.json.{os.getpid()}.writing"
        md_target, json_target = out_dir / "comparison.md", out_dir / "comparison.json"
        previous_tmp = out_dir / f"comparison.json.{os.getpid()}.previous"
        try:
            md_tmp.write_text(md_text, encoding="utf-8", newline="\n")
            json_tmp.write_text(json_text, encoding="utf-8", newline="\n")
            if json_target.is_file():
                previous_tmp.write_bytes(json_target.read_bytes())  # 上一版 JSON 留一份，第二步失败时原子换回去
            os.replace(json_tmp, json_target)
            try:
                os.replace(md_tmp, md_target)
            except BaseException:
                if previous_tmp.is_file():
                    os.replace(previous_tmp, json_target)
                else:
                    json_target.unlink(missing_ok=True)
                raise
        finally:
            for tmp in (md_tmp, json_tmp, previous_tmp):
                tmp.unlink(missing_ok=True)
        version = {"report_version": hashlib.sha256(f"{json_sha}:{md_sha}".encode("ascii")).hexdigest()[:16], "json_sha256": json_sha, "markdown_sha256": md_sha,
                   "published_at": datetime.now(UTC).isoformat(timespec="seconds")}
        version_tmp = out_dir / f"{REPORT_VERSION_FILE}.{os.getpid()}.writing"
        version_tmp.write_text(json.dumps(version, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        os.replace(version_tmp, out_dir / REPORT_VERSION_FILE)
    return out_dir / "comparison.md"


# --------------------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------------------
def _seed_stats(values: Any) -> dict[str, Any]:
    """一组种子上的 ``{median, min, max, n}``（缺失值不参与；``n`` 是参与计算的种子数）。"""
    numbers = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not numbers:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(numbers)), "min": min(numbers), "max": max(numbers), "n": len(numbers)}


def _risk(model: dict[str, Any], tag: str, key: str, inner: str | None = None) -> dict[str, Any]:
    """逐种子的风控统计（盯市杠杆 / 目标杠杆 / 净敞口 / 波动缩放）在种子上的中位数与区间。"""
    blocks = (model["seed_risk"][seed][tag] for seed in model["seeds"])
    return _seed_stats(block[key] if inner is None else block[key].get(inner) for block in blocks)


def flat_stretch(series: dict[str, tuple[list[str], list[float]]]) -> dict[str, dict[str, Any]]:
    """一份逐种子日收益里的空仓期（只读描述）：样本外窗口开头连续为 0 的天数、首个非零日收益的日期、全窗口日收益为 0 的天数。
    日收益恰为 0 = 那一天没有持仓也没有成交；预测幅度低于开仓门槛时状态机不开仓，各场实际在市的日子可能不同。"""
    out: dict[str, dict[str, Any]] = {}
    for seed, (dates, returns) in series.items():
        values = np.asarray(returns, dtype=float)
        nonzero = np.flatnonzero(values != 0.0)
        first = int(nonzero[0]) if nonzero.size else int(values.size)
        out[seed] = {
            "leading_flat_days": first, "first_traded_day": dates[first] if nonzero.size else None,
            "flat_days": int((values == 0.0).sum()), "n_days": int(values.size),
        }
    return out


def _public(model: dict[str, Any]) -> dict[str, Any]:
    """进 comparison.json 的部分：不带逐种子日收益序列（大块明细留在入库汇总里）。"""
    return {key: value for key, value in model.items() if key not in ("daily", "series")}


# --------------------------------------------------------------------------------------
# 配对区块重采样、残差标签增益与 50/50 事前等波动拼合
# --------------------------------------------------------------------------------------
def _block_index(n: int, block_days: int, n_boot: int, seed: int) -> np.ndarray:
    """循环区块重采样的下标 ``[n_boot, n]``：每次有放回抽 ``ceil(n / block_days)`` 个连续 ``block_days`` 天的区块（首尾相接），截回 ``n`` 天。"""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, -(-n // block_days)))
    return ((starts[:, :, None] + np.arange(block_days)) % n).reshape(n_boot, -1)[:, :n]


def paired_block_bootstrap(
    left: dict[str, tuple[list[str], list[float]]], right: dict[str, tuple[list[str], list[float]]], *, block_days: int = BLOCK_DAYS,
    n_boot: int = BOOT_B, seed: int = BOOT_SEED, confidence: float = BOOT_CONFIDENCE,
) -> dict[str, Any]:
    """两条策略各若干个种子的日收益共用同一组循环区块：每次重采样对每条序列重算净夏普，再取「左侧种子中位数 − 右侧种子中位数」，
    置信区间取重采样分布的分位（区块口径与 :func:`block_bootstrap` 相同，统计量换成跨种子中位数之差）。点估计是两条策略各自
    跨种子中位净夏普之差，与入库汇总的口径一致。"""
    left_seeds, right_seeds = sorted(left), sorted(right)
    if not left_seeds or not right_seeds:
        raise ValueError("两侧都要有至少一个种子的日收益序列")
    source = {f"left:{s}": left[s] for s in left_seeds}
    source.update({f"right:{s}": right[s] for s in right_seeds})
    names = list(source)
    _, aligned = align_series(source)
    n, cut = aligned[names[0]].size, len(left_seeds)
    if n < 2:
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    index = _block_index(n, block_days, n_boot, seed)
    sharpe = np.vstack([_block_sharpes(aligned[name], index, n_boot) for name in names])  # [序列, 重采样]
    diff = np.median(sharpe[:cut], axis=0) - np.median(sharpe[cut:], axis=0)
    bounds = _interval(diff, (1.0 - confidence) / 2.0)
    left_point = float(np.median([bt.sharpe_of(aligned[name]) for name in names[:cut]]))
    right_point = float(np.median([bt.sharpe_of(aligned[name]) for name in names[cut:]]))
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence, "n_series": len(names),
        "left_sharpe": left_point, "right_sharpe": right_point, "point": left_point - right_point, "ci_low": low, "ci_high": high,
        "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
    }


def _nav_metrics(returns: np.ndarray, dates: list[str]) -> dict[str, Any]:
    """一条日收益序列的绩效（净值 = Π(1 + r)，锁定裁判层的指标定义；小时级回撤这里按日净值计算）。"""
    nav = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    metrics = bt.performance(
        [datetime.fromisoformat(day).date() for day in dates], nav, hourly_equity=nav, btc_ret={}, initial_equity=1.0, periods_per_year=365
    )
    return {key: metrics[key] for key in ("total_return", "ann_return", "ann_vol", "sharpe", "max_drawdown")}


# --------------------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------------------
def _risk_span(model: dict[str, Any], tag: str, key: str, digits: int = 3) -> str:
    return span(_risk(model, tag, key), lambda value: fmt(value, digits))


def _mark(ok: bool) -> str:
    return "达成" if ok else "未达成"


def _p11_public(model: dict[str, Any]) -> dict[str, Any]:
    """进 comparison.json 的部分：不带逐种子日收益序列，也不带附录重放的日收益序列（明细留在入库汇总与本地产物里）。"""
    out = _public(model)
    if out.get("appendix"):
        out["appendix"] = {
            **out["appendix"],
            "repetitions": {
                seed: {tag: {key: value for key, value in level.items() if key not in ("daily_dates", "daily_returns")} for tag, level in block["levels"].items()}
                for seed, block in out["appendix"]["repetitions"].items()
            },
        }
    return out


# --------------------------------------------------------------------------------------
# 统计：中位净夏普区间、6 相位汇总、配对检验、离散度、资金费过滤对账、分桶、R_N3 配对裁决
# --------------------------------------------------------------------------------------
def median_sharpe_interval(series: dict[str, tuple[list[str], list[float]]]) -> dict[str, Any]:
    """一组重复单元的跨单元中位净夏普在循环区块重采样下的区间（与 :func:`paired_block_bootstrap` 同一组区块口径，只看一侧）。"""
    names = sorted(series)
    if not names:
        raise ValueError("至少要有一个重复单元的日收益序列")
    _, aligned = align_series({name: series[name] for name in names})
    n = aligned[names[0]].size
    index = _block_index(n, BLOCK_DAYS, BOOT_B, BOOT_SEED)
    boot = np.median(np.vstack([_block_sharpes(aligned[name], index, BOOT_B) for name in names]), axis=0)
    bounds = _interval(boot, (1.0 - BOOT_CONFIDENCE) / 2.0)
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "point": float(np.median([bt.sharpe_of(aligned[name]) for name in names])), "ci_low": low, "ci_high": high, "n_days": n,
        "above_zero": low is not None and low > 0.0, "below_zero": high is not None and high < 0.0,
    }


def phase_summary(model: dict[str, Any]) -> dict[str, Any]:
    """只读诊断 #3（规格书 4.2）：6 个相位的中位净夏普及其均值 / 最小值 / 最大值。"""
    medians = {hour: (model["phases"][hour]["metrics"].get("sharpe") or {}).get("median") for hour in model["phases"]}
    known = [value for value in medians.values() if not _blank(value)]
    return {
        "medians": medians, "mean": float(np.mean(known)) if known else None, "min": min(known) if known else None,
        "max": max(known) if known else None, "n_phases": len(known),
    }


def _from_day(series: dict[str, tuple[list[str], list[float]]], start: str) -> dict[str, tuple[list[str], list[float]]]:
    """各条日收益序列截取到 ``start``（含）之后，保留其后的全部空仓日。"""
    return {
        name: ([day for day in dates if day >= start], [value for day, value in zip(dates, values, strict=True) if day >= start])
        for name, (dates, values) in series.items()
    }


def _spread(stats: dict[str, Any] | None, render) -> str:
    """``_seed_stats`` 的结果 → ``中位 [min, max]``（与 :func:`span` 同一写法）。"""
    return span(stats, render)


# --------------------------------------------------------------------------------------
# 报告：R_N3 配对与训练遥测、只读诊断 #2、冲击依赖与只读附录
# --------------------------------------------------------------------------------------
def _fold_seconds(model: dict[str, Any]) -> list[float]:
    return [float(fold["seconds"]) for seed in model["seeds"] for fold in model["training"][seed] if fold["seconds"] is not None]


def _fold_gpu(model: dict[str, Any]) -> list[float]:
    return [float(fold["peak_gpu_mb"]) for seed in model["seeds"] for fold in model["training"][seed] if fold["peak_gpu_mb"] is not None]


def training_seconds(model: dict[str, Any]) -> float | None:
    """一场运行全部折次的训练耗时合计（秒）。"""
    seconds = _fold_seconds(model)
    return float(np.sum(seconds)) if seconds else None


def median_fold_seconds(model: dict[str, Any]) -> float | None:
    seconds = _fold_seconds(model)
    return float(np.median(seconds)) if seconds else None


def peak_gpu_mb(model: dict[str, Any]) -> float | None:
    gpu = _fold_gpu(model)
    return max(gpu) if gpu else None


def _training_cost(model: dict[str, Any]) -> tuple[str, str, str]:
    """训练耗时合计（秒 / 小时）、单折耗时中位数与显存峰值的展示文本。"""
    total, median, gpu = training_seconds(model), median_fold_seconds(model), peak_gpu_mb(model)
    return (
        DASH if total is None else f"{total:,.0f} 秒（{total / 3600.0:.1f} 小时）", DASH if median is None else f"{median:,.1f} 秒",
        DASH if gpu is None else f"{gpu:,.0f}",
    )


_NEGATIVE_ZERO = re.compile(r"(?<![\d.\-])-0\.00(?!\d)")  # 定宽文本里的「-0.00」：数值上是 -0.00x 的极小负数，展示时写成 0.00（JSON 里仍记原值）


def _next_month(month: str) -> str:
    year, number = int(month[:4]), int(month[5:7])
    return f"{year + number // 12}-{number % 12 + 1:02d}"


def _month_ranges(months: list[str]) -> str:
    """把连续的月份（``YYYY-MM``）压成区间：``["2023-07", "2023-08", "2023-11"]`` → ``2023-07 ~ 2023-08、2023-11``；空列表记 -。"""
    spans: list[list[str]] = []
    for month in sorted(set(months)):
        if spans and _next_month(spans[-1][1]) == month:
            spans[-1][1] = month
        else:
            spans.append([month, month])
    return DASH if not spans else "、".join(f"{first} ~ {last}" if first != last else first for first, last in spans)


def _slice_stats(dates: list[str], returns: list[float] | np.ndarray, start: str, end: str) -> dict[str, Any]:
    """一段闭区间 ``[start, end]`` 上的日收益统计：天数、复利净收益、年化夏普、区间内日线最大回撤。"""
    values = np.asarray([value for day, value in zip(dates, returns, strict=True) if start <= day <= end], dtype=float)
    if not values.size:
        return {"n_days": 0, "total_return": None, "sharpe": None, "max_drawdown": None}
    nav = np.concatenate(([1.0], np.cumprod(1.0 + values)))
    return {
        "n_days": int(values.size), "total_return": float(nav[-1] - 1.0), "sharpe": float(bt.sharpe_of(values)) if values.size >= 2 else None,
        "max_drawdown": float(np.min(nav / np.maximum.accumulate(nav) - 1.0)),
    }


def _across_groups(per_group: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
    """跨集成组的中位数 [min, max]；任何一组缺失即 None。"""
    values = [per_group[group][key] for group in sorted(per_group)]
    if not values or any(value is None for value in values):
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values))}


def _aligned_rho(left: tuple[list[str], list[float]], right: tuple[list[str], list[float]]) -> tuple[float | None, int, list[str]]:
    """两组日收益在共同日期上的皮尔逊相关系数、共同天数与共同日期（不足 3 天或任一侧方差为 0 时系数记 None）。"""
    table = {day: value for day, value in zip(*left, strict=True)}
    pairs = [(day, table[day], value) for day, value in zip(*right, strict=True) if day in table]
    if len(pairs) < 3:
        return None, len(pairs), [day for day, _, _ in pairs]
    a, b = (np.asarray([pair[k] for pair in pairs], dtype=float) for k in (1, 2))
    if a.std() == 0.0 or b.std() == 0.0:
        return None, len(pairs), [day for day, _, _ in pairs]
    return float(np.corrcoef(a, b)[0, 1]), len(pairs), [day for day, _, _ in pairs]


def _median_of(values: list[Any]) -> float | None:
    picked = [float(value) for value in values if not _blank(value)]
    return float(np.median(picked)) if picked else None


def _median_text(values: list[Any], render) -> str:
    """跨组 ``中位 [min, max]``；任何一组缺失记 -。"""
    picked = [float(value) for value in values if not _blank(value)]
    return f"{render(float(np.median(picked)))} [{render(min(picked))}, {render(max(picked))}]" if len(picked) == len(values) and picked else DASH


def _fee_drag(run: dict[str, Any], group: str) -> float | None:
    """基准档手续费合计摊到每年（净值单位）。"""
    fees = run["seed_fees"][group][BASE_TAG]
    return None if _blank(fees) else float(fees) / (int(run["window"]["n_days"]) / 365.0)


def _p13_mark(ok: bool | None) -> str:  # 与裁决 2 的 _mark（达成 / 未达成）不同名：同名会把阶段十 / 十一的入库对比改掉
    return {True: "✓", False: "✗", None: "-"}[ok]


def _daily_total(returns: Any) -> float:
    values = np.asarray(returns, dtype=float)
    return float(np.prod(1.0 + values) - 1.0) if values.size else 0.0


def _block_totals(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """循环区块重采样样本上的复利净收益（每条序列一个重采样样本 = 一个 ``[n]`` 下标行）。"""
    return np.prod(1.0 + values[index], axis=1) - 1.0


def _paired_boot(
    left: dict[str, tuple[list[str], list[float]]], right: dict[str, tuple[list[str], list[float]]], *, metric: str,
    block_days: int = BLOCK_DAYS, n_boot: int = BOOT_B, seed: int = BOOT_SEED, confidence: float = BOOT_CONFIDENCE,
) -> dict[str, Any]:
    """两条策略（各若干重复单元/集成组）的日收益对齐到共同日期，共用同一组循环区块重采样，统计量是「左侧重复单元中位数 −
    右侧重复单元中位数」：``metric`` 为 ``sharpe`` 时逐重采样样本重算净夏普（日线 365 天年化），为 ``total_return`` 时取
    重采样路径的复利净收益。90% 置信区间取分布的 5% / 95% 分位；点估计是原始序列的对应统计量之差（与入库汇总同一口径）。"""
    left_seeds, right_seeds = sorted(left), sorted(right)
    if not left_seeds or not right_seeds:
        raise ValueError("两侧都要有至少一个重复单元的日收益序列")
    source = {f"left:{name}": left[name] for name in left_seeds}
    source.update({f"right:{name}": right[name] for name in right_seeds})
    names = list(source)
    _, aligned = align_series(source)
    n, cut = aligned[names[0]].size, len(left_seeds)
    if n < 2:
        raise ValueError("各条日收益序列长度必须相同且不少于 2")
    index = _block_index(n, block_days, n_boot, seed)
    if metric == "sharpe":
        per_sample = np.vstack([_block_sharpes(aligned[name], index, n_boot) for name in names])
        point_of = lambda values: float(bt.sharpe_of(values))  # noqa: E731
    elif metric == "total_return":
        per_sample = np.vstack([_block_totals(aligned[name], index) for name in names])
        point_of = _daily_total
    else:
        raise ValueError(f"metric 只能是 sharpe / total_return，得到 {metric!r}")
    diff = np.median(per_sample[:cut], axis=0) - np.median(per_sample[cut:], axis=0)
    bounds = _interval(diff, (1.0 - confidence) / 2.0)
    left_point = float(np.median([point_of(aligned[name]) for name in names[:cut]]))
    right_point = float(np.median([point_of(aligned[name]) for name in names[cut:]]))
    low, high = bounds["ci_low"], bounds["ci_high"]
    return {
        "metric": metric, "n_days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed, "confidence": confidence,
        "n_series": len(names), "left": left_point, "right": right_point, "point": left_point - right_point,
        "ci_low": low, "ci_high": high, "excludes_zero": low is not None and high is not None and (low > 0.0 or high < 0.0),
        "uncertain": not (low is not None and high is not None and (low > 0.0 or high < 0.0)),
    }


G2_PROMOTION: dict[str, float] = {  # G2 六项核心门槛的常数（阶段十四规格书 5.2；阶段十五 / 十六 / 十七沿用，各阶段的登记块与之逐键相同）
    "sharpe_gain": 0.15, "recent_sharpe": 0.80, "turnover_max": 90.0, "abs_corr": 0.20, "luna_loss_cut": 0.40,
}
G2_CHECK_LABELS: tuple[tuple[str, str], ...] = (  # 六项核心标准在默认常数下的文案（顺序即 1 ~ 6）
    ("sharpe_gain", "21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +0.15"),
    ("recent_sharpe", "2023-12 ~ 2026-05 子时代 0.08% 档中位净夏普 ≥ 0.80"),
    ("seed_range", "种子组净夏普极差（max − min）低于 G2-0"),
    ("turnover", "21 折年化单边换手 ≤ 90.0×"),
    ("corr", "与 T3_ASVOL 日收益相关性 abs(ρ) ≤ 0.20（重叠窗 2023-12 ~ 2026-05）"),
    ("gate_1", "Gate 1、封存红线、未来扰动与账本恒等式 100% 通过"),
)


def t3_evidence_line(evidence: dict[str, Any]) -> str:
    """报告里 T3 相关性缺证的那一行（阶段二十二-FIX P0-2）：证据状态与原因照录，写明依赖它的第 ⑤ 项暂停判定、不记通过。"""
    return f"- **{evidence['label']}**：{evidence['reason']}——依赖它的第 ⑤ 项（与 T3_ASVOL 的日收益相关性）暂停判定、不记通过。"


def g2_core_checks(
    *, gain: float | None, recent: float | None, spread: float | None, base_spread: float | None, turnover: float | None,
    rho: float | None, correlation_complete: bool, gate_1: str, sealed: bool, thresholds: dict[str, float] | None = None,
    recent_label: str = "2023-12 ~ 2026-05", overlap_label: str = "2023-12 ~ 2026-05",
) -> dict[str, dict[str, Any]]:
    """G2 六项核心门槛的纯函数判定（阶段十四规格书 5.2；阶段十五 / 十六 / 十七沿用）。入参已经是算好的统计量，这里只做比较：

    1. ``gain``（候选 − 唯一参照 G2-0 的 0.08% 档中位净夏普）≥ ``thresholds["sharpe_gain"]``；
    2. ``recent``（``recent_label`` 子时代的 0.08% 档中位净夏普）≥ ``thresholds["recent_sharpe"]``；
    3. ``spread``（种子组净夏普极差）低于参照的 ``base_spread``；
    4. ``turnover``（21 折年化单边换手）≤ ``thresholds["turnover_max"]``；
    5. ``rho``（与 ``T3_ASVOL`` 日收益相关性的绝对值中位数）≤ ``thresholds["abs_corr"]``，且相关性在重叠窗上完整；
    6. ``gate_1 == "passed"`` 且封存声明 ``sealed``。

    返回 ``{键: {"label", "value", "threshold" | "ceiling", "passed"}}``（第 6 项另带 ``sealed``），键序即 1 ~ 6；缺值（None）一律不通过。"""
    limits = G2_PROMOTION if thresholds is None else thresholds
    return {
        "sharpe_gain": {"label": f"21 折 0.08% 档中位净夏普较 G2-0 提升 ≥ +{limits['sharpe_gain']:.2f}", "value": gain, "threshold": limits["sharpe_gain"],
                        "passed": gain is not None and gain >= limits["sharpe_gain"]},
        "recent_sharpe": {"label": f"{recent_label} 子时代 0.08% 档中位净夏普 ≥ {limits['recent_sharpe']:.2f}", "value": recent,
                          "threshold": limits["recent_sharpe"], "passed": recent is not None and recent >= limits["recent_sharpe"]},
        "seed_range": {"label": "种子组净夏普极差（max − min）低于 G2-0", "value": spread, "threshold": base_spread,
                       "passed": spread is not None and base_spread is not None and spread < base_spread},
        "turnover": {"label": f"21 折年化单边换手 ≤ {limits['turnover_max']:.1f}×", "value": turnover, "ceiling": limits["turnover_max"],
                     "passed": turnover is not None and turnover <= limits["turnover_max"]},
        "corr": {"label": f"与 T3_ASVOL 日收益相关性 abs(ρ) ≤ {limits['abs_corr']:.2f}（重叠窗 {overlap_label}）", "value": rho,
                 "threshold": limits["abs_corr"], "passed": correlation_complete and rho is not None and rho <= limits["abs_corr"]},
        "gate_1": {"label": "Gate 1、封存红线、未来扰动与账本恒等式 100% 通过", "value": gate_1, "sealed": sealed, "passed": gate_1 == "passed" and sealed},
    }


__all__ = [
    "AI_DIR",
    "BASE_TAG",
    "BLOCK_DAYS",
    "BOOT_B",
    "BOOT_CONFIDENCE",
    "BOOT_SEED",
    "DASH",
    "DEV_END_DATE",
    "G2_CHECK_LABELS",
    "G2_PROMOTION",
    "GATE_1_LABELS",
    "GATE_1_STATUSES",
    "LEVELS",
    "LEVEL_LABELS",
    "NAV_COLUMN",
    "SealedSourceError",
    "t3_evidence_line",
    "SEED_KEYS",
    "STRESS_TAG",
    "TRAIN_KEYS",
    "align_series",
    "csv_date_bounds",
    "block_bootstrap",
    "correlation_matrix",
    "deflated_sharpe_ratio",
    "effective_num_trials",
    "expected_max_sharpe",
    "flat_stretch",
    "g2_core_checks",
    "load_ai_run",
    "median_fold_seconds",
    "median_sharpe_interval",
    "paired_block_bootstrap",
    "peak_gpu_mb",
    "phase_summary",
    "probabilistic_sharpe_ratio",
    "sharpe_moments",
    "summarize_dev_trial_pool",
    "training_seconds",
    "write_report",
]
