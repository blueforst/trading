"""【独立 AI 线 · 阶段二十二】全部格的运行库（docs/PHASE22_REGISTER.md 第 3 ~ 5 节、格清单 ``docs/phase22_matrix.yaml``）。

一个「格」= 路径（A 原路径 / B 六时点组合账户 / C 九种子集成 / D 部分调仓）× 对象 × 资金档 × 最小名义。零训练：每格只复用已入库的组级
预测，按登记的规则重放一次，落盘 ``reports/indep_ai/phase22_execution_stability/runs/<格>/`` 下的 ``summary.json`` / ``summary.md`` /
``config_snapshot.yaml``；逐单明细（账本、成交、事件）留 ``outputs/p22_cells/<格>/``（不入库）。

* 连续数量格：全部成本档 + Maker + 六个单相位（与流水线的 ``replay`` 同一口径；B 不做单相位——只给一个相位的 B 就是 A 的单相位
  回放，退化等价由测试锁定）；
* 受限格：只做 8 bp 基准档，``trading.initial_equity`` 取资金档、``trading.min_notional`` 取最小名义（不豁免的敏感性格另开
  ``min_notional_strict``），另报受限成交的统计（订单名义分位、拒单与名义占比、舍入损失、残仓时长、有效敞口、换手）。

P0-C 的三条路径（登记第 4 节；开关全部默认关闭）：B ``trading.phase_budget``（六时点组合账户，:func:`src.indep_ai.execution.run_budget`）、
C 九种子集成（:func:`nine_seed_predictions` 从源训练运行的按折完成标记重建九份原始预测，另报留一组的八种子重放）、D
``trading.resize_fraction``（部分调仓）。C 只出一条账本：种子极差记「不适用」，不填零、不复制成三组。

入口 ``scripts/run_phase22_cells.py``。每格只跑一次、零调参；不读封存盲测集与实盘前瞻封存区，不读写模拟盘账本。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from . import backtester as bt
from . import divergence as dg
from . import execution as ex
from . import pipeline as ai

MATRIX_PATH = "docs/phase22_matrix.yaml"
RUNS_DIR = "reports/indep_ai/phase22_execution_stability/runs"
LOCAL_ROOT = "outputs"  # 本地明细根目录（不入库）；下面的路径都由它拼出（AST 隔离测试不允许本模块的字符串常量里写出带斜杠的 outputs 路径）
DETAIL_DIR = f"{LOCAL_ROOT}/p22_cells"
CELL_ARTIFACTS: tuple[str, ...] = ("summary.json", "summary.md", "config_snapshot.yaml")  # 一格落盘的三件套
COMPLETE_MARK = "_complete.json"  # 完成标记：三件套全部写完并逐项校验通过之后最后原子写入（记三件套的 SHA-256 与大小）
SOURCE_MARK = "_source.json"  # 生成依据（返工 03）：实验结果 summary.json 落盘的那一刻记下它的 SHA-256，先于任何派生文件
STATE_MISSING, STATE_INCOMPLETE, STATE_RECOVERABLE, STATE_COMPLETED = "missing", "incomplete", "recoverable", "completed"
CONTRACT_KEYS: tuple[str, ...] = ("initial_equity", "min_notional", "qty_step", "margin_rate", "reduce_exempt", "min_notional_strict")
RESIDUAL_EPS = 1e-9  # 残仓名义严格小于门槛才算残仓（恰好等于门槛可以下单）
SWITCH_KEYS: tuple[str, ...] = ("signal_mode", "weight_state_mode", "deadband_post_scale", "order_risk_review", "order_review_conservative")
# 源训练运行按折完成标记的输入指纹（登记第 2.1 节「开工核对」的表；C 的重建链要求 189 个标记只有登记的那一个指纹）；键 = 本地明细根目录下的运行目录
TRAINING_FINGERPRINTS: dict[str, str] = {
    f"{LOCAL_ROOT}/p20_t2_c2_f06": "e23683c2584314d5a12bbb6e8a45ff4e",
    f"{LOCAL_ROOT}/p21_g03_f03": "40bda977640731742ff01cb590ec18a3",
}
PREDICTION_CONFIG: dict[str, str] = {"G2-0-new": "configs/indep_ai/p18_or_g2_0.yaml"}  # 预测复用的六段核对要用与预测来源同一模型的配置（与 P0-A 的对象表同一定义）


# --------------------------------------------------------------------------------------
# 格清单
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    """一个格：``constrained``（最小名义给出）只做基准档；``identity`` 是连续数量的收益率不变核对格；其余是连续数量格。"""

    id: str
    path: str
    obj: str
    capital: float | None = None
    min_notional: float | None = None
    strict: bool = False
    identity: bool = False

    @property
    def constrained(self) -> bool:
        return self.min_notional is not None


def load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / MATRIX_PATH).read_text(encoding="utf-8"))


def all_cells(matrix: Mapping[str, Any]) -> list[Cell]:
    """登记的全部格（顺序固定）：连续数量的 B / C / D 与补充格、受限格（路径 × 对象 × 资金档 × 最小名义）、受限补充格、收益率不变核对格。"""
    cells: list[Cell] = [Cell(f"p22_{path.lower()}_{matrix['codes'][obj]}", path, obj) for path in ("B", "C", "D") for obj in matrix["paths"][path]]
    cells += [Cell(str(item["id"]), str(item["path"]), str(item["object"])) for item in matrix["continuous_extra"]]
    cells += [
        Cell(f"p22_{path.lower()}_{matrix['codes'][obj]}_k{int(capital)}_u{int(min_notional)}", path, obj, float(capital), float(min_notional))
        for path in matrix["paths"] for obj in matrix["paths"][path] for capital in matrix["capital"] for min_notional in matrix["min_notional"]
    ]
    cells += [
        Cell(str(item["id"]), str(item["path"]), str(item["object"]), float(item["capital"]), float(item["min_notional"]), bool(item.get("strict", False)))
        for item in matrix["constrained_extra"]
    ]
    identity = matrix["identity_cell"]
    cells.append(Cell(str(identity["id"]), str(identity["path"]), str(identity["object"]), float(identity["capital"]), None, False, True))
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(f"格清单里有重复的格：{sorted({name for name in ids if ids.count(name) > 1})}")
    return cells


def find_cell(matrix: Mapping[str, Any], cell_id: str) -> Cell:
    for cell in all_cells(matrix):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在登记的格清单里")


# --------------------------------------------------------------------------------------
# 世界、预测与规则
# --------------------------------------------------------------------------------------
class Worlds:
    """按「面板 / 币池 / 切分 / 窗口」四段缓存的世界（四条对象的这四段逐键一致，P0-A 已核对，所以全部格共用一个世界）与各对象的集成组预测。"""

    def __init__(self, root: Path, matrix: Mapping[str, Any], *, smoke: bool = False, out_root: Path | None = None) -> None:
        self.root, self.matrix, self.smoke = root, matrix, smoke
        self.out_root = root if out_root is None else out_root  # 预测来源与落盘的根目录（冒烟写临时树）
        self.cache: dict[str, ai.World] = {}
        self.members: dict[str, dict[str, dict[str, Any]]] = {}
        self.nine: dict[str, dict[str, Any]] = {}  # C：各对象重建并校验过的九种子集成（含留一组的成员）
        self.prediction_sha: dict[str, dict[str, str]] = {}

    @staticmethod
    def key(params: ai.AiParams) -> str:
        return json.dumps(
            {
                "data": [params.panel_dir.as_posix(), params.data_start.isoformat(), params.data_end.isoformat(), params.btc_symbol],
                "universe": dataclasses.asdict(params.universe), "folds": dataclasses.asdict(params.folds), "window": dataclasses.asdict(params.window),
            },
            sort_keys=True, default=str,
        )

    def world(self, params: ai.AiParams) -> ai.World:
        if self.smoke:
            params = ai.smoke_params(params)  # 冒烟：合成面板，窗口缩短
        key = self.key(params)
        if self.cache and key not in self.cache:  # 不同对象的世界必须四段逐键一致：任何一项不符即报错
            raise ValueError("对象之间的 data / universe / folds / window 四段不一致，不能共用一个世界")
        if key not in self.cache:
            self.cache[key] = ai.build_world(params, smoke=self.smoke)
        return self.cache[key]

    def source(self, obj: str) -> Path:
        return self.out_root / str(self.matrix["objects"][obj]["predictions"])  # 格清单里的预测目录已经是仓内相对路径

    def prefix(self, obj: str) -> str:
        """组级预测文件名的前缀：登记了 ``alt: true`` 的对象（R2）读并行选轮检查点的 ``predictions_alt_<组>.parquet``。"""
        return "predictions_alt_" if self.matrix["objects"][obj].get("alt") else "predictions_"

    def ready(self, obj: str) -> bool:
        """这一条的预测来源是否已经落盘（P1 的 R1 / R2 要等训练入库）。"""
        return (self.source(obj) / f"{self.prefix(obj)}g1.parquet").exists() or (self.smoke and obj in self.members)

    def training(self, obj: str) -> Path:
        """C 的源训练运行（按折完成标记所在）：登记了 ``training`` 的对象取它，否则预测目录自己就是那场训练。"""
        entry = self.matrix["objects"][obj]
        return self.out_root / str(entry.get("training") or entry["predictions"])

    def nine_seed(self, obj: str, params: ai.AiParams, world: ai.World) -> tuple[dict[str, dict[str, Any]], Path, dict[str, Any]]:
        """C 的九种子集成：返回 ({"g9": 九份等权平均的预测}, 源训练运行目录, 重建与校验的登记)。"""
        if obj not in self.nine:
            source = self.training(obj)
            self.nine[obj] = nine_seed_predictions(world, source, self.matrix, expected=TRAINING_FINGERPRINTS[source.relative_to(self.out_root).as_posix()])
            self.prediction_sha[obj] = {"g9": self.nine[obj]["sha256"]}
        return {"g9": self.nine[obj]["nine"]}, self.training(obj), self.nine[obj]

    def groups(self, obj: str, params: ai.AiParams, world: ai.World) -> tuple[dict[str, dict[str, Any]], Path]:
        """一条对象的集成组预测：冒烟里直接用伪造的预测；正式路径读已入库的组级文件（六段配置逐键核对 + 完整性校验）。"""
        source = self.source(obj)
        if obj not in self.members:
            if self.smoke:
                raise ValueError("冒烟必须先登记伪造的集成组预测")
            self.members[obj] = dg.load_groups(world, params, source, alt=bool(self.matrix["objects"][obj].get("alt")))
        if obj not in self.prediction_sha:
            self.prediction_sha[obj] = {
                group: hashlib.sha256((source / f"{self.prefix(obj)}{group}.parquet").read_bytes()).hexdigest() for group in self.members[obj]
            }
        return self.members[obj], source


def object_params(root: Path, matrix: Mapping[str, Any], obj: str) -> ai.AiParams:
    """一条对象的配置参数（预测复用核对用它的六段配置）：缺省取登记的规则来源；``G2-0-new`` 的预测来自 LightGBM 的 ``p13a_base``，六段核对
    要用 ``p18_or_g2_0.yaml``（与 P0-A 的对象表同一定义），回测规则另取 ``p18_or_c0_seq`` 的 D0 规则 + 保守订单复核。"""
    config = PREDICTION_CONFIG.get(obj, str(matrix["objects"][obj]["rules"]))
    return ai.load_params(yaml.safe_load((root / config).read_text(encoding="utf-8")))


def object_rules(root: Path, matrix: Mapping[str, Any], obj: str) -> bt.TradingRules:
    """一条对象的基础回测规则：登记的规则来源（``G2-0-new`` 另开保守订单复核，与 Phase 19 的统一 P0 回测器同一定义）+ 登记的执行档。"""
    rules = ai.load_params(yaml.safe_load((root / str(matrix["objects"][obj]["rules"])).read_text(encoding="utf-8"))).rules
    if obj == "G2-0-new":  # 共同基线：p18_or_c0_seq 的 D0 规则只开了缩放后死区与订单复核，另开保守订单复核
        if not (rules.deadband_post_scale and rules.order_risk_review):
            raise ValueError("共同基线的配置没有打开缩放后死区与订单复核")
        rules = dataclasses.replace(rules, order_review_conservative=True)
    entry, exit_thresh, deadband = (float(value) for value in matrix["objects"][obj]["tier"])
    return dataclasses.replace(rules, entry_thresh=entry, exit_thresh=exit_thresh, rebalance_deadband=deadband)


def cell_rules(base: bt.TradingRules, cell: Cell, matrix: Mapping[str, Any]) -> bt.TradingRules:
    """把对象的基础规则换成这一格的规则：B 开六时点组合账户、D 开部分调仓（常数取自格清单）、C 的规则不变（只换预测）；
    受限格另换资金档与最小名义，核对格只换资金档，连续数量格原样。"""
    if cell.path == "B":
        base = dataclasses.replace(base, phase_budget=tuple(int(hour) for hour in matrix["phases"]))
    elif cell.path == "D":
        base = dataclasses.replace(base, resize_fraction=float(matrix["resize_fraction"]))
    if cell.constrained:
        return dataclasses.replace(
            base, initial_equity=float(cell.capital), min_notional=float(cell.min_notional), reduce_exempt=not cell.strict, min_notional_strict=cell.strict
        )
    if cell.identity:
        return dataclasses.replace(base, initial_equity=float(cell.capital))
    return base


def nine_seed_predictions(world: ai.World, source: Path, matrix: Mapping[str, Any], *, expected: str) -> dict[str, Any]:
    """C：九份单种子的样本外预测从源训练运行的按折完成标记重建（登记第 4.2 节的校验链），任何一项不符即拒绝。

    校验链：``189 个标记齐全且输入指纹只有登记的那一个``（``expected``）；每折的行下标与当前样本表的测试段逐位相同；预测全部有限；
    每三个互斥种子一组的等权平均（``math.fsum`` / 3，与流水线 ``ensemble_predictions`` 同一算式）**逐位复现**已入库的
    ``predictions_g<k>.parquet``。九份平均只出一份预测；另报「三组均值再平均」与直接九份平均的最大绝对差、留一组的三个八种子集成。"""
    table = world.table
    seeds = [int(seed) for seed in matrix["seeds"]]
    groups = [[int(seed) for seed in group] for group in matrix["groups"]]
    if sorted(sum(groups, [])) != sorted(seeds) or any(len(set(group)) != len(group) for group in groups):
        raise ValueError("格清单的 groups 与 seeds 不一致（C 要求三个互斥的种子组恰好覆盖九个种子）")
    tests = [ai.split_indices(table, world.codes, k)[2] for k in range(len(world.folds))]
    rows = np.concatenate(tests)
    fold_ids = np.concatenate([np.full(part.size, k, dtype=np.int32) for k, part in enumerate(tests)])
    members: dict[int, dict[str, Any]] = {}
    fingerprints: set[str] = set()
    marks = sorted((source / ai.FOLD_CACHE_DIR).glob("seed*_fold*.npz"))
    if len(marks) != len(seeds) * len(tests):
        raise ValueError(f"C 拒绝：{source.as_posix()} 的按折完成标记应当有 {len(seeds) * len(tests)} 个，找到 {len(marks)} 个")
    for seed in seeds:
        parts = []
        for k, test in enumerate(tests):
            path = source / ai.FOLD_CACHE_DIR / f"seed{seed}_fold{k:02d}.npz"
            if not path.exists():
                raise ValueError(f"C 拒绝：缺少按折完成标记 {path.as_posix()}")
            with np.load(path, allow_pickle=False) as data:
                fingerprints.add(str(data["fingerprint"]))
                part_rows, part = np.array(data["rows"]), np.array(data["pred"])
            if not np.array_equal(part_rows, test):
                raise ValueError(f"C 拒绝：{path.name} 的行下标与当前样本表第 {k} 折的测试段不同")
            if part.shape != test.shape or not np.isfinite(part).all():
                raise ValueError(f"C 拒绝：{path.name} 的预测与行下标不对齐或有非有限值")
            parts.append(part)
        members[seed] = {"rows": rows, "pred": np.concatenate(parts), "fold_ids": fold_ids, "training": [], "source": None}
    if fingerprints != {expected}:
        raise ValueError(f"C 拒绝：按折完成标记的输入指纹 {sorted(fingerprints)} 不是登记的那一个 {expected}")
    rebuilt = {}
    for g, group in enumerate(groups):
        member = rebuilt[f"g{g + 1}"] = ai.ensemble_predictions(table, [members[seed] for seed in group], seeds=group)
        landed = pl.read_parquet(source / f"predictions_g{g + 1}.parquet")
        mine = pl.DataFrame({
            "timestamp": pl.Series([table.start + int(hour) * ai.HOUR for hour in table.hour_idx[member["rows"]]], dtype=pl.Datetime("ms", "UTC")),
            "symbol": [table.symbols[j] for j in table.symbol_idx[member["rows"]]], "fold": member["fold_ids"], "y_true": table.y[member["rows"]],
            "y_hat": member["pred"], "sigma_day": table.sigma_day[member["rows"]],
        })
        if not mine.equals(landed.select(list(ai.PREDICTION_COLUMNS))):  # 列的先后、类型与取值都要相同（预测逐位）
            raise ValueError(f"C 拒绝：种子 {group} 的等权平均对不上已入库的 predictions_g{g + 1}.parquet")
    nine = ai.ensemble_predictions(table, [members[seed] for seed in seeds], seeds=seeds)
    two_level = np.array(
        [math.fsum(column) / len(column) for column in zip(*(rebuilt[name]["pred"] for name in sorted(rebuilt)), strict=True)], dtype=np.float64
    )
    leave = {
        f"loo_g{g + 1}": ai.ensemble_predictions(table, [members[seed] for seed in seeds if seed not in group], seeds=[seed for seed in seeds if seed not in group])
        for g, group in enumerate(groups)
    }
    return {
        "nine": nine, "two_level": two_level, "two_level_max_abs_diff": float(np.max(np.abs(two_level - nine["pred"]))), "leave_one_out": leave,
        "fingerprint": expected, "n_markers": len(marks), "group_check": "逐位复现已入库的 predictions_g1 / g2 / g3",
        "sha256": hashlib.sha256(b"".join(path.read_bytes() for path in marks)).hexdigest(),
    }



# --------------------------------------------------------------------------------------
# 受限成交的统计
# --------------------------------------------------------------------------------------
def _percentiles(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {"p10": None, "p50": None, "p90": None}
    p10, p50, p90 = (float(value) for value in np.percentile(values, (10, 50, 90)))
    return {"p10": p10, "p50": p50, "p90": p90}


def _sum_notional(frame: pl.DataFrame) -> float:
    return float(frame["req_notional"].sum()) if frame.height else 0.0


def _by_kind(events: pl.DataFrame, action: str) -> dict[str, dict[str, Any]]:
    part = events.filter(pl.col("action") == action) if events.height else events
    return {
        kind: {"count": part.filter(pl.col("order_kind") == kind).height, "notional": _sum_notional(part.filter(pl.col("order_kind") == kind))}
        for kind in sorted(set(part["order_kind"].to_list()))
    }


def position_rows(dense: bt.DensePanel, fills: pl.DataFrame, start_hour: int, end_hour: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """逐合约在窗口各小时上的 ``(数量, 最后有效收盘价)``（成交按小时对齐、成交之间持仓不变、缺线沿用最后有效收盘价）。"""
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    index_of = {name: j for j, name in enumerate(dense.symbols)}
    span = np.arange(start_hour, end_hour + 1)
    for name, (hours, after) in dg.position_timeline(dense, fills).items():
        inside = (hours >= start_hour) & (hours <= end_hour)
        qty, marked = np.zeros(span.size, dtype=np.float64), np.zeros(span.size, dtype=bool)
        qty[hours[inside] - start_hour], marked[hours[inside] - start_hour] = after[inside], True
        last = np.maximum.accumulate(np.where(marked, np.arange(span.size), -1))  # 成交之间持仓不变；第一次成交之前持仓为 0
        close = np.asarray(dense.close[index_of[name], span], dtype=np.float64)
        known = np.maximum.accumulate(np.where(np.isfinite(close), np.arange(span.size), -1))
        out[index_of[name]] = (np.where(last >= 0, qty[np.maximum(last, 0)], 0.0), np.where(known >= 0, close[np.maximum(known, 0)], np.nan))
    return out


def exposure_watch_stats(watch: pl.DataFrame | None, coverage: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """结算之后全账户仍超限的小时（:meth:`ex.DiscreteExecution.fill_hour` 的逐小时观测；阶段二十二-FIX P1-1 → 返工 08，全部只描述）。

    成交之后复核只看本小时的新开成交：只减仓的单被最小名义拒掉、旧仓本来就在限外、缺线冻结这些情形下敞口实实在在超了限，
    ``n_post_fill_infeasible`` 却仍是 0——这里如实数出来：超限小时数（净 / 总）、最长连续小时数、最大越限幅度（USDT）与原因分布。

    返工 08：没有观测过（这条回放没有开事后敞口观测）时各项记 ``None``、``observed`` 为 False——「0 超限小时」只能在真的量过之后说。
    ``coverage`` 是窗口内的小时数 / 实际量过的 / 没量的；只有全覆盖（没量的小时为 0）``complete`` 才是 True。"""
    if watch is None:
        return {"observed": False, "complete": False, "coverage": None, "hours": None, "hours_net": None, "hours_gross": None, "longest_hours": None,
                "max_excess": None, "max_abs_net": None, "max_gross": None, "by_reason": None}
    reasons: dict[str, int] = {}
    for row in watch["reasons"]:  # 明细表里的原因是以分号并起的字符串（ex.watch_frame）
        for reason in str(row).split(";"):
            reasons[reason] = reasons.get(reason, 0) + 1
    covered = dict(coverage) if coverage else None
    return {
        "observed": True, "complete": bool(covered) and int(covered.get("hours_skipped", 1)) == 0, "coverage": covered,
        "hours": int(watch.height), "hours_net": int(watch["over_net"].sum()), "hours_gross": int(watch["over_gross"].sum()),
        "longest_hours": int(watch["hours"].max()) if watch.height else 0, "max_excess": float(max(watch["excess_net"].max(), watch["excess_gross"].max())) if watch.height else 0.0,
        "max_abs_net": float(watch["net"].abs().max()) if watch.height else 0.0, "max_gross": float(watch["gross"].max()) if watch.height else 0.0,
        "by_reason": dict(sorted(reasons.items())),
    }


def execution_stats(
    dense: bt.DensePanel, ledger: pl.DataFrame, fills: pl.DataFrame, events: pl.DataFrame, counts: Mapping[str, float], *,
    min_notional: float, margin_simulated: bool, start_hour: int, end_hour: int, watch: pl.DataFrame | None = None,
    coverage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """一条账本的受限成交统计（登记 3.3 节「连续 vs 受限配对」要报的量；全部只描述）。"""
    stale = int((fills["kind"] == bt.STALE_CLOSE).sum()) if fills.height else 0  # 缺线强平不是订单：不计入请求口径
    requested_fill = np.abs(fills["req_qty"].to_numpy() * fills["price"].to_numpy()) if fills.height else np.zeros(0)
    requested_fill = requested_fill[np.isfinite(requested_fill)]
    dropped = events.filter(pl.col("action").is_in([ex.ACTION_REJECTED, ex.ACTION_ROUNDED, ex.ACTION_BLOCKED])) if events.height else events
    requested = np.concatenate([requested_fill, dropped["req_notional"].to_numpy().astype(np.float64)])
    total = math.fsum(requested)
    rows = position_rows(dense, fills, start_hour, end_hour)
    gross, net, small, biggest = np.zeros(end_hour - start_hour + 1), np.zeros(end_hour - start_hour + 1), None, 0.0
    for qty, price in rows.values():
        signed = qty * price
        notional = np.abs(signed)
        gross += np.where(np.isfinite(notional), notional, 0.0)
        net += np.where(np.isfinite(signed), signed, 0.0)
        tiny = (notional > RESIDUAL_EPS) & (notional < min_notional - RESIDUAL_EPS)
        small = tiny if small is None else small | tiny
        biggest = max(biggest, float(np.max(notional[tiny])) if tiny.any() else 0.0)
    small = np.zeros(end_hour - start_hour + 1, dtype=bool) if small is None else small
    equity = ledger["equity"].to_numpy().astype(np.float64)
    runs, run, episodes = [], 0, 0
    for flag in small:
        run = run + 1 if flag else 0
        episodes += int(flag and run == 1)
        runs.append(run)
    rejected = _sum_notional(dropped.filter(pl.col("action") == ex.ACTION_REJECTED)) if dropped.height else 0.0
    return {
        "n_orders_requested": int(fills.height - stale + dropped.height), "requested_notional": total, "order_notional": _percentiles(requested),
        "fills": {"count": int(fills.height), "orders_filled": int(fills.height - stale), "notional": math.fsum(requested_fill),
                  "by_kind": {kind: int((fills["kind"] == kind).sum()) for kind in sorted(set(fills["kind"].to_list()))}},
        "rejected": {"count": int(counts["n_rejected_min_notional"] + counts["n_rejected_margin"] + counts["n_rejected_min_notional_reduce"]),
                     "notional": rejected, "share_of_requested": rejected / total if total else None, "by_kind": _by_kind(events, ex.ACTION_REJECTED)},
        "rounded": {"count": int(counts["n_rounded_to_zero"]), "rounded_notional_lost": float(counts["rounded_notional_lost"]),
                    "by_kind": _by_kind(events, ex.ACTION_ROUNDED)},
        "blocked": {"count": int(counts["n_post_fill_blocked"]), "by_kind": _by_kind(events, ex.ACTION_BLOCKED)},
        "post_fill": {"reduce": int(counts["n_post_fill_reduce"]), "stuck": int(counts["n_post_fill_stuck"]), "infeasible": int(counts["n_post_fill_infeasible"]),
                      "cut_notional": float(counts["post_fill_cut_notional"])},
        "partial": int(counts["n_partial"]), "drift_differs": int(counts["n_drift_differs"]),
        "margin_rejected": int(counts["n_rejected_margin"]) if margin_simulated else None,
        "residual": {"hours": int(small.sum()), "episodes": episodes, "max_run_hours": int(max(runs, default=0)), "max_notional": biggest},
        "effective": {"gross_mean": float(np.mean(gross / equity)), "gross_p10_p50_p90": _percentiles(gross / equity), "abs_net_mean": float(np.mean(np.abs(net) / equity))},
        "exposure_watch": exposure_watch_stats(watch, coverage),  # 阶段二十二-FIX P1-1：结算之后仍超限的小时（本轮之前落盘的格没有这个键；返工 08 另带覆盖）
    }


# --------------------------------------------------------------------------------------
# 运行一个格
# --------------------------------------------------------------------------------------
def run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell, worlds: Worlds, *, execution_watch: bool = False, log: Callable[[str], None] = print
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个格（每格只跑一次）：返回 (入库汇总, 逐单明细)。受限格与核对格只做基准档，连续数量格做全部成本档 + 六个单相位。

    ``execution_watch``（阶段二十二-FIX 返工 08，只读审计用）：连续数量格也打开全账户事后敞口观测（``trading.execution_watch``），
    汇总里多一个 ``execution_watch`` 块、成交与账本一个数都不变；缺省关闭，汇总与登记落盘时逐字节相同。"""
    started = time.perf_counter()
    params = object_params(root, matrix, cell.obj)
    world = worlds.world(params)
    rules = cell_rules(object_rules(root, matrix, cell.obj), cell, matrix)
    if execution_watch:
        rules = dataclasses.replace(rules, execution_watch=True)
    base_tag = params.cost.base_tag
    single = cell.constrained or cell.identity
    nine = cell.path == "C"
    if nine:
        members, source, rebuilt = worlds.nine_seed(cell.obj, params, world)
    else:
        members, source = worlds.groups(cell.obj, params, world)
    levels = {base_tag: params.cost.levels[base_tag]} if single else params.cost.levels
    # B 不做单相位：只给一个相位的 B 就是 A 的单相位回放（逐字节相同由测试锁定），不把 B 复制六次
    phases = () if single or cell.path == "B" else bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": ai.STAGE_P22, "path": cell.path, "object": cell.obj, "constrained": cell.constrained, "identity": cell.identity,
        "capital": float(rules.initial_equity), "min_notional": rules.min_notional, "min_notional_strict": rules.min_notional_strict,
        "qty_step": rules.qty_step, "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt,
        "predictions": str(matrix["objects"][cell.obj]["predictions"]), "reused_predictions_from": source.relative_to(worlds.out_root).as_posix(),
        "rules_source": str(matrix["objects"][cell.obj]["rules"]), "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"base_tag": base_tag, "fee_one_way": params.cost.levels[base_tag].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members.values())),
        "prediction_sha256": worlds.prediction_sha[cell.obj], "rules": _rules_dict(rules), "groups": {}, "execution": {},
        "path_switch": {"phase_budget": list(rules.phase_budget) if rules.phase_budget is not None else None, "resize_fraction": rules.resize_fraction},
    }
    details: dict[str, pl.DataFrame] = {}
    for group, member in members.items():
        replayed = bt.replay(
            world.dense, world.universe.pools, dg.predictions_of(world, member), rules, levels, base_tag=base_tag, start=world.oos_start, end=world.oos_end,
            btc_ret=world.btc_ret, phases=phases, shock_top_quantile=params.shock_top_quantile, aux=world.aux, folds=world.folds,
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径：成交名义之和 ÷ 初始净值 ÷ 年数）；受限格的账本单位是 USDT
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:  # 阶段二十二-FIX P1-1：有超限小时才另存逐小时观测
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][base_tag]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:  # 阶段二十二-FIX 返工 08：连续数量格的事后敞口观测（trading.execution_watch 打开时才有；只观测）
            summary.setdefault("execution_watch", {})[group] = exposure_watch_stats(replayed["execution_watch"], replayed.get("execution_watch_coverage"))
            if replayed["execution_watch"].height:
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][base_tag]['metrics']['sharpe']:.4f}，成交 {replayed['fills'].height} 笔")
    if nine:  # C：两级平均的差与留一组的三个八种子集成（基准档各重放一次，只作敏感性，不代替正式三组验收）
        summary["nine_seed"] = {
            "fingerprint": rebuilt["fingerprint"], "n_markers": rebuilt["n_markers"], "group_check": rebuilt["group_check"],
            "two_level_max_abs_diff": rebuilt["two_level_max_abs_diff"], "seeds": [int(seed) for seed in matrix["seeds"]], "leave_one_out": {},
        }
        for name, member in rebuilt["leave_one_out"].items():
            replayed = bt.replay(
                world.dense, world.universe.pools, dg.predictions_of(world, member), rules, {base_tag: levels[base_tag]}, base_tag=base_tag, start=world.oos_start,
                end=world.oos_end, btc_ret=world.btc_ret, phases=(), shock_top_quantile=params.shock_top_quantile, aux=world.aux, folds=world.folds,
            )
            level = replayed["levels"][base_tag]
            for key in ("daily_dates", "daily_returns"):
                level.pop(key, None)
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            summary["nine_seed"]["leave_one_out"][name] = {"dropped_seeds": [int(seed) for seed in matrix["groups"][int(name[-1]) - 1]], "level": level}
            log(f"  {name}: 净夏普 {level['metrics']['sharpe']:.4f}")
    if cell.identity:
        summary["identity_check"] = identity_check(matrix, summary, worlds)
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def _rules_dict(rules: bt.TradingRules) -> dict[str, Any]:
    """汇总里的 ``rules``：返工 08 的观测开关关闭时不登记（与登记落盘时逐字节相同），打开时才出现；阶段二十三的 Regime 两个键同理。"""
    out = dataclasses.asdict(rules)
    if not rules.execution_watch:
        out.pop("execution_watch")
    if not rules.phase23:
        for key in bt.PHASE23_TRADING_KEYS:
            out.pop(key, None)
    return out


def identity_check(matrix: Mapping[str, Any], summary: Mapping[str, Any], worlds: Worlds) -> dict[str, Any]:
    """连续数量、1,000 U 的核对格：对已入库的 1.0 账本（本地 ``ledger_base_<组>.csv``）比较日收益（相对误差 ≤ 1e-12）与净夏普（容差 1e-9），
    任何一组不过即报错。"""
    obj, out = str(summary["object"]), {}
    source = worlds.source(obj)
    for group, block in summary["groups"].items():
        mine = block["levels"][summary["cost"]["base_tag"]]
        path = source / f"ledger_base_{group}.csv"
        if not path.exists():
            raise RuntimeError(f"{summary['cell']}：{group} 没有可对照的已入库逐小时账本（{path.as_posix()}）")
        ledger = pl.read_csv(path, try_parse_dates=True).with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
        dates, daily = bt.daily_equity(ledger["timestamp"], ledger["equity"].to_numpy().astype(np.float64))
        base, got = bt.daily_returns(daily, initial_equity=1.0), np.asarray(mine["daily_returns"], dtype=np.float64)
        relative = float(np.max(np.abs(got - base) / (np.abs(base) + 1.0)))
        sharpe_diff = abs(float(mine["metrics"]["sharpe"]) - float(bt.sharpe_of(base)))
        if [day.isoformat() for day in dates] != list(mine["daily_dates"]) or relative > 1e-12 or sharpe_diff > 1e-9:
            raise RuntimeError(f"{summary['cell']}：{group} 放大初始资金后收益率变了（日收益最大相对误差 {relative:.3e}、净夏普差 {sharpe_diff:.3e}）")
        out[group] = {"max_rel_daily_return_diff": relative, "sharpe_diff": sharpe_diff, "n_days": int(got.size)}
    return out


# --------------------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------------------
def _num(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def _capital_text(summary: Mapping[str, Any]) -> str:
    """资金档的文字：受限格与核对格按 USDT；连续数量格沿用入库运行归一化到 1 的单位净值账本（摘要里的 capital 是账本的 initial_equity）。"""
    if summary["constrained"] or summary["identity"]:
        return f"{_num(summary['capital'], 0)} USDT"
    return f"单位净值账本（initial_equity = {summary['capital']:g}）"


def cell_markdown(summary: Mapping[str, Any]) -> str:
    base_tag = summary["cost"]["base_tag"]
    lines = [
        f"# 阶段二十二格 {summary['cell']}（{summary['object']}，路径 {summary['path']}）", "",
        "> 窗口性质：历史研究对照窗——21 折开发验证窗 2021-03-01 ~ 2026-05-31，按 AGENTS.md 第 6 节属于开发与内部验证池。"
        " 零训练、零调参：只复用已入库的组级预测重放一次；封存盲测集与实盘前瞻封存区一个字节都没有读。", "",
        f"- 资金档 {_capital_text(summary)}；最小名义 "
        + ("未模拟（连续数量）" if not summary["min_notional"] else _num(summary["min_notional"], 0) + " U" + ("，不豁免" if summary["min_notional_strict"] else "，只减仓豁免")),
        f"- 执行档 entry {summary['tier']['entry']:.4f} / exit {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:g}；成本档 {', '.join(summary['cost']['levels'])}",
        f"- 预测来源 `{summary['reused_predictions_from']}`；规则来源 `{summary['rules_source']}`；样本外币池窗口 {summary['n_rows']:,} 行", "",
    ]
    if summary["constrained"]:
        lines += [
            "| 组 | 净夏普 | 累计净收益 | 日线最大回撤 | 年化单边换手 | 手续费 | 请求订单 | 成交笔数 | 拒单（名义占比） | 舍到 0 | 阻止 | 复核减仓 / 减不动 | 残仓小时（段） | 平均总名义 / 权益 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group, block in summary["groups"].items():
            level, stats = block["levels"][base_tag], summary["execution"][group]
            lines.append(
                f"| {group} | {_num(level['metrics']['sharpe'])} | {_pct(level['metrics']['total_return'])} | {_pct(level['metrics']['max_drawdown'])} | "
                f"{_num(level['turnover_annual'], 1)}× | {_num(level['pnl']['sum_fees'])} | {stats['n_orders_requested']} | {stats['fills']['count']} | "
                f"{stats['rejected']['count']}（{_pct(stats['rejected']['share_of_requested'])}） | {stats['rounded']['count']} | {stats['blocked']['count']} | "
                f"{stats['post_fill']['reduce']} / {stats['post_fill']['stuck']} | {stats['residual']['hours']}（{stats['residual']['episodes']}） | {_num(stats['effective']['gross_mean'], 3)} |"
            )
        lines += [
            "", "订单名义（请求口径）的分位与按动作的拒单：", "",
            "| 组 | P10 | P50 | P90 | 拒单按动作 | 舍入损失（U） | 跨线漂移 | 残仓最长连续（小时） | 平均绝对净敞口 / 权益 |", "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |",
        ]
        for group, stats in summary["execution"].items():
            by_kind = "、".join(f"{kind} {part['count']} 笔 / {part['notional']:.1f} U" for kind, part in stats["rejected"]["by_kind"].items()) or "无"
            lines.append(
                f"| {group} | {_num(stats['order_notional']['p10'], 2)} | {_num(stats['order_notional']['p50'], 2)} | {_num(stats['order_notional']['p90'], 2)} | {by_kind} | "
                f"{_num(stats['rounded']['rounded_notional_lost'], 2)} | {stats['drift_differs']} | {stats['residual']['max_run_hours']} | {_num(stats['effective']['abs_net_mean'], 3)} |"
            )
        lines += ["", "拒单按名义校验价（撮合小时之前最后一根有效 K 线的收盘价）判定；保证金不足" + ("按引擎计数。" if summary["margin_rate"] else "按 0 计、标「未模拟」。"), ""]
    else:
        lines += ["| 组 | 成本档 | 净夏普 | 累计净收益 | 日线最大回撤 | 年化单边换手 | 手续费 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"]
        for group, block in summary["groups"].items():
            lines += [
                f"| {group} | {tag} | {_num(level['metrics']['sharpe'])} | {_pct(level['metrics']['total_return'])} | {_pct(level['metrics']['max_drawdown'])} | "
                f"{_num(level['turnover_annual'], 1)}× | {_num(level['pnl']['sum_fees'])} |" for tag, level in block["levels"].items()
            ]
        if any(block["phases"] for block in summary["groups"].values()):  # 六个单相位（核对格不做单相位）
            lines += ["", "| 组 | " + " | ".join(f"UTC {hour:02d}" for hour in bt.PHASE_HOURS) + " |", "| :--- | " + " | ".join("---:" for _ in bt.PHASE_HOURS) + " |"]
            for group, block in summary["groups"].items():
                lines.append(f"| {group} | " + " | ".join(_num(block["phases"][str(hour)]["metrics"]["sharpe"]) if str(hour) in block["phases"] else "—" for hour in bt.PHASE_HOURS) + " |")
        lines += [""]
    if summary["path"] == "B":  # 六时点组合账户：逐子策略的决策 / 指令 / 成交归因，净额与数量守恒（基准档）
        lines += [
            "", "六时点组合账户（一个账户、六份等权风险预算；每个子策略的目标先过自己的限仓流水线，订单复核在合并的有效账本上做、账户级上限乘相位数判定）：", "",
            "| 组 | 相位（UTC） | 决策点 | 指令 | 成交归因笔数 | 已实现价格损益 | 资金费 | 手续费 |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group, block in summary["groups"].items():
            budget = block["levels"][base_tag]["phase22c"]["phase_budget"]
            lines += [
                f"| {group} | {part['phase']:02d} | {budget['n_budget_decisions'][k]} | {budget['n_budget_orders'][k]} | {budget['n_budget_fills'][k]} | "
                f"{_num(part['price_pnl'])} | {_num(part['funding'])} | {_num(part['fees'])} |" for k, part in enumerate(budget["sub_pnl"])
            ]
        lines += [
            "", "| 组 | 净额成交笔数 | 内部抵消（名义） | 账户级必要减仓（名义） | 数量守恒最大误差 | 子策略单币权重最大 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {group} | {budget['n_budget_netted_fills']} | {budget['n_budget_internal_offset']}（{_num(budget['internal_offset_notional'], 2)}） | "
            f"{budget['n_budget_account_reduces']}（{_num(budget['account_reduce_notional'], 2)}） | {budget['n_budget_max_identity_error']:.3e} | {_num(budget['max_sub_symbol_weight'], 4)} |"
            for group, block in summary["groups"].items() for budget in (block["levels"][base_tag]["phase22c"]["phase_budget"],)
        ]
    if summary.get("nine_seed"):  # C：两级平均的差与留一组的八种子集成
        lines += [
            "", f"九种子集成：{summary['nine_seed']['n_markers']} 个按折完成标记、输入指纹 `{summary['nine_seed']['fingerprint']}`，三个种子组的等权平均"
            f"{summary['nine_seed']['group_check']}；三组均值再平均对直接九份平均的最大绝对差 {summary['nine_seed']['two_level_max_abs_diff']:.3e}。"
            "只有一条账本，种子极差记「不适用」。", "",
            "| 留出的组 | 剩余种子 | 净夏普 | 累计净收益 | 日线最大回撤 | 年化单边换手 | 手续费 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {name} | {part['dropped_seeds']} | {_num(part['level']['metrics']['sharpe'])} | {_pct(part['level']['metrics']['total_return'])} | "
            f"{_pct(part['level']['metrics']['max_drawdown'])} | {_num(part['level']['turnover_annual'], 1)}× | {_num(part['level']['pnl']['sum_fees'])} |"
            for name, part in summary["nine_seed"]["leave_one_out"].items()
        ]
    if summary.get("identity_check"):
        lines += ["收益率不变核对（对已入库的 1.0 账本）：" + "；".join(
            f"{group} 日收益最大相对误差 {part['max_rel_daily_return_diff']:.3e}、净夏普差 {part['sharpe_diff']:.3e}" for group, part in summary["identity_check"].items()
        ), ""]
    lines += [f"单格汇总只描述，不构成提名或晋级判定；逐单明细在本地 `{DETAIL_DIR}/{summary['cell']}/`（不入库）。", ""]
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"不能序列化 {type(value)!r}")


def cell_snapshot(root: Path, matrix: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """这一格的配置快照：对象配置的 ``snapshot``（含 resolved 三段，trading 段换上这一格的资金档与离散成交键），最前面是格的定义。"""
    cfg = yaml.safe_load((root / str(matrix["objects"][summary["object"]]["rules"])).read_text(encoding="utf-8"))
    resolved = yaml.safe_load(ai.snapshot(cfg, object_params(root, matrix, str(summary["object"]))))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}  # 这一格实际使用的全部交易规则（含统一 P0 开关与执行档）
    cell = {key: summary[key] for key in ("cell", "path", "object", "capital", "min_notional", "min_notional_strict")}
    if "path_switch" in summary:  # A 路径先落盘的 23 个格登记时还没有这个键：按入库汇总的原样有无渲染，恢复渲染才与入库原件逐字节相同
        cell["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": cell, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def _digest(path: Path) -> dict[str, Any]:
    blob = path.read_bytes()
    return {"sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob)}


def _digests(runs: Path) -> dict[str, dict[str, Any]]:
    return {name: _digest(runs / name) for name in CELL_ARTIFACTS if (runs / name).exists()}


def _write_atomic(path: Path, text: str) -> None:
    """原子写文本并落盘（先写临时文件、fsync、再改名）：掉盘只会留下「没有」或「完整」的文件。"""
    tmp = path.with_name(path.name + ".writing")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _legacy_registry() -> dict[str, dict[str, dict[str, Any]]]:
    """已入库 78 格的历史产物清单（``phase22_landed_cells.json``，随代码入库）：格 → 三件套的 SHA-256 与大小。"""
    path = Path(__file__).with_name("phase22_landed_cells.json")
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def _read_mark(path: Path, key: str) -> Any:
    """读一份标记里的 ``key`` 段；读不出、不成形一律抛 :class:`ValueError`。"""
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or key not in record:
        raise ValueError(f"缺 {key} 段")
    return record[key]


def _artifact_problems(runs: Path) -> list[str]:
    """三件套里缺失或不成器的那些（阶段二十二-FIX P1-3）：汇总要能解析成带格代号的一格汇总、报告非空、配置快照能解析成映射。
    返回 ``名称`` 或 ``名称：原因``（空列表 = 三件套齐全成器）。坏 YAML（截断的快照）同样记成不成器，不向外抛。"""
    out: list[str] = []
    for name in CELL_ARTIFACTS:
        path = runs / name
        if not path.exists():
            out.append(name)
            continue
        try:
            if name == "summary.json":
                summary = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(summary, dict) or not str(summary.get("cell") or ""):
                    raise ValueError("不是一格汇总")
                if str(summary["cell"]) != runs.name:
                    raise ValueError(f"格代号 {summary['cell']!r} 与目录名 {runs.name!r} 不同")
            elif name == "summary.md":
                if not path.read_text(encoding="utf-8").strip():
                    raise ValueError("报告是空的")
            elif not isinstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict):
                raise ValueError("不是配置快照")
        except (OSError, ValueError, yaml.YAMLError) as error:
            out.append(f"{name}：{str(error).splitlines()[0][:120] if isinstance(error, yaml.YAMLError) else error}")
    return out


def _quarantined(problems: list[str], marker: str) -> dict[str, Any]:
    """证据不足或落盘之后被改过：不动、不覆盖，交研发团队裁定。"""
    return {"state": STATE_INCOMPLETE, "missing": problems, "marker": f"{marker}：隔离"}


def cell_state(runs: Path) -> dict[str, Any]:
    """一格的落盘状态（阶段二十二-FIX P1-3 的状态机 → 返工 03：先验源结果，再谈恢复）。

    源结果 = 实验写出的 ``summary.json``。``write_cell`` 在它落盘的那一刻先把它的 SHA-256 记进 ``_source.json``（生成依据），再渲染
    报告与配置快照这两件派生文件，最后写 ``_complete.json``（完成标记，记三件套的摘要）。

    * ``completed``：完成标记在、三件套的摘要都与标记一致（``marker`` = ``sealed``）；返工之前入库的 78 格没有标记，只有逐件与
      :data:`_legacy_registry` 登记的摘要相同才算完成（``marker`` = ``legacy``，不补写、不动入库产物）。
    * ``recoverable``：源结果与登记（完成标记或生成依据）一致，只差派生文件——报告或配置快照缺 / 不成器：:func:`recover_cell`
      从**验证过的**源结果重新渲染，不重跑实验，也不碰 ``summary.json``。
    * ``incomplete``：源结果缺 / 不成器；或源结果与登记对不上（落盘之后被改过）；或派生文件成器但摘要与完成标记不同；或标记读不出；
      或既没有标记也不在历史产物清单里（``missing_marker``）。一律隔离：不覆盖、不恢复。
    * ``missing``：目录都不在。
    """
    if not runs.exists():
        return {"state": STATE_MISSING, "missing": list(CELL_ARTIFACTS), "marker": None}
    problems = _artifact_problems(runs)
    source_problems = [problem for problem in problems if problem.startswith("summary.json")]
    if source_problems:
        return _quarantined(problems, "源结果 summary.json 缺失或不成器")
    source = _digest(runs / "summary.json")
    complete, written = runs / COMPLETE_MARK, runs / SOURCE_MARK
    derived = [problem for problem in problems if not problem.startswith("summary.json")]
    if complete.exists():  # 有完成标记：先核对仍存的源结果与原登记是否一致
        try:
            recorded = _read_mark(complete, "artifacts")
            if not isinstance(recorded, dict) or set(recorded) != set(CELL_ARTIFACTS):
                raise ValueError("产物清单不完整")
        except (OSError, ValueError) as error:
            return _quarantined(problems, f"完成标记读不出（{error}）")
        if recorded["summary.json"] != source:
            return _quarantined(problems, "源结果与完成标记对不上（落盘之后被改过）")
        changed = [
            name for name in CELL_ARTIFACTS[1:]
            if (runs / name).exists() and not any(problem.startswith(name) for problem in derived) and recorded[name] != _digest(runs / name)
        ]
        if changed:
            return _quarantined(problems, f"{'、'.join(changed)} 与完成标记对不上（落盘之后被改过）")
        if derived:
            return {"state": STATE_RECOVERABLE, "missing": derived, "marker": None}
        return {"state": STATE_COMPLETED, "missing": [], "marker": "sealed"}
    if written.exists():  # 只有生成依据（首次写入在渲染派生文件时中断）
        try:
            recorded = _read_mark(written, "source")
        except (OSError, ValueError) as error:
            return _quarantined(problems, f"生成依据读不出（{error}）")
        if recorded != source:
            return _quarantined(problems, "源结果与生成依据对不上（落盘之后被改过）")
        return {"state": STATE_RECOVERABLE, "missing": derived, "marker": None}
    legacy = _legacy_registry().get(runs.name)
    if legacy is None:
        return _quarantined(problems, "missing_marker：没有完成标记，也不在历史产物清单里")
    if legacy != _digests(runs):
        return _quarantined(problems, "与历史产物清单登记的摘要对不上（落盘之后被改过）")
    return {"state": STATE_COMPLETED, "missing": [], "marker": "legacy"}


def _seal_cell(runs: Path) -> Path:
    """三件套逐项校验之后原子写入完成标记（阶段二十二-FIX P1-3）：标记落盘才算 ``completed``。生成依据在的话，源结果必须仍与它一致。"""
    problems = _artifact_problems(runs)
    if problems:
        raise ValueError(f"{runs.as_posix()} 的入库产物不成器，不写完成标记：" + "；".join(problems))
    source = _digest(runs / "summary.json")
    if (runs / SOURCE_MARK).exists() and _read_mark(runs / SOURCE_MARK, "source") != source:
        raise ValueError(f"{runs.as_posix()} 的源结果与生成依据对不上（落盘之后被改过）：不写完成标记")
    _write_atomic(
        runs / COMPLETE_MARK,
        json.dumps({"artifacts": _digests(runs), "source": source, "sealed_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, ensure_ascii=False, indent=1) + "\n",
    )
    return runs


def recover_cell(root: Path, matrix: Mapping[str, Any], runs: Path) -> Path:
    """从**验证过的** ``summary.json`` 恢复渲染缺 / 不成器的报告与配置快照，再补完成标记——不重跑正式实验（阶段二十二-FIX P1-3 → 返工 03）。

    只有 ``recoverable`` 的格可以恢复：:func:`cell_state` 已经确认源结果与登记一致。重复恢复是幂等的：只补缺的那几件，已有的派生文件
    与 ``summary.json`` 一个字节不动。"""
    state = cell_state(runs)
    if state["state"] != STATE_RECOVERABLE:
        raise ValueError(f"{runs} 的状态是 {state['state']}（{state.get('marker')}），不是 {STATE_RECOVERABLE}：不能恢复")
    summary = json.loads((runs / "summary.json").read_text(encoding="utf-8"))
    if any(problem.startswith("summary.md") for problem in state["missing"]):
        (runs / "summary.md").write_text(cell_markdown(summary), encoding="utf-8", newline="\n")
    if any(problem.startswith("config_snapshot.yaml") for problem in state["missing"]):
        (runs / "config_snapshot.yaml").write_text(cell_snapshot(root, matrix, summary), encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """入库汇总三件套写 ``reports/.../runs/<格>/``（已经落盘或留下任何标记的格拒绝覆盖）；逐单明细写 ``outputs/p22_cells/<格>/``。

    落盘顺序：``summary.json``（源结果）→ ``_source.json``（生成依据，记源结果的摘要）→ 报告与配置快照（派生文件）→ ``_complete.json``
    （完成标记）。渲染中途抛错时目录里有源结果与生成依据，状态是 ``recoverable``，:func:`recover_cell` 不重跑实验就能补齐；
    源结果落盘之后被改过的格，任何恢复与再写入都拒绝。"""
    runs = root / RUNS_DIR / str(summary["cell"])
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(
            f"{runs} 已经落盘（{state['state']}）：每格只跑一次；{STATE_RECOVERABLE} 的格用 recover_cell 只补渲染，"
            "确需重做须研发团队确认后先移走旧结果"
        )
    detail = root / DETAIL_DIR / str(summary["cell"])
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    _write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps(
            {"cell": str(summary["cell"]), "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
            ensure_ascii=False, indent=1,
        ) + "\n",
    )
    (runs / "summary.md").write_text(cell_markdown(summary), encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell, worlds: Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个格并落盘（已落盘的格拒绝覆盖）。"""
    log(f"[{cell.id}] {cell.obj}，路径 {cell.path}，资金 {cell.capital}，最小名义 {cell.min_notional}{'（不豁免）' if cell.strict else ''}")
    summary, details = run_cell(root, matrix, cell, worlds, log=log)
    return write_cell(worlds.out_root, summary, details, cell_snapshot(root, matrix, summary))
