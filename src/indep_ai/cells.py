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
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from ..config import repo_path_text
from . import backtester as bt
from . import batch3_features as b3f
from . import capital_blend as cb
from . import divergence as dg
from . import execution as ex
from . import multi_horizon as mh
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
    if not rules.phase25_adv_cap:  # 阶段二十五 Track 1：参与度硬帽关闭时同样不登记（两个键都只是它的常数）
        for key in bt.PHASE25_TRADING_KEYS:
            out.pop(key, None)
    if not rules.phase27:  # 阶段二十七 Track 1：因果预测平滑关闭时同样不登记（与登记落盘时逐字节相同）
        for key in bt.PHASE27_TRADING_KEYS:
            out.pop(key, None)
    if not rules.phase28:  # 阶段二十八 Track 1：大周期方向门控关闭时同样不登记（与登记落盘时逐字节相同）
        for key in bt.PHASE28_TRADING_KEYS:
            out.pop(key, None)
    for key in bt.PHASE30_TRADING_KEYS:  # 阶段三十 Track 1：慢入快出的两个键关闭时同样不登记（与登记落盘时逐字节相同）
        if getattr(rules, key) is None:
            out.pop(key, None)
    if not rules.phase34_afford:  # 阶段三十四 Track 1A：因果可执行预算守卫关闭时同样不登记（p34_exec_base 的 rules 与阶段三十三逐字节相同）
        for key in bt.PHASE34_TRADING_KEYS:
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


class CellLockBusy(RuntimeError):
    """目标正被另一个写者持有（独占 ``.lock`` 冲突）：立即拒绝、一个文件都不动（修订 01 Part B P0-3）。"""


def _lock_byte(handle: int) -> None:
    """在句柄当前位置上非阻塞地独占锁 1 个字节：Windows 用 ``msvcrt.locking``，其余平台用 ``fcntl.flock``；锁被别人持有时抛
    :class:`OSError`（同进程的另一个句柄同样算「别人」——写格锁不做重入）。只在真的要拿锁时才导入平台模块。"""
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_byte(handle: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(handle, 0, os.SEEK_SET)  # Windows 的字节锁从文件指针位置起算，上锁之后指针已经后移
            msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def exclusive_lock(path: Path, *, who: str = "") -> Iterator[None]:
    """``path`` 上的排他、非阻塞字节锁（修订 01 Part B P0-3 的写格单写者互斥；矩阵文件的读-合并-原子替换同样用它）：拿不到即抛
    :class:`CellLockBusy`。锁文件第一次写操作时建好、之后留在盘上（空文件，内容不变）；锁随持有它的进程结束自动释放，掉电 / 被杀
    不会留下死锁；不删除锁文件（删锁会让后来者锁到另一个 inode 上）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(str(path), os.O_RDWR | os.O_CREAT)
    try:
        _lock_byte(handle)
    except OSError as error:
        os.close(handle)
        raise CellLockBusy(f"{path.as_posix()} 正被另一个写者持有（{who}）：拒绝双写，一个文件都不动") from error
    try:
        yield
    finally:
        try:
            _unlock_byte(handle)
        finally:
            os.close(handle)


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


def _seal_cell(runs: Path, extra: Mapping[str, Any] | None = None) -> Path:
    """三件套逐项校验之后原子写入完成标记（阶段二十二-FIX P1-3）：标记落盘才算 ``completed``。生成依据在的话，源结果必须仍与它一致。
    ``extra``（修订 01 Part B P0-3）：另登记进标记的键——阶段三十二 / 三十三的写格器用它记全部明细文件的 SHA-256 与大小（``details``）和明细目录
    （``detail_dir``），消费端 :func:`compare_p32.verify_landed_cell` 逐件核对；``artifacts`` 仍恰是三件套。"""
    problems = _artifact_problems(runs)
    if problems:
        raise ValueError(f"{runs.as_posix()} 的入库产物不成器，不写完成标记：" + "；".join(problems))
    source = _digest(runs / "summary.json")
    if (runs / SOURCE_MARK).exists() and _read_mark(runs / SOURCE_MARK, "source") != source:
        raise ValueError(f"{runs.as_posix()} 的源结果与生成依据对不上（落盘之后被改过）：不写完成标记")
    marker: dict[str, Any] = {"artifacts": _digests(runs), "source": source, "sealed_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if extra:
        marker.update(extra)
    _write_atomic(runs / COMPLETE_MARK, json.dumps(marker, ensure_ascii=False, indent=1) + "\n")
    return runs


# ---- 修订 01 Part B P0-3：写格单写者互斥 + 临时目录 + 原子切换 ----
def cell_lock_path(root: Path, detail_dir: str, cell: str) -> Path:
    """写格锁文件：``<root>/<detail_dir>/<格>.lock``——``detail_dir`` 是仓库相对的明细目录（含 ``outputs/`` 根，如 ``outputs/p32_asym_cells``）；锁文件与格的
    明细目录并排、不入库、与目标同一文件系统（不放进明细目录里：整目录切换时锁文件要留在原地）；第一次写操作时建好、之后留在盘上、不删除。"""
    return root / detail_dir / f"{cell}.lock"


def _refuse_landed(runs: Path) -> None:
    """已落盘或留下任何标记的格拒绝覆盖（与阶段二十二同一判定）。"""
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")


def _switch_directory(tmp: Path, target: Path) -> None:
    """目录原子切换：``tmp`` 整目录改名为 ``target``。``target`` 已存在（上一轮中途死掉的明细目录）时先改名为 ``<target>.retired-<时间戳>`` 挪开保留、不删除。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        os.replace(target, target.with_name(f"{target.name}.retired-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"))
    os.replace(tmp, target)


def _detail_digests(detail: Path) -> dict[str, dict[str, Any]]:
    return {path.name: _digest(path) for path in sorted(detail.iterdir()) if path.is_file()}


def write_cell_atomic(root: Path, runs: Path, detail: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], markdown: str, snapshot: str) -> Path:
    """修订 01 Part B P0-3 的落盘器（阶段三十二 / 三十三的格共用）：

    1. 先拿写格锁 :func:`cell_lock_path`（独占、非阻塞；冲突立即抛 :class:`CellLockBusy`，一个文件都不动）；
    2. 已落盘或留下任何标记的格拒绝覆盖；
    3. 全部产物先写**同文件系统**的临时目录 ``outputs/<明细目录>/<格>.landing-<pid>/``——明细 CSV 写 ``detail/``、三件套与 ``_source.json`` 写 ``<格>/``
       （临时入库目录就叫格代号，三件套的成器校验要核对 ``summary.cell`` 与目录名），写完先过三件套的成器校验；
    4. 明细目录原子切换 → 入库目录原子切换（目标已存在时挪开保留）→ 完成标记最后原子写入，标记里登记三件套**和全部明细文件**的 SHA-256 与大小；
    5. 第 4 步之前任何一步抛错：临时目录改名 ``.failed-<时间戳>`` 留在 ``outputs/``（不入库，作现场），目标目录一个字节不动；入库目录切换之后、
       完成标记之前死掉，状态机的 ``recoverable`` 照旧能补渲染与标记。"""
    cell = str(summary["cell"])
    detail_dir = detail.relative_to(root).as_posix()  # 登记进完成标记的是格自己的明细目录（含格代号）：消费端逐件核对时直接拼文件名
    with exclusive_lock(cell_lock_path(root, detail.parent.relative_to(root).as_posix(), cell), who=f"write_cell[{cell}]"):
        _refuse_landed(runs)
        landing = detail.parent / f"{cell}.landing-{os.getpid()}"
        tmp_detail, tmp_runs = landing / "detail", landing / cell  # 临时入库目录必须就叫格代号：三件套的成器校验核对 summary.cell 与目录名
        if landing.exists():
            raise FileExistsError(f"{landing.as_posix()} 已存在（同一进程号的上一轮落盘残留）：请先移走再重跑")
        tmp_detail.mkdir(parents=True)
        tmp_runs.mkdir(parents=True)
        try:
            for name, frame in details.items():
                frame.write_csv(tmp_detail / f"{name}.csv")
            detail_digests = _detail_digests(tmp_detail)  # 明细清单在切换之前就算好并随生成依据落盘（二次返工 V2-P1-1）
            _write_atomic(tmp_runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
            _write_atomic(
                tmp_runs / SOURCE_MARK,
                json.dumps({"cell": cell, "source": _digest(tmp_runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                            "details": detail_digests, "detail_dir": detail_dir}, ensure_ascii=False, indent=1) + "\n",
            )
            (tmp_runs / "summary.md").write_text(markdown, encoding="utf-8", newline="\n")
            (tmp_runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
            problems = _artifact_problems(tmp_runs)
            if problems:
                raise ValueError(f"{tmp_runs.as_posix()} 的入库产物不成器，不切换落盘：" + "；".join(problems))
        except BaseException:
            landing.rename(landing.with_name(f"{landing.name}.failed-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"))
            raise
        _switch_directory(tmp_detail, detail)
        _switch_directory(tmp_runs, runs)
        sealed = _seal_cell(runs, {"details": detail_digests, "detail_dir": detail_dir})
        landing.rmdir()  # 两个子目录都已改名挪走，只剩空壳
        return sealed


def detail_manifest_problems(detail: Path, recorded: Mapping[str, Any]) -> list[str]:
    """明细目录与登记清单（``{文件名: {sha256, size}}``）是否严格一致：文件集合相同、每个文件的 SHA-256 与大小相同。返回问题清单（空 = 一致）。"""
    if not isinstance(recorded, dict) or not recorded:
        return ["登记的明细清单为空或不成器"]
    if not detail.is_dir():
        return [f"明细目录 {detail.as_posix()} 不在"]
    on_disk = _detail_digests(detail)
    problems = [f"明细 {name}（完成依据里登记过）不在" for name in sorted(set(recorded) - set(on_disk))]
    problems += [f"明细 {name} 不在登记清单里（落盘之后多出来的文件）" for name in sorted(set(on_disk) - set(recorded))]
    problems += [f"明细 {name} 与登记的 SHA-256 / 大小不符（落盘之后被改过）" for name in sorted(set(recorded) & set(on_disk)) if recorded[name] != on_disk[name]]
    return problems


def recover_cell(root: Path, matrix: Mapping[str, Any], runs: Path) -> Path:
    """从**验证过的** ``summary.json`` 恢复渲染缺 / 不成器的报告与配置快照，再补完成标记——不重跑正式实验（阶段二十二-FIX P1-3 → 返工 03）。

    只有 ``recoverable`` 的格可以恢复：:func:`cell_state` 已经确认源结果与登记一致。重复恢复是幂等的：只补缺的那几件，已有的派生文件
    与 ``summary.json`` 一个字节不动。

    二次返工 V2-P1-1：恢复持有与写格同一把锁（:func:`cell_lock_path`）；生成依据 ``_source.json`` 里登记了明细清单的格（原子落盘器写的），
    先逐件核对明细目录与清单严格一致（中断之后被改过的明细直接拒绝、不补完成标记），再把同一份清单写回 ``_complete.json``——中断恢复
    不再丢失明细校验。"""
    state = cell_state(runs)
    if state["state"] != STATE_RECOVERABLE:
        raise ValueError(f"{runs} 的状态是 {state['state']}（{state.get('marker')}），不是 {STATE_RECOVERABLE}：不能恢复")
    written = json.loads((runs / SOURCE_MARK).read_text(encoding="utf-8"))
    detail_dir = written.get("detail_dir") if isinstance(written, Mapping) else None
    lock_dir = Path(str(detail_dir)).parent.as_posix() if isinstance(detail_dir, str) and detail_dir else DETAIL_DIR  # 没有登记明细目录的（阶段二十二分步落盘的格）用公用明细根
    with exclusive_lock(cell_lock_path(root, lock_dir, runs.name), who=f"recover_cell[{runs.name}]"):
        state = cell_state(runs)  # 拿到锁之后再判一次状态
        if state["state"] != STATE_RECOVERABLE:
            raise ValueError(f"{runs} 的状态是 {state['state']}（{state.get('marker')}），不是 {STATE_RECOVERABLE}：不能恢复")
        extra: dict[str, Any] = {}
        if isinstance(detail_dir, str) and detail_dir:
            if not isinstance(written.get("details"), dict) or not written["details"]:
                raise ValueError(f"{runs.as_posix()} 的生成依据登记了明细目录却没有明细清单：明细校验无从恢复，不补完成标记")
            problems = detail_manifest_problems(root / detail_dir, written["details"])
            if problems:
                raise ValueError(f"{runs.as_posix()} 的明细与生成依据登记的清单不符（中断之后被改过），不补完成标记：" + "；".join(problems[:6]))
            extra = {"details": written["details"], "detail_dir": detail_dir}
        summary = json.loads((runs / "summary.json").read_text(encoding="utf-8"))
        if any(problem.startswith("summary.md") for problem in state["missing"]):
            (runs / "summary.md").write_text(cell_markdown(summary), encoding="utf-8", newline="\n")
        if any(problem.startswith("config_snapshot.yaml") for problem in state["missing"]):
            (runs / "config_snapshot.yaml").write_text(cell_snapshot(root, matrix, summary), encoding="utf-8", newline="\n")
        return _seal_cell(runs, extra)


def register_detail_manifest(root: Path, runs: Path, detail: Path, *, note: str, method: str) -> dict[str, Any]:
    """给**历史格**补记明细清单（二次返工 V2-P1-1）：原子落盘器出现之前入库的格，完成标记里只有三件套的摘要、没有 ``details``；调用方必须先
    用独立依据交叉核验过明细可信（例如明细与封存汇总的逐组聚合逐位一致），再调本函数把 ``details`` / ``detail_dir`` 与补记说明一起写进
    ``_source.json`` 与 ``_complete.json``（两份都原子写；三件套的摘要原样不动，入库的 summary / 报告 / 快照一个字节不碰）。之后
    :func:`verify_landed_cell` 与 :func:`cell_state` 对明细的核验与原子落盘的格完全相同。已有清单的格拒绝重复补记。"""
    state = cell_state(runs)
    if state["state"] != STATE_COMPLETED or state.get("marker") != "sealed":
        raise ValueError(f"{runs.as_posix()} 的状态是 {state['state']}（{state.get('marker')}）：只有完成标记在且三件套完好的格才能补记明细清单")
    marker = json.loads((runs / COMPLETE_MARK).read_text(encoding="utf-8"))
    if isinstance(marker.get("details"), dict) and marker["details"]:
        raise FileExistsError(f"{runs.as_posix()} 的完成标记已经有明细清单，拒绝重复补记")
    detail_dir = detail.relative_to(root).as_posix()
    digests = _detail_digests(detail)
    if not digests:
        raise ValueError(f"{detail.as_posix()} 里没有任何明细文件")
    backfill = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "note": note, "method": method}
    extra = {"details": digests, "detail_dir": detail_dir, "detail_manifest_backfill": backfill}
    with exclusive_lock(cell_lock_path(root, detail.parent.relative_to(root).as_posix(), runs.name), who=f"register_detail_manifest[{runs.name}]"):
        written = json.loads((runs / SOURCE_MARK).read_text(encoding="utf-8")) if (runs / SOURCE_MARK).is_file() else None
        if written is not None:
            _write_atomic(runs / SOURCE_MARK, json.dumps({**written, **extra}, ensure_ascii=False, indent=1) + "\n")
        _write_atomic(runs / COMPLETE_MARK, json.dumps({**marker, **extra}, ensure_ascii=False, indent=1) + "\n")
    return extra


def write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """入库汇总三件套写 ``reports/.../runs/<格>/``（已经落盘或留下任何标记的格拒绝覆盖）；逐单明细写 ``outputs/p22_cells/<格>/``。

    落盘顺序：``summary.json``（源结果）→ ``_source.json``（生成依据，记源结果的摘要）→ 报告与配置快照（派生文件）→ ``_complete.json``
    （完成标记）。渲染中途抛错时目录里有源结果与生成依据，状态是 ``recoverable``，:func:`recover_cell` 不重跑实验就能补齐；
    源结果落盘之后被改过的格，任何恢复与再写入都拒绝。"""
    runs = root / RUNS_DIR / str(summary["cell"])
    # 修订 01 Part B P0-3：同样先拿写格锁（冲突立即 CellLockBusy，一个文件都不动）；分步落盘（源结果 → 生成依据 → 派生 → 完成标记）与
    # 中断后 recoverable 的语义是阶段二十二-FIX 登记并锁定的行为，这里不改
    with exclusive_lock(cell_lock_path(root, DETAIL_DIR, str(summary["cell"])), who=f"write_cell[{summary['cell']}]"):
        return _write_cell_stepwise(root, runs, summary, details, snapshot)


def _write_cell_stepwise(root: Path, runs: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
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


# ======================================================================================
# 阶段二十三 · 零重训格（docs/PHASE23_REGISTER.md 第 4 节、口径 K14；格清单 docs/phase23_matrix.yaml）
# ======================================================================================
# Track 0（因果 Regime 风险缩放，11 格）与 Track 1 / 2 的叠加格（D 路径与 1,000 U 受限格）共用这一套运行库：
# 汇总写 reports/indep_ai/phase23_orthogonal_alpha/runs/<格>/，逐单明细留 outputs/p23_cells/<格>/（不入库）；落盘状态机与阶段二十二
# 的 78 格同一套（cell_state / _seal_cell）。格清单与规则构造全部取自 docs/phase23_matrix.yaml 与本节的锁定常数，零调参。
from . import batch2_features as b2f  # noqa: E402  阶段二十三：Batch 2 市场级面板（Regime 序列）与模式常数

REGIME_OFF, REGIME_DEFENSIVE, REGIME_SYMMETRIC = b2f.REGIME_OFF, b2f.REGIME_DEFENSIVE, b2f.REGIME_SYMMETRIC
P23_OUT_DIR = "reports/indep_ai/phase23_orthogonal_alpha"
P23_RUNS_DIR = f"{P23_OUT_DIR}/runs"
P23_DETAIL_DIR = f"{LOCAL_ROOT}/p23_cells"
P23_STAGE = "阶段二十三 Batch 2 正交扩维、因果 Regime 缩放与异构预测融合"
P23_ANCHOR_SHORT: dict[str, str] = {"G2-0-new": "g2", "D-G3F3": "d_g3f3", "R2-db03": "r2"}  # 锚点 → 格名里的短码（K14）
# K3：锚点的预测目录（preds_from → outputs/<运行名>）、六段核对用的配置、规则来源（G2-0-new 的预测来自 p13a_base，六段核对用
# p18_or_g2_0；规则取 p18_or_c0_seq 并打开保守订单复核——沿用阶段二十二 cells.object_rules 的做法）
P23_ANCHOR_FILES: dict[str, dict[str, Any]] = {
    "G2-0-new": {"predictions": "p13a_base", "params_config": "configs/indep_ai/p18_or_g2_0.yaml", "rules_config": "configs/indep_ai/p18_or_c0_seq.yaml", "conservative": True},
    "D-G3F3": {"predictions": "p21_g03_f03_db06", "params_config": "configs/indep_ai/p21_g03_f03_db06.yaml", "rules_config": "configs/indep_ai/p21_g03_f03_db06.yaml", "conservative": False},
    "R2-db03": {"predictions": "p22_r1_six", "params_config": "configs/indep_ai/p22_r1_six.yaml", "rules_config": "configs/indep_ai/p22_r1_six.yaml", "conservative": False},
}
P23_TIER_DB06_P21: tuple[float, float, float] = (0.0030, 0.0006, 0.06)  # K2：db06_p21 = Phase 21 的 db06（p21_g03_f03_db06.yaml）
P23_BASE_TOL = 1e-12  # K4：基准格对已入库来源的基准档日收益最大绝对差上限（同一规则 / 预测 / 面板逐位重放）
P23_REGIME_OVERLAY_RUN = "p23_blend_best_regime"  # K7 的 regime_overlay：胜出融合 + 胜出模式，A / D 两格连续数量（K14 的格名）
P23_BASE_REFERENCES: dict[str, str] = {  # K4：基准格的基准档日收益与已入库来源核对（锚点短码 → 来源文件）
    "g2": "reports/indep_ai/phase19_reward/p0_replay.json", "d_g3f3": f"{RUNS_DIR}/p22_d_g3f3/summary.json", "r2": "reports/indep_ai/p22_r2_six/summary.json",
}


@dataclass(frozen=True)
class Cell23:
    """阶段二十三的一个零重训格：``kind`` 是 ``regime``（Track 0）或 ``overlay``（Track 1 / 2 的 D 与 1,000 U 格）。"""

    id: str
    track: str
    kind: str
    anchor: str = ""  # Track 0：锚点短码（g2 / d_g3f3 / r2）
    mode: str = "off"  # Track 0：off / defensive / symmetric；Track 2 的 regime_overlay 两格：Track 0 的胜出模式
    defillama_lag: int = 1  # Track 0：1 = T−1（正式）、2 = T−2（滞后敏感性格）
    prediction_run: str = ""  # Track 1 / 2：预测集对应的运行名（p23_mlp_base_v2 / p23_blend_base_v2_r1 …）；读 outputs/<运行名>/
    alt: bool = False  # 读 predictions_alt_<组>.parquet（并行选轮检查点）；登记的格都是 False——R2 的叠加格读 R2 评估场自己落盘的 predictions_<组>.parquet
    path: str = "A"
    capital: float | None = None
    min_notional: float | None = None

    @property
    def constrained(self) -> bool:
        return self.min_notional is not None


def _p23_anchors(matrix: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["code"]): item for item in matrix["track0_causal_regime_scaling"]["anchors"]}


def p23_anchor_tier(matrix: Mapping[str, Any], anchor: Mapping[str, Any]) -> tuple[float, float, float]:
    """锚点执行档（entry, exit, deadband）：``db03`` 取矩阵 ``tier_db03``；``db06_p21`` 按 K2 取 Phase 21 的 db06 三个数。"""
    tier = str(anchor["tier"])
    if tier == "db03":
        block = matrix["common_execution_baseline"]["tier_db03"]
        return float(block["entry_thresh"]), float(block["exit_thresh"]), float(block["rebalance_deadband"])
    if tier == "db06_p21":
        return P23_TIER_DB06_P21
    raise ValueError(f"未登记的锚点执行档：{tier!r}")


def _p23_short(run_id: str) -> str:
    """预测集 / 融合的短名（K14 的格名由它拼出）：去掉 ``p23_`` 前缀，如 p23_mlp_base_v2 → mlp_base_v2。"""
    return run_id[len("p23_"):] if run_id.startswith("p23_") else run_id


def _p23_overlay_cells(run_id: str, alt: bool, *, track: str) -> list[Cell23]:
    name = _p23_short(run_id)
    out = [Cell23(f"p23_d_{name}", track, "overlay", prediction_run=run_id, alt=alt, path="D")]
    for path in ("A", "D"):
        for min_notional in (5.0, 10.0):
            out.append(Cell23(
                f"p23_{path.lower()}_{name}_k1000_u{int(min_notional)}", track, "overlay", prediction_run=run_id, alt=alt, path=path,
                capital=1000.0, min_notional=min_notional,
            ))
    return out


def p23_all_cells(
    matrix: Mapping[str, Any], *, blend_runs: tuple[str, ...] = (), regime_blend: str | None = None, regime_mode: str | None = None
) -> list[Cell23]:
    """登记的 Phase 23 零重训格（顺序固定）：Track 0 的 11 格 → Track 1 的 30 格 → 给定融合场各自的 5 格 → （K7 触发时）Regime 叠加 2 格。

    ``blend_runs`` 是已经落盘的融合场运行名（必跑两场与条件触发的场次由调用方按登记判定后传入）；A 连续数量的主评估就是融合场
    自己的入库汇总（reports/indep_ai/<运行名>/），这里只列 D 连续与 4 格受限。
    ``regime_blend`` / ``regime_mode``（K7 的 ``regime_overlay``）：Track 0 放行后，在已跑融合里主评估全期净夏普最高的一场（胜出融合，
    必须是 ``blend_runs`` 之一）上叠加胜出模式，另列 A 路径与 D 路径连续数量两格 ``p23_blend_best_regime_a`` / ``_d``（db03）。"""
    cells: list[Cell23] = []
    anchors = _p23_anchors(matrix)
    for code in anchors:
        short = P23_ANCHOR_SHORT[code]
        path = str(anchors[code].get("path", "A"))  # D-G3F3 锚点是 D 路径（resize_fraction 取锚点登记的 0.5）
        cells.append(Cell23(f"p23_r0_base_{short}", "0", "regime", anchor=short, mode=REGIME_OFF, defillama_lag=1, path=path))
        for mode, tag in ((REGIME_DEFENSIVE, "def"), (REGIME_SYMMETRIC, "sym")):
            cells.append(Cell23(f"p23_r0_{tag}_{short}", "0", "regime", anchor=short, mode=mode, defillama_lag=1, path=path))
    sensitivity = matrix["track0_causal_regime_scaling"]["sensitivity_t2_lag"]
    if str(sensitivity["defillama_lag"]) != "T-2_utc_day" or str(sensitivity["anchor"]) not in P23_ANCHOR_SHORT:
        raise ValueError(f"T−2 滞后敏感性格的登记变了：{sensitivity!r}（登记是 D-G3F3 × 两模式 × T−2）")
    lag = 2
    for mode, tag in ((REGIME_DEFENSIVE, "def"), (REGIME_SYMMETRIC, "sym")):
        cells.append(Cell23(f"p23_r0_{tag}_d_g3f3_t2", "0", "regime", anchor="d_g3f3", mode=mode, defillama_lag=lag, path=str(anchors["D-G3F3"].get("path", "A"))))
    # K8：只对 MLP 家族 6 套预测。R2 的并行选轮预测读它自己那场评估（p23_mlp_*_r2）落盘的 predictions_<组>.parquet——--reuse-alt 的运行把读到的
    # 并行选轮检查点当作主预测落盘（与训练目录里的 predictions_alt_<组>.parquet 逐值相同），自己的目录里没有 predictions_alt_<组>.parquet。
    for run in matrix["track1_orthogonal_feature_expansion"]["families"]["mlp_six_phase"]["runs"]:
        for run_id in (str(run["run_id"]), str(run["alt_run_id"])):
            cells += _p23_overlay_cells(run_id, False, track="1")
    for run_id in blend_runs:
        cells += _p23_overlay_cells(str(run_id), False, track="2")
    if regime_blend is not None or regime_mode is not None:
        if regime_blend is None or regime_mode not in b2f.REGIME_MODES or regime_blend not in blend_runs:
            raise ValueError("regime_overlay：胜出融合必须是已落盘的融合场之一（blend_runs），模式必须是 defensive / symmetric")
        cells.append(Cell23(f"{P23_REGIME_OVERLAY_RUN}_a", "2", "overlay", mode=regime_mode, prediction_run=str(regime_blend), path="A"))
        cells.append(Cell23(f"{P23_REGIME_OVERLAY_RUN}_d", "2", "overlay", mode=regime_mode, prediction_run=str(regime_blend), path="D"))
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Phase 23 格清单里有重复的格：{sorted({name for name in ids if ids.count(name) > 1})}")
    return cells


def p23_find_cell(
    matrix: Mapping[str, Any], cell_id: str, *, blend_runs: tuple[str, ...] = (), regime_blend: str | None = None, regime_mode: str | None = None
) -> Cell23:
    for cell in p23_all_cells(matrix, blend_runs=blend_runs, regime_blend=regime_blend, regime_mode=regime_mode):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 23 登记的格清单里")


def _p23_anchor_code(short: str) -> str:
    for code, tag in P23_ANCHOR_SHORT.items():
        if tag == short:
            return code
    raise KeyError(f"未知的锚点短码 {short!r}")


def p23_params_config(cell: Cell23) -> str:
    """这一格六段核对所用的配置路径（锚点见 :data:`P23_ANCHOR_FILES`；叠加格用预测集自己的配置）。"""
    if cell.kind == "regime":
        return P23_ANCHOR_FILES[_p23_anchor_code(cell.anchor)]["params_config"]
    return f"configs/indep_ai/{cell.prediction_run}.yaml"


def p23_rules_config(cell: Cell23) -> str:
    """这一格的规则来源（锚点见 :data:`P23_ANCHOR_FILES`；叠加格用预测集自己的配置）。"""
    if cell.kind == "regime":
        return P23_ANCHOR_FILES[_p23_anchor_code(cell.anchor)]["rules_config"]
    return f"configs/indep_ai/{cell.prediction_run}.yaml"


def p23_prediction_source(root: Path, matrix: Mapping[str, Any], cell: Cell23) -> tuple[Path, bool]:
    """(预测目录, 是否读 ``predictions_alt_<组>.parquet``)。锚点的预测目录是 ``outputs/<preds_from>``；叠加格是 ``outputs/<运行名>``。"""
    if cell.kind == "regime":
        anchor = _p23_anchors(matrix)[_p23_anchor_code(cell.anchor)]
        return root / LOCAL_ROOT / str(anchor["preds_from"]), bool(anchor.get("reuse_alt", False))
    return root / LOCAL_ROOT / cell.prediction_run, cell.alt


def p23_params(root: Path, cell: Cell23) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数。"""
    return ai.load_params(yaml.safe_load((root / p23_params_config(cell)).read_text(encoding="utf-8")), run_id=cell.id)


def p23_rules(root: Path, matrix: Mapping[str, Any], cell: Cell23) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：登记的规则来源 + 执行档 + 路径（D 的 resize_fraction）+ 资金档 + 统一 P0 基线（含 execution_watch）。"""
    rules = ai.load_params(yaml.safe_load((root / p23_rules_config(cell)).read_text(encoding="utf-8")), run_id=cell.id).rules
    if cell.kind == "regime":
        code = _p23_anchor_code(cell.anchor)
        anchor = _p23_anchors(matrix)[code]
        entry, exit_thresh, deadband = p23_anchor_tier(matrix, anchor)
        rules = dataclasses.replace(rules, entry_thresh=entry, exit_thresh=exit_thresh, rebalance_deadband=deadband)
        if P23_ANCHOR_FILES[code]["conservative"] and not rules.order_review_conservative:
            rules = dataclasses.replace(rules, order_review_conservative=True)
        rules = dataclasses.replace(rules, regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag))
        if cell.path == "D":
            resize = anchor.get("resize_fraction")
            if resize is None:
                raise ValueError(f"{cell.id}：锚点 {anchor['code']} 登记为 D 路径却没有 resize_fraction")
            rules = dataclasses.replace(rules, resize_fraction=float(resize))
    elif cell.path == "D":
        rules = dataclasses.replace(rules, resize_fraction=float(matrix["common_execution_baseline"]["path_d_resize_fraction"]))
    if cell.kind != "regime":  # 叠加格的 Regime 开关：缺省 off / T−1 与不写相同；K7 的 regime_overlay 两格在这里带上胜出模式
        rules = dataclasses.replace(rules, regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag))
    rules = dataclasses.replace(rules, execution_watch=True)
    if cell.constrained:
        rules = dataclasses.replace(
            rules, initial_equity=float(cell.capital), min_notional=float(cell.min_notional), reduce_exempt=True, min_notional_strict=False
        )
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    if rules.phase_budget is not None:
        raise ValueError(f"{cell.id}：Phase 23 只登记 A / D 两条路径")
    return rules


class P23Worlds:
    """Phase 23 全部格共用的样本世界（data / universe / folds / window 在全部锚点与预测集上逐键一致）与预测 / Regime 缓存。"""

    def __init__(self, root: Path, *, smoke: bool = False, out_root: Path | None = None) -> None:
        self.root, self.smoke = root, smoke
        self.out_root = root if out_root is None else out_root
        self.cache: dict[str, ai.World] = {}
        self.members: dict[str, dict[str, dict[str, Any]]] = {}
        self.sha: dict[str, dict[str, str]] = {}
        self.fabricated: dict[str, dict[str, dict[str, Any]]] = {}
        self.regimes: dict[tuple[str, int], Any] = {}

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
        use = ai.smoke_params(params) if self.smoke else params
        key = self.key(params)
        if self.cache and key not in self.cache:
            raise ValueError("Phase 23 各格的 data / universe / folds / window 四段不一致，不能共用一个世界")
        if key not in self.cache:
            self.cache[key] = ai.build_world(use, smoke=self.smoke)
        return self.cache[key]

    def source_label(self, cell: Cell23, matrix: Mapping[str, Any]) -> tuple[Path, bool, str]:
        source, alt = p23_prediction_source(self.root, matrix, cell)
        return source, alt, f"{source.as_posix()}{'^alt' if alt else ''}"

    def groups(self, cell: Cell23, params: ai.AiParams, world: ai.World, matrix: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], Path]:
        source, alt, label = self.source_label(cell, matrix)
        if label in self.fabricated:
            return self.fabricated[label], source
        if self.smoke:
            raise ValueError("Phase 23 冒烟必须先登记伪造的组级预测（scripts/run_phase23_cells.py --smoke-test）")
        if label not in self.members:
            self.members[label] = dg.load_groups(world, params, source, alt=alt)
            prefix = "predictions_alt_" if alt else "predictions_"
            self.sha[label] = {group: ai.sha256_file(source / f"{prefix}{group}.parquet") for group in self.members[label]}
        return self.members[label], source

    def regime(self, cell: Cell23, world: ai.World) -> Any:
        """这一格消费的 Regime 序列（``off`` 返回 None）。系数只由模式与 DefiLlama 滞后决定，与锚点无关：正式只读市场级面板。"""
        if cell.mode == b2f.REGIME_OFF:
            return None
        key = (cell.mode, int(cell.defillama_lag))
        if key not in self.regimes:
            market = b2f.synthetic_batch2(world.dense)[1] if self.smoke else b2f.load_market(b2f.default_panel_dir())
            self.regimes[key] = b2f.regime_scale(market, cell.mode, start=world.dense.start, n_hours=world.dense.n_hours, defillama_lag=key[1])
        return self.regimes[key]


def p23_load_base_reference(root: Path, anchor: str) -> dict[str, dict[str, Any]]:
    """K4 已入库来源里锚点基准档（8 bp）逐集成组的日收益与日期：``{组: {"dates": [...], "returns": [...]}}``。"""
    path = root / P23_BASE_REFERENCES[anchor]
    if not path.exists():
        raise FileNotFoundError(f"K4 核对：缺少已入库来源 {path.as_posix()}")
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    if anchor == "g2":  # Phase 19 P0 重放的 p18_or_g2_0：aggregate.per_group.<组>
        for group, item in data["runs"]["p18_or_g2_0"]["aggregate"]["per_group"].items():
            out[group] = {"dates": list(item["daily_dates"]), "returns": list(item["daily_returns"])}
    elif anchor == "d_g3f3":  # Phase 22 格 p22_d_g3f3：groups.<组>.levels["0.0800%"]
        for group, item in data["groups"].items():
            level = item["levels"]["0.0800%"]
            out[group] = {"dates": list(level["daily_dates"]), "returns": list(level["daily_returns"])}
    else:  # r2 → 入库运行 p22_r2_six：runs.<组>.levels["0.0800%"]
        for group, item in data["runs"].items():
            level = item["levels"]["0.0800%"]
            out[group] = {"dates": list(level["daily_dates"]), "returns": list(level["daily_returns"])}
    return out


def p23_cross_check_base(root: Path, anchor: str, groups: Mapping[str, Mapping[str, Any]], base_tag: str) -> dict[str, Any]:
    """K4：基准格的基准档日收益与已入库来源逐组核对——日期逐项相同、日收益最大绝对差 ≤ :data:`P23_BASE_TOL`（否则报错）。"""
    reference = p23_load_base_reference(root, anchor)
    out: dict[str, Any] = {"anchor": anchor, "reference": P23_BASE_REFERENCES[anchor], "groups": {}, "max_abs_diff": 0.0}
    for group, block in groups.items():
        mine, refund = block["levels"][base_tag], reference.get(group)
        if refund is None:
            raise RuntimeError(f"K4 核对：来源里没有集成组 {group}")
        if list(mine["daily_dates"]) != refund["dates"]:
            raise RuntimeError(f"K4 核对：{anchor} 组 {group} 的日收益日期向量与已入库来源不一致")
        diff = float(np.max(np.abs(np.asarray(mine["daily_returns"], dtype=np.float64) - np.asarray(refund["returns"], dtype=np.float64))))
        out["groups"][group] = {"max_abs_diff": diff, "n_days": len(refund["dates"])}
        out["max_abs_diff"] = max(out["max_abs_diff"], diff)
    if out["max_abs_diff"] > P23_BASE_TOL:
        raise RuntimeError(f"K4 核对失败：{anchor} 基准档日收益与已入库来源最大绝对差 {out['max_abs_diff']:.3e} > {P23_BASE_TOL:g}")
    return out


def p23_run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell23, worlds: P23Worlds, *, log: Callable[[str], None] = print
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 23 格（每格只跑一次）：返回 (入库汇总, 逐单明细)。"""
    started = time.perf_counter()
    params = p23_params(root, cell)
    world = worlds.world(params)
    rules = p23_rules(root, matrix, cell)
    members, source = worlds.groups(cell, params, world, matrix)
    source_alt = worlds.source_label(cell, matrix)[1]
    base_tag = params.cost.base_tag
    single = cell.constrained
    levels = {base_tag: params.cost.levels[base_tag]} if single else params.cost.levels
    phases = () if single else bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = worlds.regime(cell, world)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P23_STAGE, "track": cell.track, "kind": cell.kind, "path": cell.path,
        "anchor": cell.anchor or None, "mode": cell.mode, "defillama_lag": int(cell.defillama_lag),
        "prediction_run": cell.prediction_run or None,
        "constrained": single, "identity": False, "capital": float(rules.initial_equity), "min_notional": rules.min_notional,
        "min_notional_strict": rules.min_notional_strict, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt,
        "predictions": source.relative_to(worlds.root).as_posix(), "reused_predictions_from": source.relative_to(worlds.root).as_posix(),
        "rules_source": p23_rules_config(cell),
        "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"base_tag": base_tag, "fee_one_way": params.cost.levels[base_tag].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members.values())),
        "prediction_sha256": worlds.sha.get(f"{source.as_posix()}{'^alt' if source_alt else ''}", {}),
        "rules": _rules_dict(rules), "groups": {}, "execution": {},
        "path_switch": {"phase_budget": None, "resize_fraction": rules.resize_fraction},
    }
    if single:
        summary["path_switch"]["min_notional"] = {"capital": float(rules.initial_equity), "min_notional": float(rules.min_notional)}
    details: dict[str, pl.DataFrame] = {}
    for group, member in members.items():
        replayed = bt.replay(
            world.dense, world.universe.pools, dg.predictions_of(world, member), rules, levels, base_tag=base_tag, start=world.oos_start,
            end=world.oos_end, btc_ret=world.btc_ret, phases=phases, shock_top_quantile=params.shock_top_quantile, aux=world.aux,
            folds=world.folds, regime_scale=regime_scale,
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径）
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        if "regime" in replayed:
            summary["regime"] = {
                "mode": cell.mode, "code": bt.REGIME_CODE[cell.mode], "defillama_lag": int(cell.defillama_lag), "rule": bt.REGIME_RULE, **replayed["regime"],
            }
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][base_tag]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:
            summary.setdefault("execution_watch", {})[group] = exposure_watch_stats(replayed.get("execution_watch"), replayed.get("execution_watch_coverage"))
            if replayed["execution_watch"].height:
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][base_tag]['metrics']['sharpe']:.4f}，成交 {replayed['fills'].height} 笔")
    if cell.kind == "regime" and cell.mode == REGIME_OFF and not worlds.smoke:
        summary["base_cross_check"] = p23_cross_check_base(root, cell.anchor, summary["groups"], base_tag)
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def _p23_num(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _p23_pct(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def p23_cell_markdown(summary: Mapping[str, Any]) -> str:
    base_tag = summary["cost"]["base_tag"]
    lines = [
        f"# 阶段二十三格 {summary['cell']}（Track {summary['track']}，{summary['kind']}，路径 {summary['path']}）", "",
        "> 窗口性质：历史研究对照窗——21 折开发验证窗 2021-03-01 ~ 2026-05-31，按 AGENTS.md 属于开发与内部验证池。"
        " 零训练、零调参：只复用已入库的组级预测重放一次；封存盲测集与实盘前瞻封存区一个字节都没有读。", "",
        f"- 预测来源 `{summary['predictions']}`；规则来源 `{summary['rules_source']}`；执行档 entry {summary['tier']['entry']:.4f} / exit {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:g}",
    ]
    if summary["kind"] == "regime":
        lines.append(
            f"- 锚点 {summary['anchor']}；Regime 模式 `{summary['mode']}`，DefiLlama 滞后 T−{summary['defillama_lag']}；"
            + ("基准格（`regime_scale_mode: off`）" if summary["mode"] == REGIME_OFF else "因果 Regime 风险缩放（裁决 K5 的 `map_targets` 内部落点）")
        )
    else:
        regime = "" if summary["mode"] == REGIME_OFF else f"；叠加 Regime 模式 `{summary['mode']}`（Track 0 的胜出模式，DefiLlama 滞后 T−{summary['defillama_lag']}）"
        what = "受限数量成交" if summary["constrained"] else ("A 路径连续数量" if summary["path"] == "A" else "D 路径部分调仓连续数量")
        lines.append(f"- 预测集 `{summary['prediction_run']}`；叠加格（{what}）{regime}")
    if summary["constrained"]:
        lines.append(f"- 资金档 {summary['capital']:g} USDT；最小名义 {summary['min_notional']:g} U（只减仓豁免）")
    if summary.get("regime"):
        block = summary["regime"]
        lines.append(
            f"- Regime 系数（回放窗口）：均值 {_p23_num(block.get('mean'))}，P10 / P50 / P90 {_p23_num(block.get('p10'))} / {_p23_num(block.get('p50'))} / {_p23_num(block.get('p90'))}，"
            f"贴下限 {_p23_pct(block.get('share_at_low'))}、贴上限 {_p23_pct(block.get('share_at_high'))}、中性得分 {_p23_pct(block.get('share_neutral'))}"
        )
    lines.append("")
    if summary["constrained"]:
        lines += [
            "| 组 | 净夏普 | 累计净收益 | 日线最大回撤 | 年化单边换手 | 手续费 | 请求订单 | 成交笔数 | 拒单（名义占比） | 舍到 0 | 阻止 | 复核减仓 / 减不动 | 残仓小时（段） | 平均总名义 / 权益 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group, block in summary["groups"].items():
            level, stats = block["levels"][base_tag], summary["execution"][group]
            lines.append(
                f"| {group} | {_p23_num(level['metrics']['sharpe'])} | {_p23_pct(level['metrics']['total_return'])} | {_p23_pct(level['metrics']['max_drawdown'])} | "
                f"{_p23_num(level['turnover_annual'], 1)}× | {_p23_num(level['pnl']['sum_fees'])} | {stats['n_orders_requested']} | {stats['fills']['count']} | "
                f"{stats['rejected']['count']}（{_p23_pct(stats['rejected']['share_of_requested'])}） | {stats['rounded']['count']} | {stats['blocked']['count']} | "
                f"{stats['post_fill']['reduce']} / {stats['post_fill']['stuck']} | {stats['residual']['hours']}（{stats['residual']['episodes']}） | "
                f"{_p23_num(stats['effective']['gross_mean'], 3)} |"
            )
        lines += ["", "拒单按名义校验价判定；保证金不足" + ("按引擎计数。" if summary["margin_rate"] else "按 0 计、标「未模拟」。"), ""]
    else:
        lines += ["| 组 | 成本档 | 净夏普 | 累计净收益 | 日线最大回撤 | 年化单边换手 | 手续费 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"]
        for group, block in summary["groups"].items():
            lines += [
                f"| {group} | {tag} | {_p23_num(level['metrics']['sharpe'])} | {_p23_pct(level['metrics']['total_return'])} | {_p23_pct(level['metrics']['max_drawdown'])} | "
                f"{_p23_num(level['turnover_annual'], 1)}× | {_p23_num(level['pnl']['sum_fees'])} |" for tag, level in block["levels"].items()
            ]
        if any(block["phases"] for block in summary["groups"].values()):
            lines += ["", "| 组 | " + " | ".join(f"UTC {hour:02d}" for hour in bt.PHASE_HOURS) + " |", "| :--- | " + " | ".join("---:" for _ in bt.PHASE_HOURS) + " |"]
            for group, block in summary["groups"].items():
                lines.append(f"| {group} | " + " | ".join(_p23_num(block["phases"][str(hour)]["metrics"]["sharpe"]) if str(hour) in block["phases"] else "—" for hour in bt.PHASE_HOURS) + " |")
        lines.append("")
    if summary.get("execution_watch"):
        lines += [
            "", "结算之后全账户敞口观测（`trading.execution_watch: true`；只观测）：", "",
            "| 组 | 覆盖完整 | 量过 / 总小时 | 超限小时（净 / 总） | 最长连续 | 最大越限 |", "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for group, block in summary["execution_watch"].items():
            cov = block.get("coverage") or {}
            lines.append(
                f"| {group} | {'是' if block.get('complete') else '否'} | {cov.get('hours_observed', '—')} / {cov.get('hours_total', '—')} | "
                f"{block.get('hours_net', '—')} / {block.get('hours_gross', '—')} | {block.get('longest_hours', '—')} | {_p23_num(block.get('max_excess'))} |"
            )
        lines.append("")
    if summary.get("base_cross_check"):
        block = summary["base_cross_check"]
        lines.append(f"K4 基准核对（对 `{block['reference']}`）：逐组日收益最大绝对差 {block['max_abs_diff']:.3e}（上限 {P23_BASE_TOL:g}）。")
        lines.append("")
    lines += [f"单格汇总只描述，不构成提名或晋级判定；逐单明细在本地 `{P23_DETAIL_DIR}/{summary['cell']}/`（不入库）。", ""]
    return "\n".join(lines)


def _p23_cell_from_summary(summary: Mapping[str, Any]) -> Cell23:
    return Cell23(
        id=str(summary["cell"]), track=str(summary["track"]), kind=str(summary["kind"]), anchor=str(summary.get("anchor") or ""),
        mode=str(summary.get("mode") or "off"), defillama_lag=int(summary.get("defillama_lag") or 1),
        prediction_run=str(summary.get("prediction_run") or ""),
        path=str(summary["path"]), capital=summary.get("capital") if summary.get("constrained") else None,
        min_notional=summary.get("min_notional") if summary.get("constrained") else None,
    )


def p23_cell_snapshot(root: Path, matrix: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / str(summary["rules_source"])).read_text(encoding="utf-8"))
    resolved = yaml.safe_load(ai.snapshot(cfg, p23_params(root, _p23_cell_from_summary(summary))))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    cell = {key: summary[key] for key in ("cell", "track", "kind", "path", "anchor", "mode", "defillama_lag", "prediction_run", "capital", "min_notional", "min_notional_strict")}
    cell["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": cell, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p23_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 23 格落盘（与阶段二十二同一状态机）：``summary.json`` → ``_source.json`` → 报告与快照 → ``_complete.json``；已落盘的格拒绝覆写。"""
    runs = root / P23_RUNS_DIR / str(summary["cell"])
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")
    detail = root / P23_DETAIL_DIR / str(summary["cell"])
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    _write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps({"cell": str(summary["cell"]), "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=1) + "\n",
    )
    (runs / "summary.md").write_text(p23_cell_markdown(summary), encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def p23_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell23, worlds: P23Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 23 格并落盘（已落盘的格拒绝覆盖）。"""
    extra = f" 模式 {cell.mode}（lag T−{cell.defillama_lag}）" if cell.kind == "regime" else f" 预测集 {cell.prediction_run}"
    log(f"[{cell.id}] Track {cell.track} {cell.kind} 路径 {cell.path}{extra}" + ("" if cell.mode == b2f.REGIME_OFF else f" + Regime {cell.mode}"))
    summary, details = p23_run_cell(root, matrix, cell, worlds, log=log)
    return p23_write_cell(worlds.out_root, summary, details, p23_cell_snapshot(root, matrix, summary))


# ======================================================================================
# 阶段二十四 Track 1A：资金级 50 / 50 内部轧差融合的格（docs/PHASE24_REGISTER.md 第 3.3 节、口径 K3 ~ K8）
# ======================================================================================
P24_MATRIX_PATH = "docs/phase24_matrix.yaml"
P24_OUT_DIR = "reports/indep_ai/phase24_research"
P24_RUNS_DIR = f"{P24_OUT_DIR}/runs"
P24_DETAIL_DIR = f"{LOCAL_ROOT}/p24_cells"
P24_STAGE = "阶段二十四 联合统一账户 Q_v2、跨支柱内部轧差、规则体制体检与横截面注意力探索"
P24_TRIGGER_FILE = "track1a_trigger.json"  # K8：Track 1A → Track 3 条件运行的触发判定
P24_BEST_AMONG: tuple[str, ...] = ("p24_cap_b2_a", "p24_cap_b2_d", "p24_cap_b2_reg_d")  # K8：Track1A_best 只在这三格里取
P24_K1000_CELLS: tuple[str, ...] = ("p24_cap_b2_d_k1000_u5", "p24_cap_b2_d_k1000_u10")
P24_K1000_REFERENCE = "p24_cap_b2_d"  # 两格受限格的共同连续数量参照（同路径）


@dataclass(frozen=True)
class Cell24:
    """阶段二十四 Track 1A 的一个资金级融合格：两条腿（各读一份冻结的组级预测）、路径（A / D）、可选的 Regime、可选的资金档。"""

    id: str
    leg_a: str
    leg_b: str
    path: str
    mode: str = REGIME_OFF
    defillama_lag: int = 1
    resize_fraction: float | None = None
    capital: float | None = None
    min_notional: float | None = None

    @property
    def constrained(self) -> bool:
        return self.min_notional is not None


def load_p24_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P24_MATRIX_PATH).read_text(encoding="utf-8"))


def p24_all_cells(matrix: Mapping[str, Any]) -> list[Cell24]:
    """登记的 Phase 24 Track 1A 资金级融合格（``track1a_capital_blend.cells``，顺序固定，共 6 格）。"""
    block = matrix["track1a_capital_blend"]
    if [float(value) for value in block["budget_split"]] != [0.5, 0.5] or block.get("internal_netting") is not True:
        raise ValueError("track1a_capital_blend 的登记变了：预算拆分必须是 [0.5, 0.5]、internal_netting 必须为 true")
    if str(block["execution_tier"]) != "db03" or block.get("execution_watch") is not True:
        raise ValueError("track1a_capital_blend 的登记变了：执行档必须是 db03、execution_watch 必须为 true")
    cells: list[Cell24] = []
    for item in block["cells"]:
        legs = tuple(str(name) for name in item["legs"])
        if len(legs) != 2 or legs[0] == legs[1]:
            raise ValueError(f"{item['id']}：两条腿必须各是一个不同的预测运行名")
        discrete = item.get("discrete") or {}
        cells.append(Cell24(
            id=str(item["id"]), leg_a=legs[0], leg_b=legs[1], path=str(item["path"]), mode=str(item.get("regime") or REGIME_OFF),
            resize_fraction=None if item.get("resize_fraction") is None else float(item["resize_fraction"]),
            capital=None if not discrete else float(discrete["initial_equity"]),
            min_notional=None if not discrete else float(discrete["min_notional"]),
        ))
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids) or (set(P24_BEST_AMONG) | set(P24_K1000_CELLS) | {P24_K1000_REFERENCE}) - set(ids):
        raise ValueError(f"Phase 24 Track 1A 的格清单与登记不符：{ids}")
    for cell in cells:
        if (cell.path == "D") != (cell.resize_fraction is not None):
            raise ValueError(f"{cell.id}：D 路径必须登记 resize_fraction，A 路径不得登记")
        if cell.mode != REGIME_OFF and cell.mode not in b2f.REGIME_MODES:
            raise ValueError(f"{cell.id}：未登记的 Regime 模式 {cell.mode!r}")
    return cells


def p24_find_cell(matrix: Mapping[str, Any], cell_id: str) -> Cell24:
    for cell in p24_all_cells(matrix):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 24 Track 1A 登记的格清单里")


def _p24_leg_config(run: str) -> str:
    return f"configs/indep_ai/{run}.yaml"


def _p24_leg_params(root: Path, run: str) -> ai.AiParams:
    return ai.load_params(yaml.safe_load((root / _p24_leg_config(run)).read_text(encoding="utf-8")), run_id=run)


def p24_params(root: Path, cell: Cell24) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数（腿 A 的配置；K6：两腿共用同一套回测规则 = 腿 A 配置的 trading 段，腿 B 的规则与成本必须相同）。"""
    params = _p24_leg_params(root, cell.leg_a)
    other = _p24_leg_params(root, cell.leg_b)
    if other.rules != params.rules or other.cost != params.cost:
        raise ValueError(f"{cell.id}：两条腿的 trading 段与成本档必须逐键相同（{cell.leg_a} 对 {cell.leg_b}）")
    return dataclasses.replace(params, run_id=cell.id)


def p24_execution_baseline(root: Path) -> Mapping[str, Any]:
    """统一执行基线（``db03`` 执行档与 D 路径的 0.5）：阶段二十四的矩阵只按名字引用 ``db03``，三个数与 D 的比例逐字取自阶段二十三的矩阵。"""
    baseline = yaml.safe_load((root / "docs/phase23_matrix.yaml").read_text(encoding="utf-8"))["common_execution_baseline"]
    tier = baseline["tier_db03"]
    if (float(tier["entry_thresh"]), float(tier["exit_thresh"]), float(tier["rebalance_deadband"])) != (0.0020, 0.0004, 0.03) or float(
        baseline["path_d_resize_fraction"]
    ) != 0.5:
        raise ValueError(f"阶段二十三矩阵里的统一执行基线变了：{baseline!r}（阶段二十四登记的是 db03 = 0.0020 / 0.0004 / 0.03 与 D 的 0.5）")
    return baseline


def p24_rules(root: Path, matrix: Mapping[str, Any], cell: Cell24) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：腿 A 配置的规则 + 执行档 db03 + 路径（D 的 resize_fraction）+ Regime + 资金档 + 统一 P0 基线（含 execution_watch）。"""
    rules = p24_params(root, cell).rules
    baseline = p24_execution_baseline(root)
    tier = baseline["tier_db03"]
    rules = dataclasses.replace(rules, entry_thresh=float(tier["entry_thresh"]), exit_thresh=float(tier["exit_thresh"]), rebalance_deadband=float(tier["rebalance_deadband"]))
    if cell.path == "D":
        registered = float(baseline["path_d_resize_fraction"])
        if cell.resize_fraction != registered:
            raise ValueError(f"{cell.id}：登记的 resize_fraction {cell.resize_fraction} 与执行基线的 D 路径 {registered} 不一致")
        rules = dataclasses.replace(rules, resize_fraction=cell.resize_fraction)
    rules = dataclasses.replace(rules, regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag))
    rules = dataclasses.replace(rules, execution_watch=True)
    if cell.constrained:
        rules = dataclasses.replace(
            rules, initial_equity=float(cell.capital), min_notional=float(cell.min_notional), reduce_exempt=True, min_notional_strict=False
        )
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    if rules.phase_budget is not None:
        raise ValueError(f"{cell.id}：资金级融合不与 phase_budget 同时使用")
    return rules


class P24Worlds(P23Worlds):
    """Phase 24 资金级融合格共用的样本世界（与阶段二十三同一套缓存：世界、组级预测、Regime 序列）；``leg_groups`` 按腿的运行名取组级预测。"""

    def leg_groups(self, run: str, world: ai.World) -> tuple[dict[str, dict[str, Any]], Path]:
        """一条腿的三个集成组预测：读 ``<本地明细根>/<运行名>/predictions_g{1,2,3}.parquet``，读入前过六段配置核对与文件 SHA-256 登记（与阶段二十三的格同一道闸）。"""
        params = _p24_leg_params(self.root, run)
        source = self.root / LOCAL_ROOT / run
        label = source.as_posix()
        if label in self.fabricated:
            return self.fabricated[label], source
        if self.smoke:
            raise ValueError("Phase 24 冒烟必须先登记伪造的组级预测（scripts/run_phase24_cells.py --smoke-test）")
        if label not in self.members:
            self.members[label] = dg.load_groups(world, params, source, alt=False)
            self.sha[label] = {group: ai.sha256_file(source / f"predictions_{group}.parquet") for group in self.members[label]}
        return self.members[label], source


def p24_median_sharpe(summary: Mapping[str, Any], base_tag: str) -> float:
    """一格三个集成组在基准档上的净夏普中位数。"""
    return float(np.median([block["levels"][base_tag]["metrics"]["sharpe"] for block in summary["groups"].values()]))


def p24_run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell24, worlds: P24Worlds, *, log: Callable[[str], None] = print
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 24 Track 1A 格（每格只跑一次）：返回 (入库汇总, 逐单明细)。"""
    started = time.perf_counter()
    params = p24_params(root, cell)
    world = worlds.world(params)
    rules = p24_rules(root, matrix, cell)
    members_a, source_a = worlds.leg_groups(cell.leg_a, world)
    members_b, source_b = worlds.leg_groups(cell.leg_b, world)
    if list(members_a) != list(members_b):
        raise ValueError(f"{cell.id}：两条腿的集成组不一致（{list(members_a)} 对 {list(members_b)}）")
    base_tag = params.cost.base_tag
    single = cell.constrained
    levels = {base_tag: params.cost.levels[base_tag]} if single else params.cost.levels
    phases = () if single else bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = worlds.regime(cell, world)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P24_STAGE, "track": "1a", "kind": "capital_blend", "path": cell.path,
        "legs": {"a": cell.leg_a, "b": cell.leg_b}, "mode": cell.mode, "defillama_lag": int(cell.defillama_lag),
        "constrained": single, "capital": float(rules.initial_equity), "min_notional": rules.min_notional,
        "min_notional_strict": rules.min_notional_strict, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt,
        "predictions": {"a": source_a.relative_to(worlds.root).as_posix(), "b": source_b.relative_to(worlds.root).as_posix()},
        "prediction_sha256": {"a": worlds.sha.get(source_a.as_posix(), {}), "b": worlds.sha.get(source_b.as_posix(), {})},
        "rules_source": _p24_leg_config(cell.leg_a), "rules_source_b": _p24_leg_config(cell.leg_b),
        "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"base_tag": base_tag, "fee_one_way": params.cost.levels[base_tag].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members_a.values())),
        "rules": _rules_dict(rules), "groups": {}, "execution": {}, "netting": {},
        "path_switch": {"phase_budget": None, "resize_fraction": rules.resize_fraction},
        "engine_rule": cb.BLEND_RULE,
    }
    if single:
        summary["path_switch"]["min_notional"] = {"capital": float(rules.initial_equity), "min_notional": float(rules.min_notional)}
    details: dict[str, pl.DataFrame] = {}
    identity_max = sub_identity_max = 0.0
    for group, member_a in members_a.items():
        replayed = cb.replay_blend(
            world.dense, world.universe.pools, (dg.predictions_of(world, member_a), dg.predictions_of(world, members_b[group])), rules, levels,
            base_tag=base_tag, start=world.oos_start, end=world.oos_end, btc_ret=world.btc_ret, phases=phases,
            shock_top_quantile=params.shock_top_quantile, regime_scale=regime_scale,
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径）
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
            identity_max = max(identity_max, float(level["capital_blend"]["identity_error"]))
            sub_identity_max = max(sub_identity_max, float(level["capital_blend"]["n_budget_max_identity_error"]))
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        summary["netting"][group] = dict(replayed["levels"][base_tag]["capital_blend"])
        if "regime" in replayed:
            summary["regime"] = {
                "mode": cell.mode, "code": bt.REGIME_CODE[cell.mode], "defillama_lag": int(cell.defillama_lag), "rule": bt.REGIME_RULE, **replayed["regime"],
            }
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][base_tag]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:
            summary.setdefault("execution_watch", {})[group] = exposure_watch_stats(replayed.get("execution_watch"), replayed.get("execution_watch_coverage"))
            if replayed["execution_watch"].height:
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][base_tag]['metrics']['sharpe']:.4f}，成交 {replayed['fills'].height} 笔")
    summary["identity"] = {
        "tol": cb.BLEND_IDENTITY_TOL, "max_error": identity_max, "max_sub_identity_error": sub_identity_max, "complete": bool(summary["groups"]),
        "passed": bool(summary["groups"]) and identity_max <= cb.BLEND_IDENTITY_TOL,
    }
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def _p24_num(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _p24_pct(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def _p24_sci(value: Any) -> str:
    return "—" if value is None else f"{float(value):.1e}"


def p24_cell_markdown(summary: Mapping[str, Any]) -> str:
    base_tag = summary["cost"]["base_tag"]
    legs = summary["legs"]
    regime_text = "" if summary["mode"] == REGIME_OFF else f"；Regime `{summary['mode']}`（DefiLlama 滞后 T−{summary['defillama_lag']}）"
    what = "受限数量成交" if summary["constrained"] else ("A 路径连续数量" if summary["path"] == "A" else "D 路径部分调仓连续数量")
    lines = [
        f"# 阶段二十四 Track 1A 格 {summary['cell']}（资金级 50 / 50 内部轧差融合，路径 {summary['path']}{regime_text}）", "",
        "> 窗口性质：历史研究对照窗——21 折开发验证窗 2021-03-01 ~ 2026-05-31，按 AGENTS.md 属于开发与内部验证池。"
        " 零训练、零调参：只复用已入库的组级预测重放一次；封存盲测集与实盘前瞻封存区一个字节都没有读。", "",
        f"- 腿 A `{legs['a']}`（`{summary['predictions']['a']}`）；腿 B `{legs['b']}`（`{summary['predictions']['b']}`）；"
        f"规则来源 `{summary['rules_source']}`（腿 B 的 trading 段与成本档逐键相同）；执行档 entry {summary['tier']['entry']:.4f} / exit {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:g}",
        f"- {what}；每条腿 50% 等权风险预算（子账户视图：自己的数量 × 2、规则不缩放），两腿合计的上限 = 总杠杆 1.00×、净敞口 ±20%、单币 ±15%",
        f"- 引擎：{summary['engine_rule']}",
    ]
    if summary["constrained"]:
        lines.append(f"- 资金档 {summary['capital']:g} USDT；最小名义 {summary['min_notional']:g} U（只减仓豁免）")
    if summary.get("regime"):
        block = summary["regime"]
        lines.append(
            f"- Regime 系数（回放窗口）：均值 {_p24_num(block.get('mean'))}，P10 / P50 / P90 {_p24_num(block.get('p10'))} / {_p24_num(block.get('p50'))} / {_p24_num(block.get('p90'))}，"
            f"贴下限 {_p24_pct(block.get('share_at_low'))}、贴上限 {_p24_pct(block.get('share_at_high'))}、中性得分 {_p24_pct(block.get('share_neutral'))}"
        )
    lines.append("")
    if summary["constrained"]:
        lines += [
            "| 组 | 净夏普 | 累计净收益 | 日线最大回撤 | 年化单边换手 | 手续费 | 请求订单 | 成交笔数 | 拒单（名义占比） | 舍到 0 | 阻止 | 复核减仓 / 减不动 | 残仓小时（段） | 平均总名义 / 权益 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group, block in summary["groups"].items():
            level, stats = block["levels"][base_tag], summary["execution"][group]
            lines.append(
                f"| {group} | {_p24_num(level['metrics']['sharpe'])} | {_p24_pct(level['metrics']['total_return'])} | {_p24_pct(level['metrics']['max_drawdown'])} | "
                f"{_p24_num(level['turnover_annual'], 1)}× | {_p24_num(level['pnl']['sum_fees'])} | {stats['n_orders_requested']} | {stats['fills']['count']} | "
                f"{stats['rejected']['count']}（{_p24_pct(stats['rejected']['share_of_requested'])}） | {stats['rounded']['count']} | {stats['blocked']['count']} | "
                f"{stats['post_fill']['reduce']} / {stats['post_fill']['stuck']} | {stats['residual']['hours']}（{stats['residual']['episodes']}） | "
                f"{_p24_num(stats['effective']['gross_mean'], 3)} |"
            )
        lines += ["", "拒单按名义校验价判定；保证金不足" + ("按引擎计数。" if summary["margin_rate"] else "按 0 计、标「未模拟」。"), ""]
    else:
        lines += ["| 组 | 成本档 | 净夏普 | 累计净收益 | 日线最大回撤 | 年化单边换手 | 手续费 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"]
        for group, block in summary["groups"].items():
            lines += [
                f"| {group} | {tag} | {_p24_num(level['metrics']['sharpe'])} | {_p24_pct(level['metrics']['total_return'])} | {_p24_pct(level['metrics']['max_drawdown'])} | "
                f"{_p24_num(level['turnover_annual'], 1)}× | {_p24_num(level['pnl']['sum_fees'])} |" for tag, level in block["levels"].items()
            ]
        if any(block["phases"] for block in summary["groups"].values()):
            lines += ["", "| 组 | " + " | ".join(f"UTC {hour:02d}" for hour in bt.PHASE_HOURS) + " |", "| :--- | " + " | ".join("---:" for _ in bt.PHASE_HOURS) + " |"]
            for group, block in summary["groups"].items():
                lines.append(f"| {group} | " + " | ".join(_p24_num(block["phases"][str(hour)]["metrics"]["sharpe"]) if str(hour) in block["phases"] else "—" for hour in bt.PHASE_HOURS) + " |")
        lines.append("")
    lines += [
        "资金级融合的账（基准档；逐腿归因只作登记，不进账本）：", "",
        "| 组 | 腿 A 净损益 | 腿 B 净损益 | 账户净损益 | 内部抵消的成交笔数 / 名义 | 净额成交笔数 | 账户级必要减仓笔数 / 名义 | 账务恒等式误差 | 子仓守恒误差 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["netting"].items():
        leg_a, leg_b = block["leg_pnl"][0], block["leg_pnl"][1]
        lines.append(
            f"| {group} | {_p24_num(leg_a['price_pnl'] + leg_a['funding'] - leg_a['fees'] + leg_a['unrealized_end'])} | "
            f"{_p24_num(leg_b['price_pnl'] + leg_b['funding'] - leg_b['fees'] + leg_b['unrealized_end'])} | {_p24_num(block['account_net'])} | "
            f"{block['n_budget_internal_offset']} / {_p24_num(block['internal_offset_notional'])} | {block['n_budget_netted_fills']} | "
            f"{block['n_budget_account_reduces']} / {_p24_num(block['account_reduce_notional'])} | {_p24_sci(block['identity_error'])} | {_p24_sci(block['n_budget_max_identity_error'])} |"
        )
    identity = summary["identity"]
    lines += [
        "", f"账务恒等式 `|期末权益 − 初始权益 − 净损益|` 的最大误差 {_p24_sci(identity['max_error'])}（上限 {identity['tol']:g}）；"
        f"各档各组的「各腿子仓之和 = 账户实仓」最大误差 {_p24_sci(identity['max_sub_identity_error'])}；{'通过' if identity['passed'] else '未通过'}。", "",
    ]
    if summary.get("execution_watch"):
        lines += [
            "结算之后全账户敞口观测（`trading.execution_watch: true`；只观测）：", "",
            "| 组 | 覆盖完整 | 量过 / 总小时 | 超限小时（净 / 总） | 最长连续 | 最大越限 |", "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for group, block in summary["execution_watch"].items():
            cov = block.get("coverage") or {}
            lines.append(
                f"| {group} | {'是' if block.get('complete') else '否'} | {cov.get('hours_observed', '—')} / {cov.get('hours_total', '—')} | "
                f"{block.get('hours_net', '—')} / {block.get('hours_gross', '—')} | {block.get('longest_hours', '—')} | {_p24_num(block.get('max_excess'))} |"
            )
        lines.append("")
    lines += [f"单格汇总只描述，不构成提名或晋级判定；逐单明细在本地 `{P24_DETAIL_DIR}/{summary['cell']}/`（不入库）。", ""]
    return "\n".join(lines)


def _p24_cell_from_summary(summary: Mapping[str, Any]) -> Cell24:
    return Cell24(
        id=str(summary["cell"]), leg_a=str(summary["legs"]["a"]), leg_b=str(summary["legs"]["b"]), path=str(summary["path"]),
        mode=str(summary.get("mode") or REGIME_OFF), defillama_lag=int(summary.get("defillama_lag") or 1),
        resize_fraction=summary["path_switch"].get("resize_fraction"),
        capital=summary.get("capital") if summary.get("constrained") else None,
        min_notional=summary.get("min_notional") if summary.get("constrained") else None,
    )


def p24_cell_snapshot(root: Path, matrix: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / str(summary["rules_source"])).read_text(encoding="utf-8"))
    resolved = yaml.safe_load(ai.snapshot(cfg, p24_params(root, _p24_cell_from_summary(summary))))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    cell = {key: summary[key] for key in ("cell", "path", "mode", "defillama_lag", "legs", "capital", "min_notional", "min_notional_strict")}
    cell["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": cell, "rules_source_b": summary["rules_source_b"], "engine_rule": summary["engine_rule"], **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p24_write_cell(
    root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str, *,
    markdown: Callable[[Mapping[str, Any]], str] = p24_cell_markdown,
) -> Path:
    """Phase 24 零重训格落盘（与阶段二十二 / 二十三同一状态机）：``summary.json`` → ``_source.json`` → 报告与快照 → ``_complete.json``；已落盘的格拒绝覆写。

    逐单明细写 ``outputs/p24_cells/<格>/``（不入库）；``markdown`` 缺省是 Track 1A 资金级融合格的报告，Track 1B 的叠加格另给。"""
    runs = root / P24_RUNS_DIR / str(summary["cell"])
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")
    detail = root / P24_DETAIL_DIR / str(summary["cell"])
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    _write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps({"cell": str(summary["cell"]), "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=1) + "\n",
    )
    (runs / "summary.md").write_text(markdown(summary), encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def p24_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell24, worlds: P24Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 24 Track 1A 格并落盘（已落盘的格拒绝覆盖）。"""
    log(f"[{cell.id}] 资金级融合 路径 {cell.path} 腿 A {cell.leg_a} / 腿 B {cell.leg_b}" + ("" if cell.mode == b2f.REGIME_OFF else f" + Regime {cell.mode}"))
    summary, details = p24_run_cell(root, matrix, cell, worlds, log=log)
    return p24_write_cell(worlds.out_root, summary, details, p24_cell_snapshot(root, matrix, summary))


P24_TRIGGER_PATTERN = r"median_sharpe_008 > ([0-9.]+) and seed_range <= ([0-9.]+) and max_k1000_drop <= ([0-9.]+)"


def p24_track1a_trigger(root: Path, matrix: Mapping[str, Any], *, base_tag: str = "0.0800%") -> dict[str, Any]:
    """K8：六格全部落盘之后评估 Track 1A → Track 3 条件运行 ``p24_q_capb2_10_net`` 的触发判定（只读；阈值逐字取自矩阵的 ``condition``）。"""
    import re

    condition = str(matrix["track1a_capital_blend"]["trigger_for_track3"]["condition"])
    hit = re.fullmatch(P24_TRIGGER_PATTERN, condition)
    if hit is None:
        raise ValueError(f"track1a_capital_blend.trigger_for_track3.condition 的登记变了：{condition!r}")
    if tuple(str(name) for name in matrix["track1a_capital_blend"]["trigger_for_track3"]["best_among"]) != P24_BEST_AMONG:
        raise ValueError("track1a_capital_blend.trigger_for_track3.best_among 的登记变了")
    sharpe, groups_of = {}, {}
    runs = root / P24_RUNS_DIR
    for cell in p24_all_cells(matrix):
        state = cell_state(runs / cell.id)
        if state["state"] != STATE_COMPLETED:
            raise FileNotFoundError(f"{cell.id} 尚未落盘（{state['state']}）：触发判定要求六格全部完成")
        summary = json.loads((runs / cell.id / "summary.json").read_text(encoding="utf-8"))
        sharpe[cell.id] = p24_median_sharpe(summary, base_tag)
        groups_of[cell.id] = {group: float(block["levels"][base_tag]["metrics"]["sharpe"]) for group, block in summary["groups"].items()}
    best = max(P24_BEST_AMONG, key=lambda name: (sharpe[name], -P24_BEST_AMONG.index(name)))
    values = list(groups_of[best].values())
    seed_range = max(values) - min(values)
    drops = {name: sharpe[P24_K1000_REFERENCE] - sharpe[name] for name in P24_K1000_CELLS}
    thresholds = {"median_sharpe_008": float(hit.group(1)), "seed_range": float(hit.group(2)), "max_k1000_drop": float(hit.group(3))}
    landed = root / P23_RUNS_DIR / "p23_blend_best_regime_d" / "summary.json"
    reference = json.loads(landed.read_text(encoding="utf-8")) if landed.exists() else None
    checks = {
        "median_sharpe_008": sharpe[best] > thresholds["median_sharpe_008"],
        "seed_range": seed_range <= thresholds["seed_range"],
        "max_k1000_drop": max(drops.values()) <= thresholds["max_k1000_drop"],
    }
    return {
        "stage": P24_STAGE, "track": "1a", "condition": condition, "thresholds": thresholds, "base_tag": base_tag,
        "median_sharpe_008": sharpe, "group_sharpes_008": groups_of, "track1a_best": best, "best_among": list(P24_BEST_AMONG),
        "seed_range": seed_range, "k1000_drop": drops, "k1000_reference": P24_K1000_REFERENCE, "max_k1000_drop": max(drops.values()),
        "reference_regime_d": None if reference is None else p24_median_sharpe(reference, base_tag),
        "checks": checks, "passed": all(checks.values()), "trigger_run": "p24_q_capb2_10_net",
        "rule": "三式同时成立才触发；未触发时 p24_q_capb2_10_net 严禁补跑（docs/PHASE24_REGISTER.md 第 5 节第 1 条、口径 K8）",
    }


# ======================================================================================
# 阶段二十四 Track 1B：融合预测 + R0_DEF + D 路径的零重训叠加格（docs/PHASE24_REGISTER.md 第 3.4 节第 8 条；对照阶段二十三的 REGIME_D）
# ======================================================================================
P24_BLEND_CELL = "p24_blend_csattn_reg_d"


def p24_blend_cell(matrix: Mapping[str, Any]) -> tuple[Cell23, float]:
    """矩阵 ``track1b_cs_attn.runs`` 里的零重训叠加格 → ``(阶段二十三的叠加格对象, 登记的 D 路径 resize_fraction)``。

    格的常数逐字取自矩阵：预测集 = ``zero_retrain_blend`` 那一场融合运行自己落盘的 ``predictions_g*.parquet``、路径 ``D``、Regime 模式 ``defensive``；
    与阶段二十三 ``REGIME_D`` 读 ``p23_blend_base_v2_r1`` 是同一条代码路径（:func:`p23_run_cell`），只换预测集。"""
    block = matrix["track1b_cs_attn"]
    blends = [run for run in block["runs"] if str(run.get("type")) == "zero_retrain_blend"]
    cells = [run for run in block["runs"] if str(run.get("type")) == "zero_retrain_cell"]
    if len(blends) != 1 or len(cells) != 1 or str(cells[0]["id"]) != P24_BLEND_CELL or str(cells[0]["source"]) != str(blends[0]["id"]):
        raise ValueError(f"track1b_cs_attn 的登记变了：期望恰好一场融合与一格叠加（{P24_BLEND_CELL}），得到 {block['runs']!r}")
    run = cells[0]
    if run.get("regime") not in b2f.REGIME_MODES or str(run["path"]) != "D" or run.get("resize_fraction") is None:
        raise ValueError(f"{P24_BLEND_CELL} 的登记变了：{run!r}（D 路径 + 已登记的 Regime 模式 + resize_fraction）")
    return Cell23(P24_BLEND_CELL, "1b", "overlay", mode=str(run["regime"]), prediction_run=str(run["source"]), path="D"), float(run["resize_fraction"])


def p24_blend_cell_markdown(summary: Mapping[str, Any]) -> str:
    """叠加格的报告 = 阶段二十三叠加格的报告，只换抬头（其余表格与说明逐字相同）。"""
    text = p23_cell_markdown(summary)
    first, rest = text.split("\n", 1)
    if not first.startswith("# 阶段二十三格 "):
        raise ValueError(f"阶段二十三叠加格报告的抬头变了：{first!r}")
    return f"# 阶段二十四 Track 1B 格 {summary['cell']}（融合预测 + R0_DEF + D 路径；对照阶段二十三的 REGIME_D，Track {summary['track']}，路径 {summary['path']}）\n" + rest


def p24_land_blend_cell(
    root: Path, matrix: Mapping[str, Any], worlds: P23Worlds, *, matrix24: Mapping[str, Any] | None = None, log: Callable[[str], None] = print
) -> Path:
    """跑阶段二十四 Track 1B 的叠加格并落盘（已落盘的格拒绝覆盖）。``matrix`` 是阶段二十三的矩阵（D 路径比例与执行基线的出处），
    ``matrix24`` 是阶段二十四的矩阵（缺省现读 ``docs/phase24_matrix.yaml``）。"""
    cell, resize = p24_blend_cell(matrix24 if matrix24 is not None else load_p24_matrix(root))
    rules = p23_rules(root, matrix, cell)
    if rules.resize_fraction != resize or rules.regime_scale_mode != cell.mode:
        raise ValueError(f"{cell.id}：阶段二十三矩阵的 D 路径比例 {rules.resize_fraction} / 模式 {rules.regime_scale_mode} 与阶段二十四登记 {resize} / {cell.mode} 不一致")
    log(f"[{cell.id}] Track 1B blend_overlay 路径 D + Regime {cell.mode} 预测集 {cell.prediction_run}")
    summary, details = p23_run_cell(root, matrix, cell, worlds, log=log)
    summary["stage"], summary["track"], summary["kind"] = P24_STAGE, "1b", "blend_overlay"
    return p24_write_cell(worlds.out_root, summary, details, p23_cell_snapshot(root, matrix, summary), markdown=p24_blend_cell_markdown)


# ======================================================================================
# 阶段二十五：正交新支柱（Track 1 中市值 Rank 21–55 / Track 2 短周期 8H·4H）的零重训格、最佳者选取与触发判定
# （docs/PHASE25_REGISTER.md 第 3.2 / 3.3 / 4 节；全部只用 21 折开发窗的开发面板，零重训、零调参；每格只跑一次）
# ======================================================================================
P25_MATRIX_PATH = "docs/phase25_matrix.yaml"
P25_STAGE = ai.STAGE_P25
P25_TRACKS = ("mid", "short")
P25_SECTION = {"mid": "track1_midcap_ai", "short": "track2_short_horizon_ai"}  # 矩阵里的段名
P25_OUT_DIR = {"mid": "reports/indep_ai/phase25_midcap", "short": "reports/indep_ai/phase25_short"}
P25_RUNS_DIR = {track: f"{folder}/runs" for track, folder in P25_OUT_DIR.items()}
P25_DETAIL_DIR = f"{LOCAL_ROOT}/p25_cells"
P25_TRIGGER_FILE = "trigger.json"
P25_PRIMARY = {"mid": "0.1000%", "short": "0.0800%"}  # 各轨的主计分档（中市值特意用更保守的 0.10% 档）
P25_GATE = {"mid": "pass_gate_k_mid", "short": "pass_gate_k_short"}
P25_BEST_PLACEHOLDER = {"mid": "mid_lgbm_best", "short": "short_best_run"}  # 矩阵里「最佳者」占位名：最佳者选定后才解析成真实来源
P25_BEST_LABEL = {"mid": "Mid_LGBM_best", "short": "Track2_best"}
P25_RECENT_START = "2023-12-01"  # 近 10 折（2023-12 ~ 2026-05）
P25_REGIME_D_RUN = "p23_blend_best_regime_d"  # 相关性判据的参照：Phase 23 的 Top-20 24H REGIME_D 格
P25_TRIGGER_RUN = {"mid": "p25_q3_midcap", "short": "p25_q3_short"}


@dataclass(frozen=True)
class Cell25:
    """阶段二十五的一个零重训格（登记在 ``docs/phase25_matrix.yaml`` 的 ``mandatory_cells``）：复用来源运行的组级预测，只换执行规则。"""

    id: str
    track: str  # "mid"（中市值 Rank 21–55）/ "short"（Top-20 短周期 8H / 4H）
    prediction_run: str  # 预测来源运行名（组级预测 ``predictions_g*.parquet`` 与配置 ``configs/indep_ai/<运行名>.yaml``）
    path: str = "A"  # A | D
    resize_fraction: float | None = None  # D 路径的同向调仓比例；None = A 路径
    mode: str = REGIME_OFF  # off | defensive
    defillama_lag: int = 1
    capital: float | None = None  # 受限格（1,000 U 离散成交）的初始权益；None = 连续数量
    min_notional: float | None = None

    @property
    def constrained(self) -> bool:
        return self.min_notional is not None


def p25_load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P25_MATRIX_PATH).read_text(encoding="utf-8"))


def p25_all_cells(matrix: Mapping[str, Any], *, best: Mapping[str, str] | None = None) -> list[Cell25]:
    """矩阵登记的全部格（训练场各记为 A 路径的一格，便于统一取数）：``best`` 给出占位名 → 真实来源的解析；
    占位名还没有解析时，依赖它的格暂不返回（先落盘来源格，最佳者才选定）。"""
    resolved = dict(best or {})
    cells: list[Cell25] = []
    by_id: dict[str, Cell25] = {}

    def add(cell: Cell25) -> None:
        cells.append(cell)
        by_id[cell.id] = cell

    for track in P25_TRACKS:
        section = matrix[P25_SECTION[track]]
        for run in section["mandatory_runs"]:
            add(Cell25(id=str(run["id"]), track=track, prediction_run=str(run["id"])))
        for item in section["mandatory_cells"]:
            source = str(item["source"])
            if source == P25_BEST_PLACEHOLDER[track]:
                if source not in resolved:
                    continue
                source = str(resolved[source])
            discrete = item.get("discrete") or {}
            template = by_id.get(source) if "path" not in item else None  # 来源是一个格（如 Mid_LGBM_best = 某个 D × Regime 格）：受限格沿用它的全部规则，只换资金档
            add(Cell25(
                id=str(item["id"]), track=track, prediction_run=template.prediction_run if template else source,
                path=template.path if template else str(item["path"]),  # 受限格矩阵不写 path：来源是训练场时就是 A 路径
                resize_fraction=template.resize_fraction if template else (None if item.get("resize_fraction") is None else float(item["resize_fraction"])),
                mode=template.mode if template else str(item.get("regime") or REGIME_OFF),
                capital=None if "initial_equity" not in discrete else float(discrete["initial_equity"]),
                min_notional=None if "min_notional" not in discrete else float(discrete["min_notional"]),
            ))
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("Phase 25 登记的格 ID 有重复")
    return cells


def p25_find_cell(matrix: Mapping[str, Any], cell_id: str, *, best: Mapping[str, str] | None = None) -> Cell25:
    for cell in p25_all_cells(matrix, best=best):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 25 登记的格清单里（或它的来源尚未解析）")


def p25_params_config(cell: Cell25) -> str:
    return f"configs/indep_ai/{cell.prediction_run}.yaml"


def p25_params(root: Path, cell: Cell25) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数（来源运行的配置；只换运行名）。"""
    return ai.load_params(yaml.safe_load((root / p25_params_config(cell)).read_text(encoding="utf-8")), run_id=cell.id)


def p25_rules(root: Path, matrix: Mapping[str, Any], cell: Cell25) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：来源运行的规则（执行档 / 预算 / 参与度硬帽 / 决策时钟都在它的配置里）+ 路径 + Regime + 资金档。"""
    rules = p25_params(root, cell).rules
    if (cell.path == "D") != (cell.resize_fraction is not None):
        raise ValueError(f"{cell.id}：D 路径与 resize_fraction 必须同时给出")
    if cell.path == "D":
        rules = dataclasses.replace(rules, resize_fraction=float(cell.resize_fraction))
    rules = dataclasses.replace(rules, regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag), execution_watch=True)
    if cell.constrained:
        rules = dataclasses.replace(
            rules, initial_equity=float(cell.capital), min_notional=float(cell.min_notional), reduce_exempt=True, min_notional_strict=False
        )
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    if rules.phase_budget is not None:
        raise ValueError(f"{cell.id}：Phase 25 只登记 A / D 两条路径")
    guard = matrix[P25_SECTION[cell.track]].get("trading_guard")
    if guard is not None and not math.isclose(rules.max_adv_participation or 0.0, float(guard["max_adv_participation"])):
        raise ValueError(f"{cell.id}：来源配置的 max_adv_participation 与矩阵登记的 trading_guard 不一致")
    return rules



class P25Worlds:
    """阶段二十五全部格共用的缓存：各来源运行自己的样本世界（中市值与短周期的 universe / window 不同，按四段指纹各建一个）、
    组级预测、Regime 序列。冒烟模式下预测一律是伪造的三组（``fabricated``，标签是来源目录）。"""

    def __init__(self, root: Path, *, smoke: bool = False, out_root: Path | None = None) -> None:
        self.root, self.smoke = root, smoke
        self.out_root = root if out_root is None else out_root
        self.worlds: dict[str, ai.World] = {}
        self.members: dict[str, dict[str, dict[str, Any]]] = {}
        self.sha: dict[str, dict[str, str]] = {}
        self.fabricated: dict[str, dict[str, dict[str, Any]]] = {}
        self.regimes: dict[tuple[str, int, str, int], Any] = {}

    def world(self, params: ai.AiParams) -> ai.World:
        use = ai.smoke_params(params) if self.smoke else params
        key = P23Worlds.key(params)
        if key not in self.worlds:
            self.worlds[key] = ai.build_world(use, smoke=self.smoke)
        return self.worlds[key]

    def source(self, cell: Cell25) -> Path:
        return self.root / LOCAL_ROOT / cell.prediction_run

    def groups(self, cell: Cell25, params: ai.AiParams, world: ai.World) -> tuple[dict[str, dict[str, Any]], Path]:
        source = self.source(cell)
        label = source.as_posix()
        if label in self.fabricated:
            return self.fabricated[label], source
        if self.smoke:
            raise ValueError("Phase 25 冒烟必须先登记伪造的组级预测（scripts/run_phase25_cells.py --smoke-test）")
        if label not in self.members:
            self.members[label] = dg.load_groups(world, params, source)
            self.sha[label] = {group: ai.sha256_file(source / f"predictions_{group}.parquet") for group in self.members[label]}
        return self.members[label], source

    def regime(self, cell: Cell25, world: ai.World) -> Any:
        """这一格消费的 Regime 序列（``off`` 返回 None）：系数只由模式、DefiLlama 滞后与面板小时轴决定。"""
        if cell.mode == b2f.REGIME_OFF:
            return None
        key = (cell.mode, int(cell.defillama_lag), world.dense.start.isoformat(), int(world.dense.n_hours))
        if key not in self.regimes:
            market = b2f.synthetic_batch2(world.dense)[1] if self.smoke else b2f.load_market(b2f.default_panel_dir())
            self.regimes[key] = b2f.regime_scale(market, cell.mode, start=world.dense.start, n_hours=world.dense.n_hours, defillama_lag=key[1])
        return self.regimes[key]


def p25_run_cell(root: Path, matrix: Mapping[str, Any], cell: Cell25, worlds: P25Worlds, *, log: Callable[[str], None] = print) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 25 格（每格只跑一次）：受限格只重放主计分档，其余格重放全部 5 档 + 日频相位。返回 (入库汇总, 逐单明细)。"""
    started = time.perf_counter()
    params = p25_params(root, cell)
    world = worlds.world(params)
    rules = p25_rules(root, matrix, cell)
    members, source = worlds.groups(cell, params, world)
    primary = P25_PRIMARY[cell.track]
    single = cell.constrained
    levels = {primary: params.cost.levels[primary]} if single else params.cost.levels
    phases = () if single else bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = worlds.regime(cell, world)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P25_STAGE, "track": cell.track, "kind": "cell", "path": cell.path,
        "mode": cell.mode, "defillama_lag": int(cell.defillama_lag), "prediction_run": cell.prediction_run,
        "constrained": single, "identity": False, "capital": float(rules.initial_equity), "min_notional": rules.min_notional,
        "min_notional_strict": rules.min_notional_strict, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt,
        "predictions": source.relative_to(worlds.root).as_posix(), "reused_predictions_from": source.relative_to(worlds.root).as_posix(),
        "rules_source": p25_params_config(cell), "primary_tag": primary,
        "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"primary_tag": primary, "base_tag": primary, "fee_one_way": params.cost.levels[primary].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members.values())),
        "prediction_sha256": worlds.sha.get(source.as_posix(), {}),
        "rules": _rules_dict(rules), "groups": {}, "execution": {},
        "path_switch": {"phase_budget": None, "resize_fraction": rules.resize_fraction},
    }
    if single:
        summary["path_switch"]["min_notional"] = {"capital": float(rules.initial_equity), "min_notional": float(rules.min_notional)}
    details: dict[str, pl.DataFrame] = {}
    for group, member in members.items():
        replayed = bt.replay(
            world.dense, world.universe.pools, dg.predictions_of(world, member), rules, levels, base_tag=primary, start=world.oos_start,
            end=world.oos_end, btc_ret=world.btc_ret, phases=phases, shock_top_quantile=params.shock_top_quantile, aux=world.aux,
            folds=world.folds, regime_scale=regime_scale,
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径）
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        if "phase_sensitivity" in replayed:  # decision_hours < 24：被跳过的 24H-only 相位如实标注（口径 K25-4）
            summary["phase_sensitivity"] = replayed["phase_sensitivity"]
        if "regime" in replayed:
            summary["regime"] = {
                "mode": cell.mode, "code": bt.REGIME_CODE[cell.mode], "defillama_lag": int(cell.defillama_lag), "rule": bt.REGIME_RULE, **replayed["regime"],
            }
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][primary]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:
            summary.setdefault("execution_watch", {})[group] = exposure_watch_stats(replayed.get("execution_watch"), replayed.get("execution_watch_coverage"))
        if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:
            details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][primary]['metrics']['sharpe']:.4f}（{primary} 档），成交 {replayed['fills'].height} 笔")
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def p25_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / str(summary["rules_source"])).read_text(encoding="utf-8"))
    cell = p25_find_cell(p25_load_matrix(root), str(summary["cell"]), best={P25_BEST_PLACEHOLDER[str(summary["track"])]: str(summary["prediction_run"])})
    resolved = yaml.safe_load(ai.snapshot(cfg, p25_params(root, cell)))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "kind", "path", "mode", "defillama_lag", "prediction_run", "capital", "min_notional", "min_notional_strict", "primary_tag")}
    head["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def _p25_cell_from_summary(summary: Mapping[str, Any]) -> Cell25:
    return Cell25(
        id=str(summary["cell"]), track=str(summary["track"]), prediction_run=str(summary["prediction_run"]), path=str(summary["path"]),
        resize_fraction=None if summary["path_switch"]["resize_fraction"] is None else float(summary["path_switch"]["resize_fraction"]),
        mode=str(summary.get("mode") or "off"), defillama_lag=int(summary.get("defillama_lag") or 1),
        capital=summary.get("capital") if summary.get("constrained") else None,
        min_notional=summary.get("min_notional") if summary.get("constrained") else None,
    )


def p25_cell_markdown(summary: Mapping[str, Any]) -> str:
    """格汇总的 Markdown（只描述）：主计分档各集成组的净夏普 / 年化收益 / 最大回撤 / 年化单边换手，另列 0.15% 压力档与相位下限。"""
    primary = str(summary["primary_tag"])
    lines = [
        f"# {summary['cell']} — 阶段二十五零重训格（Track {summary['track']} / 路径 {summary['path']}"
        + ("" if summary.get("mode") in (None, "off") else f" / Regime {summary['mode']}") + "）", "",
        f"- 来源运行的组级预测：`{summary['prediction_run']}`；规则来源：`{summary['rules_source']}`",
        f"- 窗口：{summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；主计分档 {primary}",
        f"- 执行档：开仓 {summary['tier']['entry']:.4f} / 平仓 {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:.2f}；D 路径 resize_fraction = {summary['path_switch']['resize_fraction']}",
        "",
        f"| 集成组 | 净夏普（{primary}） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["groups"].items():
        level, stress = block["levels"][primary], block["levels"].get("0.1500%")
        phase_low = min((float(item["metrics"]["sharpe"]) for item in block["phases"].values()), default=None)
        lines.append(
            f"| {group} | {level['metrics']['sharpe']:.4f} | {level['metrics']['ann_return']:.2%} | {level['metrics']['max_drawdown']:.2%} | "
            f"{level.get('turnover_annual', float('nan')):.1f}× | {'—' if stress is None else format(stress['metrics']['sharpe'], '.4f')} | "
            f"{'—' if phase_low is None else format(phase_low, '.4f')} |"
        )
    if summary.get("phase_sensitivity"):
        note = summary["phase_sensitivity"]
        lines += ["", f"- 相位表：适用 {note['applicable_hours']}；{note['note']}（被跳过：{note['not_applicable_hours']}）"]
    if summary.get("constrained"):
        lines += ["", f"- 1,000 U 离散成交格：初始权益 {summary['capital']:.0f} U、最小名义 {summary['min_notional']:.0f} U；拒单与成交统计见 `execution`。"]
    lines += ["", "- 每格只跑一次、零调参；本文件只描述，判定见本轨的 `trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def p25_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 25 格落盘（与阶段二十二 / 二十三同一状态机）：``summary.json`` → ``_source.json`` → 报告与快照 → ``_complete.json``；已落盘的格拒绝覆写。"""
    runs = root / P25_RUNS_DIR[str(summary["track"])] / str(summary["cell"])
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")
    detail = root / P25_DETAIL_DIR / str(summary["cell"])
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    _write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps({"cell": str(summary["cell"]), "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=1) + "\n",
    )
    (runs / "summary.md").write_text(p25_cell_markdown(summary), encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def p25_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell25, worlds: P25Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 25 格并落盘（已落盘的格拒绝覆盖）。"""
    what = "D 路径" if cell.path == "D" else "A 路径"
    log(f"[{cell.id}] Track {cell.track} {what} 预测集 {cell.prediction_run}" + ("" if cell.mode == b2f.REGIME_OFF else f" + Regime {cell.mode}"))
    summary, details = p25_run_cell(root, matrix, cell, worlds, log=log)
    return p25_write_cell(worlds.out_root, summary, details, p25_cell_snapshot(root, summary))



def _p25_units(summary: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """汇总里的逐集成组结果：训练场在 ``runs``、零重训格在 ``groups``。"""
    units = summary.get("groups") or summary.get("runs")
    if not units:
        raise KeyError(f"{summary.get('cell') or summary.get('run_id')}：汇总里没有 groups / runs")
    return units


def p25_summary_path(root: Path, cell: Cell25) -> Path:
    if cell.id == cell.prediction_run and cell.path == "A" and not cell.constrained:  # 训练场自己的汇总
        return root / "reports/indep_ai" / cell.id / "summary.json"
    return root / P25_RUNS_DIR[cell.track] / cell.id / "summary.json"


def p25_load_summary(root: Path, cell: Cell25) -> dict[str, Any]:
    path = p25_summary_path(root, cell)
    if not path.exists():
        raise FileNotFoundError(f"{cell.id} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def _p25_sharpes(summary: Mapping[str, Any], tag: str) -> list[float]:
    return [float(block["levels"][tag]["metrics"]["sharpe"]) for block in _p25_units(summary).values()]


def p25_median_sharpe(summary: Mapping[str, Any], tag: str) -> float:
    """某成本档跨集成组的中位净夏普。"""
    return float(np.median(_p25_sharpes(summary, tag)))


def p25_seed_range(summary: Mapping[str, Any], tag: str) -> float:
    values = _p25_sharpes(summary, tag)
    return max(values) - min(values)


def p25_turnover(summary: Mapping[str, Any], tag: str) -> float:
    """某成本档跨集成组的中位年化单边换手（按初始权益归一化；训练场的初始权益都是 1.0）。"""
    out = []
    for block in _p25_units(summary).values():
        level = block["levels"][tag]
        out.append(float(level["turnover_annual"]) if "turnover_annual" in level else 12.0 * float(level["turnover"]["monthly_one_way_turnover"]))
    return float(np.median(out))


def p25_daily(summary: Mapping[str, Any], tag: str) -> dict[str, tuple[list[str], np.ndarray]]:
    """某成本档各集成组的 (日日期, 日收益)。"""
    return {
        unit: (list(block["levels"][tag]["daily_dates"]), np.asarray(block["levels"][tag]["daily_returns"], dtype=np.float64))
        for unit, block in _p25_units(summary).items()
    }


def p25_recent_sharpe(summary: Mapping[str, Any], tag: str, start: str = P25_RECENT_START) -> float:
    """近 10 折（``start`` 起）日收益的净夏普，跨集成组中位数（口径 K25-8）。"""
    out = []
    for dates, returns in p25_daily(summary, tag).values():
        mask = np.asarray(dates) >= start
        out.append(bt.sharpe_of(returns[mask]))
    return float(np.median(out))


def p25_abs_corr_vs_regime_d(root: Path, summary: Mapping[str, Any], tag: str, *, reference_tag: str = "0.0800%") -> float | None:
    """与 Phase 23 ``p23_blend_best_regime_d`` 的日收益 Pearson 相关（同代号集成组配对、全窗 21 折逐日对齐），跨组中位的绝对值；参照未落盘时 None。"""
    path = root / P23_RUNS_DIR / P25_REGIME_D_RUN / "summary.json"
    if not path.exists():
        return None
    reference = p25_daily(json.loads(path.read_text(encoding="utf-8")), reference_tag)
    out = []
    for unit, (dates, returns) in p25_daily(summary, tag).items():
        if unit not in reference:
            continue
        ref_dates, ref_returns = reference[unit]
        if dates != ref_dates:
            raise RuntimeError(f"{summary.get('cell') or summary.get('run_id')} 组 {unit} 的日收益日期向量与 {P25_REGIME_D_RUN} 不一致，无法逐日对齐")
        out.append(abs(float(np.corrcoef(returns, ref_returns)[0, 1])))
    return float(np.median(out)) if out else None


def _p25_pick(order: list[str], scored: Mapping[str, float]) -> str:
    return max(order, key=lambda name: (scored[name], -order.index(name)))  # 同分取登记顺序靠前的


def _p25_scored(root: Path, cells: Sequence[Cell25], tag: str) -> tuple[list[str], dict[str, float]]:
    order = [cell.id for cell in cells]
    return order, {cell.id: p25_median_sharpe(p25_load_summary(root, cell), tag) for cell in cells}


def p25_mid_best(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """口径 K25-9：``Mid_LGBM_best`` = 2 场训练 + 4 个来源已定的格共 6 个里主计分档跨组中位净夏普的机械最大者。"""
    cells = [cell for cell in p25_all_cells(matrix) if cell.track == "mid"]
    order, scored = _p25_scored(root, cells, P25_PRIMARY["mid"])
    best = p25_find_cell(matrix, _p25_pick(order, scored))
    return {
        "label": P25_BEST_LABEL["mid"], "placeholder": P25_BEST_PLACEHOLDER["mid"], "cell": best.id, "source_run": best.prediction_run,
        "path": best.path, "mode": best.mode, "order": order, "scored": scored,
    }


def p25_short_best_run(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """口径 K25-9：``short_best_run`` = 3 场训练里 0.08% 档跨组中位净夏普的机械最大者（两个格的预测来源）。"""
    cells = [p25_find_cell(matrix, str(run["id"])) for run in matrix[P25_SECTION["short"]]["mandatory_runs"]]
    order, scored = _p25_scored(root, cells, "0.0800%")
    return {"placeholder": P25_BEST_PLACEHOLDER["short"], "run": _p25_pick(order, scored), "order": order, "scored": scored}


def p25_track2_best(root: Path, matrix: Mapping[str, Any], best_run: str) -> dict[str, Any]:
    """规格书 2.3：``Track2_best`` = 3 场训练 + 2 个格共 5 个里 0.08% 档跨组中位净夏普的机械最大者。"""
    resolved = {P25_BEST_PLACEHOLDER["short"]: best_run}
    cells = [cell for cell in p25_all_cells(matrix, best=resolved) if cell.track == "short"]
    order, scored = _p25_scored(root, cells, "0.0800%")
    best = p25_find_cell(matrix, _p25_pick(order, scored), best=resolved)
    return {
        "label": P25_BEST_LABEL["short"], "cell": best.id, "source_run": best.prediction_run, "path": best.path, "mode": best.mode,
        "order": order, "scored": scored,
    }


def _p25_candidate_table(root: Path, matrix: Mapping[str, Any], scored: Mapping[str, float], tag: str, *, best: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cell_id, value in scored.items():
        cell = p25_find_cell(matrix, cell_id, best=best)
        summary = p25_load_summary(root, cell)
        out[cell_id] = {
            "source_run": cell.prediction_run, "path": cell.path, "mode": cell.mode, "constrained": cell.constrained,
            "median_sharpe": value, "seed_range": p25_seed_range(summary, tag), "ann_turnover": p25_turnover(summary, tag),
        }
    return out


def p25_mid_trigger(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """K_MID：Mid_LGBM_best 与两个受限格全部落盘之后的触发判定（只读；阈值逐项取自矩阵的 ``pass_gate_k_mid``）。"""
    track, primary = "mid", P25_PRIMARY["mid"]
    best = p25_mid_best(root, matrix)
    resolved = {P25_BEST_PLACEHOLDER[track]: best["cell"]}
    discrete = {cell.min_notional: cell for cell in p25_all_cells(matrix, best=resolved) if cell.track == track and cell.constrained}
    if sorted(discrete) != [5.0, 10.0]:
        raise ValueError("中市值轨道的受限格应当是 min_notional 5 / 10 的两个")
    gate = matrix[P25_SECTION[track]][P25_GATE[track]]
    summary = p25_load_summary(root, p25_find_cell(matrix, best["cell"]))
    reference_sharpe = p25_median_sharpe(summary, primary)
    values = {
        "median_sharpe_010": reference_sharpe,
        "median_sharpe_015": p25_median_sharpe(summary, "0.1500%"),
        "recent10_sharpe_010": p25_recent_sharpe(summary, primary),
        "ann_turnover": p25_turnover(summary, primary),
        "k1000_u5_drop": reference_sharpe - p25_median_sharpe(p25_load_summary(root, discrete[5.0]), primary),
        "k1000_u10_drop": reference_sharpe - p25_median_sharpe(p25_load_summary(root, discrete[10.0]), primary),
        "abs_corr_vs_regime_d": p25_abs_corr_vs_regime_d(root, summary, "0.0800%"),
        "abs_corr_vs_regime_d_primary": p25_abs_corr_vs_regime_d(root, summary, primary, reference_tag=primary),
    }
    checks = {
        "median_sharpe_010": values["median_sharpe_010"] >= float(gate["min_sharpe_010"]),
        "median_sharpe_015": values["median_sharpe_015"] >= float(gate["min_sharpe_015"]),
        "recent10_sharpe_010": values["recent10_sharpe_010"] >= float(gate["min_recent10_sharpe_010"]),
        "turnover_and_k1000_u5": values["ann_turnover"] <= float(gate["max_ann_turnover"]) and values["k1000_u5_drop"] <= float(gate["max_k1000_u5_drop"]),
        "abs_corr_vs_regime_d": values["abs_corr_vs_regime_d"] is not None and values["abs_corr_vs_regime_d"] <= float(gate["max_abs_corr_vs_regime_d"]),
    }
    return {
        "stage": P25_STAGE, "track": track, "gate": "K_MID", "primary_tag": primary, "thresholds": gate,
        "best": {key: best[key] for key in ("label", "placeholder", "cell", "source_run", "path", "mode")},
        "candidates": _p25_candidate_table(root, matrix, best["scored"], primary, best={}),
        "values": values, "checks": checks, "passed": all(checks.values()), "trigger_run": P25_TRIGGER_RUN[track],
        "rule": "五条同时满足才过线；未过线时条件 GPU 训练 p25_mid_mlp_28 / 融合两场与联合运行 p25_q3_midcap 严禁补跑",
        "conventions": {"recent_start": P25_RECENT_START, "corr_tag": "两侧同取 0.08% 基准档（口径 K25-6）", "k1000_reference": best["cell"], "k1000_tag": primary},
    }



def p25_short_trigger(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """K_SHORT：三场训练与两个格全部落盘之后的触发判定（只读；阈值逐项取自矩阵的 ``pass_gate_k_short``）。"""
    track = "short"
    best_run = p25_short_best_run(root, matrix)
    resolved = {P25_BEST_PLACEHOLDER[track]: best_run["run"]}
    best = p25_track2_best(root, matrix, best_run["run"])
    gate = matrix[P25_SECTION[track]][P25_GATE[track]]
    summary = p25_load_summary(root, p25_find_cell(matrix, best["cell"], best=resolved))
    values = {
        "median_sharpe_008": p25_median_sharpe(summary, "0.0800%"),
        "median_sharpe_015": p25_median_sharpe(summary, "0.1500%"),
        "recent10_sharpe_008": p25_recent_sharpe(summary, "0.0800%"),
        "ann_turnover": p25_turnover(summary, "0.0800%"),
        "abs_corr_vs_regime_d": p25_abs_corr_vs_regime_d(root, summary, "0.0800%"),
    }
    checks = {
        "median_sharpe_008": values["median_sharpe_008"] >= float(gate["min_sharpe_008"]),
        "median_sharpe_015": values["median_sharpe_015"] >= float(gate["min_sharpe_015"]),
        "recent10_sharpe_008": values["recent10_sharpe_008"] >= float(gate["min_recent10_sharpe_008"]),
        "ann_turnover": values["ann_turnover"] <= float(gate["max_ann_turnover"]),
        "abs_corr_vs_regime_d": values["abs_corr_vs_regime_d"] is not None and values["abs_corr_vs_regime_d"] <= float(gate["max_abs_corr_vs_regime_d"]),
    }
    return {
        "stage": P25_STAGE, "track": track, "gate": "K_SHORT", "primary_tag": "0.0800%", "thresholds": gate,
        "best_run": {key: best_run[key] for key in ("placeholder", "run")},
        "best": {key: best[key] for key in ("label", "cell", "source_run", "path", "mode")},
        "candidates": _p25_candidate_table(root, matrix, best["scored"], "0.0800%", best=resolved),
        "values": values, "checks": checks, "passed": all(checks.values()), "trigger_run": P25_TRIGGER_RUN[track],
        "rule": "五条同时满足才进 Track 4；未过线时联合运行 p25_q3_short 严禁补跑",
        "conventions": {"recent_start": P25_RECENT_START, "corr_tag": "两侧同取 0.08% 基准档（口径 K25-6）"},
    }


def p25_write_trigger(root: Path, trigger: Mapping[str, Any]) -> Path:
    """触发判定落盘（只写一次；已存在即拒绝覆写）。"""
    path = root / P25_OUT_DIR[str(trigger["track"])] / P25_TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} 已经存在：触发判定只写一次")
    _write_atomic(path, json.dumps(trigger, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    return path


# ======================================================================================
# 阶段二十六 Track 2：慢周期（72H / 168H）异构 AI 的零重训格与 K_SLOW 触发判定
# （docs/PHASE26_REGISTER.md 第 4 节口径 K26-6 / K26-7；全部只用 21 折开发窗的开发面板，零重训、零调参；每格只跑一次）
# ======================================================================================
P26_MATRIX_PATH = "docs/phase26_matrix.yaml"
P26_STAGE = ai.STAGE_P26
P26_SECTION = "track2_slow_horizon_ai"
P26_OUT_DIR = "reports/indep_ai/phase26_slow"
P26_RUNS_DIR = f"{P26_OUT_DIR}/runs"
P26_DETAIL_DIR = f"{LOCAL_ROOT}/p26_cells"
P26_TRIGGER_FILE = "trigger.json"
P26_GATE = "pass_gate_k_slow"
P26_PRIMARY = "0.0800%"
P26_RECENT_START = "2023-12-01"  # 近 10 折（2023-12 ~ 2026-05）
P26_REGIME_D_RUN = P25_REGIME_D_RUN  # 相关性判据的参照：Phase 23 的 Top-20 24H REGIME_D 格
P26_TRIGGER_RUN = "p26_q3_slow"
P26_MAX_SEED_RANGE = "max_seed_range_for_q3"  # 进 Q_v3 的极差条件（不是五条判据之一）


@dataclass(frozen=True)
class Cell26:
    """阶段二十六 Track 2 的一个零重训格（登记在 ``docs/phase26_matrix.yaml`` 的 ``track2_slow_horizon_ai.mandatory_cells``）：
    复用来源运行的组级预测，只换执行规则（路径 / 调仓日历 / Regime）。"""

    id: str
    prediction_run: str  # 预测来源运行名（训练场或融合运行；组级预测 ``predictions_g*.parquet`` 与配置 ``configs/indep_ai/<运行名>.yaml``）
    stride: int = 1  # 主动调仓日历：每 stride 个自然日一个主动决策日（1 = 每天决策；跳过日只停主动信号，风险控制 / 退池 / 缺线保护 / 资金费结算照旧）
    path: str = "A"  # A | D
    resize_fraction: float | None = None  # D 路径的同向调仓比例；None = A 路径
    mode: str = REGIME_OFF  # off | defensive
    defillama_lag: int = 1


def p26_load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P26_MATRIX_PATH).read_text(encoding="utf-8"))


def p26_all_cells(matrix: Mapping[str, Any]) -> list[Cell26]:
    """矩阵登记的全部零重训格（来源都是来源已定的训练场或融合运行，登记顺序即落盘顺序）。"""
    cells = [
        Cell26(
            id=str(item["id"]), prediction_run=str(item["source"]), stride=int(item["stride"]), path=str(item["path"]),
            resize_fraction=None if item.get("resize_fraction") is None else float(item["resize_fraction"]),
            mode=str(item.get("regime") or REGIME_OFF),
        )
        for item in matrix[P26_SECTION]["mandatory_cells"]
    ]
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("Phase 26 登记的格 ID 有重复")
    return cells


def p26_find_cell(matrix: Mapping[str, Any], cell_id: str) -> Cell26:
    for cell in p26_all_cells(matrix):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 26 登记的格清单里")


def p26_params_config(cell: Cell26) -> str:
    return f"configs/indep_ai/{cell.prediction_run}.yaml"


def p26_params(root: Path, cell: Cell26) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数（来源运行的配置；只换运行名）。"""
    return ai.load_params(yaml.safe_load((root / p26_params_config(cell)).read_text(encoding="utf-8")), run_id=cell.id)


def p26_rules(root: Path, cell: Cell26) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：来源运行的规则（执行档 / 预算 / 决策时钟都在它的配置里）+ 路径 + 调仓日历 + Regime（口径 K26-6）。"""
    rules = p26_params(root, cell).rules
    if (cell.path == "D") != (cell.resize_fraction is not None):
        raise ValueError(f"{cell.id}：D 路径与 resize_fraction 必须同时给出")
    if cell.path == "D":
        rules = dataclasses.replace(rules, resize_fraction=float(cell.resize_fraction))
    if int(cell.stride) != 1:
        rules = dataclasses.replace(rules, decision_stride_days=int(cell.stride), decision_day_phase=0)
    rules = dataclasses.replace(rules, regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag), execution_watch=True)
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    if rules.phase_budget is not None:
        raise ValueError(f"{cell.id}：Phase 26 只登记 A / D 两条路径")
    return rules


class P26Worlds(P25Worlds):
    """阶段二十六全部格共用的缓存（各来源运行自己的样本世界按四段指纹各建一个、组级预测、Regime 序列）；冒烟模式同阶段二十五。"""


def p26_run_cell(root: Path, matrix: Mapping[str, Any], cell: Cell26, worlds: P26Worlds, *, log: Callable[[str], None] = print) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 26 格（每格只跑一次）：全部 5 档 + 日频相位。返回 (入库汇总, 逐单明细)。"""
    started = time.perf_counter()
    params = p26_params(root, cell)
    world = worlds.world(params)
    rules = p26_rules(root, cell)
    members, source = worlds.groups(cell, params, world)
    primary = P26_PRIMARY
    levels, phases = params.cost.levels, bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = worlds.regime(cell, world)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P26_STAGE, "track": "slow", "kind": "cell", "path": cell.path,
        "mode": cell.mode, "defillama_lag": int(cell.defillama_lag), "stride": int(cell.stride), "prediction_run": cell.prediction_run,
        "constrained": False, "identity": False, "capital": float(rules.initial_equity), "min_notional": rules.min_notional,
        "min_notional_strict": rules.min_notional_strict, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt,
        "predictions": source.relative_to(worlds.root).as_posix(), "reused_predictions_from": source.relative_to(worlds.root).as_posix(),
        "rules_source": p26_params_config(cell), "primary_tag": primary,
        "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"primary_tag": primary, "base_tag": primary, "fee_one_way": params.cost.levels[primary].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members.values())),
        "prediction_sha256": worlds.sha.get(source.as_posix(), {}),
        "rules": _rules_dict(rules), "groups": {}, "execution": {},
        "path_switch": {
            "phase_budget": None, "resize_fraction": rules.resize_fraction,
            "decision_stride_days": rules.decision_stride_days, "decision_day_phase": rules.decision_day_phase,
        },
    }
    details: dict[str, pl.DataFrame] = {}
    for group, member in members.items():
        replayed = bt.replay(
            world.dense, world.universe.pools, dg.predictions_of(world, member), rules, levels, base_tag=primary, start=world.oos_start,
            end=world.oos_end, btc_ret=world.btc_ret, phases=phases, shock_top_quantile=params.shock_top_quantile, aux=world.aux,
            folds=world.folds, regime_scale=regime_scale,
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径）
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        if "regime" in replayed:
            summary["regime"] = {
                "mode": cell.mode, "code": bt.REGIME_CODE[cell.mode], "defillama_lag": int(cell.defillama_lag), "rule": bt.REGIME_RULE, **replayed["regime"],
            }
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][primary]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:
            summary.setdefault("execution_watch", {})[group] = exposure_watch_stats(replayed.get("execution_watch"), replayed.get("execution_watch_coverage"))
        if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:
            details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][primary]['metrics']['sharpe']:.4f}（{primary} 档），成交 {replayed['fills'].height} 笔")
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def p26_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / str(summary["rules_source"])).read_text(encoding="utf-8"))
    cell = p26_find_cell(p26_load_matrix(root), str(summary["cell"]))
    resolved = yaml.safe_load(ai.snapshot(cfg, p26_params(root, cell)))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "kind", "path", "mode", "defillama_lag", "stride", "prediction_run", "capital", "min_notional", "primary_tag")}
    head["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def _p26_cell_from_summary(summary: Mapping[str, Any]) -> Cell26:
    return Cell26(
        id=str(summary["cell"]), prediction_run=str(summary["prediction_run"]), stride=int(summary["stride"]), path=str(summary["path"]),
        resize_fraction=None if summary["path_switch"]["resize_fraction"] is None else float(summary["path_switch"]["resize_fraction"]),
        mode=str(summary.get("mode") or "off"), defillama_lag=int(summary.get("defillama_lag") or 1),
    )


def p26_cell_markdown(summary: Mapping[str, Any]) -> str:
    """格汇总的 Markdown（只描述）：主计分档各集成组的净夏普 / 年化收益 / 最大回撤 / 年化单边换手，另列 0.15% 压力档与相位下限。"""
    primary = str(summary["primary_tag"])
    what = "D 路径" if summary["path"] == "D" else "A 路径"
    lines = [
        f"# {summary['cell']} — 阶段二十六 Track 2 零重训格（{what}"
        + ("" if summary.get("mode") in (None, "off") else f" / Regime {summary['mode']}") + ("" if int(summary["stride"]) == 1 else f" / 每 {summary['stride']} 日调仓") + "）", "",
        f"- 来源运行的组级预测：`{summary['prediction_run']}`；规则来源：`{summary['rules_source']}`",
        f"- 窗口：{summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；主计分档 {primary}",
        f"- 执行档：开仓 {summary['tier']['entry']:.4f} / 平仓 {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:.2f}；D 路径 resize_fraction = {summary['path_switch']['resize_fraction']}；"
        f"调仓日历 decision_stride_days = {summary['path_switch']['decision_stride_days']}（相位 {summary['path_switch']['decision_day_phase']} 时）",
        "",
        f"| 集成组 | 净夏普（{primary}） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["groups"].items():
        level, stress = block["levels"][primary], block["levels"].get("0.1500%")
        phase_low = min((float(item["metrics"]["sharpe"]) for item in block["phases"].values()), default=None)
        lines.append(
            f"| {group} | {level['metrics']['sharpe']:.4f} | {level['metrics']['ann_return']:.2%} | {level['metrics']['max_drawdown']:.2%} | "
            f"{level.get('turnover_annual', float('nan')):.1f}× | {'—' if stress is None else format(stress['metrics']['sharpe'], '.4f')} | "
            f"{'—' if phase_low is None else format(phase_low, '.4f')} |"
        )
    if summary.get("execution_watch"):
        lines += ["", "- 成交之后的全账户事后敞口观测（`execution_watch`）只观测、不补成交；逐组统计见 `summary.json`。"]
    lines += ["", "- 每格只跑一次、零调参；本文件只描述，判定见本轨的 `trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def p26_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 26 格落盘（与阶段二十二 ~ 二十五同一状态机）：``summary.json`` → ``_source.json`` → 报告与快照 → ``_complete.json``；已落盘的格拒绝覆写。"""
    runs = root / P26_RUNS_DIR / str(summary["cell"])
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")
    detail = root / P26_DETAIL_DIR / str(summary["cell"])
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    _write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps({"cell": str(summary["cell"]), "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=1) + "\n",
    )
    (runs / "summary.md").write_text(p26_cell_markdown(summary), encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def p26_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell26, worlds: P26Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 26 格并落盘（已落盘的格拒绝覆盖）。"""
    what = "D 路径" if cell.path == "D" else "A 路径"
    log(
        f"[{cell.id}] Track 2 {what} 预测集 {cell.prediction_run}" + ("" if int(cell.stride) == 1 else f" 每 {cell.stride} 日调仓")
        + ("" if cell.mode == b2f.REGIME_OFF else f" + Regime {cell.mode}")
    )
    summary, details = p26_run_cell(root, matrix, cell, worlds, log=log)
    return p26_write_cell(worlds.out_root, summary, details, p26_cell_snapshot(root, summary))


def p26_summary_path(root: Path, cell: Cell26) -> Path:
    return root / P26_RUNS_DIR / cell.id / "summary.json"


def p26_load_summary(root: Path, cell: Cell26) -> dict[str, Any]:
    path = p26_summary_path(root, cell)
    if not path.exists():
        raise FileNotFoundError(f"{cell.id} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p26_candidate_order(matrix: Mapping[str, Any]) -> list[tuple[str, str]]:
    """K_SLOW 的 14 个候选（登记顺序）：训练场 / 融合运行 8 个 + 零重训格 6 个，附类别（run / blend / cell）。"""
    order = [(str(item["id"]), "blend" if str(item.get("type")) == "zero_retrain_blend" else "run") for item in matrix[P26_SECTION]["mandatory_runs"]]
    return order + [(cell.id, "cell") for cell in p26_all_cells(matrix)]


def p26_load_candidate(root: Path, matrix: Mapping[str, Any], name: str, kind: str) -> dict[str, Any]:
    if kind == "cell":
        return p26_load_summary(root, p26_find_cell(matrix, name))
    path = root / "reports/indep_ai" / name / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{name} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p26_slow_trigger(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """K_SLOW：4 场 LGBM + 2 场 MLP + 2 场融合 + 6 个格全部落盘之后的触发判定（只读；阈值逐项取自矩阵的 ``pass_gate_k_slow``；口径 K26-7）。"""
    gate = matrix[P26_SECTION][P26_GATE]
    candidates: dict[str, dict[str, Any]] = {}
    for name, kind in p26_candidate_order(matrix):
        summary = p26_load_candidate(root, matrix, name, kind)
        values = {
            "median_sharpe_008": p25_median_sharpe(summary, P26_PRIMARY),
            "median_sharpe_015": p25_median_sharpe(summary, "0.1500%"),
            "recent10_sharpe_008": p25_recent_sharpe(summary, P26_PRIMARY, start=P26_RECENT_START),
            "ann_turnover": p25_turnover(summary, P26_PRIMARY),
            "abs_corr_vs_regime_d": p25_abs_corr_vs_regime_d(root, summary, P26_PRIMARY),
        }
        checks = {
            "median_sharpe_008": values["median_sharpe_008"] >= float(gate["min_sharpe_008"]),
            "median_sharpe_015": values["median_sharpe_015"] >= float(gate["min_sharpe_015"]),
            "recent10_sharpe_008": values["recent10_sharpe_008"] >= float(gate["min_recent10_sharpe_008"]),
            "ann_turnover": values["ann_turnover"] <= float(gate["max_ann_turnover"]),
            "abs_corr_vs_regime_d": values["abs_corr_vs_regime_d"] is not None and values["abs_corr_vs_regime_d"] <= float(gate["max_abs_corr_vs_regime_d"]),
        }
        seed_range = p25_seed_range(summary, P26_PRIMARY)
        candidates[name] = {
            "kind": kind, "source": str(summary.get("prediction_run") or summary.get("reused_predictions_from") or name),
            "path": str(summary.get("path") or "A"), "mode": str(summary.get("mode") or "off"), "stride": int(summary.get("stride") or 1),
            **values, "seed_range_008": seed_range, "checks": checks, "passed": all(checks.values()),
            "q3_eligible": all(checks.values()) and seed_range <= float(gate[P26_MAX_SEED_RANGE]),
        }
    eligible = [name for name, item in candidates.items() if item["q3_eligible"]]
    best = max(eligible, key=lambda name: (candidates[name]["median_sharpe_008"], -list(candidates).index(name))) if eligible else None  # 同分取登记顺序靠前的
    return {
        "stage": P26_STAGE, "track": "slow", "gate": "K_SLOW", "primary_tag": P26_PRIMARY, "thresholds": gate,
        "candidates": candidates,
        "passed": best is not None,
        "best": None if best is None else {"label": "Track2_best", "candidate": best, **{key: candidates[best][key] for key in ("kind", "source", "path", "mode", "stride", "median_sharpe_008", "seed_range_008")}},
        "n_passed": sum(item["passed"] for item in candidates.values()), "trigger_run": P26_TRIGGER_RUN,
        "rule": "五条同时满足才过线；Track2_best = 过线者里 0.08% 档跨组中位净夏普最高且种子组极差 <= max_seed_range_for_q3 的一个；都不满足则 K_SLOW 不过线，联合运行 p26_q3_slow 严禁补跑",
        "conventions": {"recent_start": P26_RECENT_START, "corr_tag": "两侧同取 0.08% 基准档", "seed_range": "三个集成组 0.08% 档净夏普 max − min"},
    }


def p26_write_trigger(root: Path, trigger: Mapping[str, Any]) -> Path:
    """触发判定落盘（只写一次；已存在即拒绝覆写）。"""
    path = root / P26_OUT_DIR / P26_TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} 已经存在：触发判定只写一次")
    _write_atomic(path, json.dumps(trigger, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    return path


def p26_seal_cell(runs: Path) -> Path:
    """给由包外入口落盘的一格（Track 3 统计套利的 Regime 叠加格：三件套由 ``src/stat_arb`` 自己写出）补生成依据与完成标记——
    同一状态机（源结果 → 生成依据 → 派生文件 → 完成标记）；已有标记 / 生成依据的格拒绝覆写。"""
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in (COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")
    problems = _artifact_problems(runs)
    if problems:
        raise ValueError(f"{runs.as_posix()} 的入库产物不成器，不写生成依据与完成标记：" + "；".join(problems))
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps({"cell": runs.name, "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=1) + "\n",
    )
    return _seal_cell(runs)


# ======================================================================================
# 阶段二十七 Track 1 / Track 2：慢周期量纲修复的零重训格与 K_SLOW27 触发判定
# （docs/PHASE27_REGISTER.md 第 3.2 / 3.3 节与口径 K27-3 / K27-4；全部只用 21 折开发窗的开发面板，零重训、零调参；每格只跑一次）
# ======================================================================================
P27_MATRIX_PATH = "docs/phase27_matrix.yaml"
P27_STAGE = ai.STAGE_P27
P27_T1_SECTION = "track1_dimensional_repair_cells"
P27_T2_SECTION = "track2_scale_aligned_and_336h"
P27_OUT_DIR = "reports/indep_ai/phase27_slow"
P27_RUNS_DIR = f"{P27_OUT_DIR}/runs"
P27_DETAIL_DIR = f"{LOCAL_ROOT}/p27_cells"
P27_TRIGGER_FILE = "trigger.json"
P27_GATE = "pass_gate_k_slow27"
P27_PRIMARY = "0.0800%"
P27_RECENT_START = "2023-12-01"  # 近 10 折（2023-12 ~ 2026-05）
P27_REGIME_D_RUN = P25_REGIME_D_RUN  # 相关性判据的参照：Phase 23 的 Top-20 24H REGIME_D 格
P27_TRIGGER_RUN = "p27_q3_dual_ai_05"
P27_MAX_SEED_RANGE = "max_seed_range_for_q3"  # 进 Q_v3 的极差条件（不是五条判据之一）
P27_EMA_RESET_GAP_DAYS = bt.PRED_EMA_RESET_GAP_DAYS


@dataclass(frozen=True)
class Cell27:
    """阶段二十七的一个零重训格（登记在 ``docs/phase27_matrix.yaml`` 的 ``track1_dimensional_repair_cells.mandatory_cells``（Track 1 的 8 格）与
    ``track2_scale_aligned_and_336h.mandatory_cells``（Track 2 的 4 格））：复用来源运行的组级预测，只换信号模式、开平仓门槛、因果预测平滑、
    路径与 Regime（口径 K27-3）。"""

    id: str
    prediction_run: str  # 预测来源运行名（训练场或融合运行；组级预测 ``predictions_g*.parquet`` 与配置 ``configs/indep_ai/<运行名>.yaml``）
    hold_hours: int  # 来源运行的标签跨度（登记用；规则取自来源运行的配置）
    signal_mode: str = bt.CS_DEMEAN  # cs_demean（门槛是收益单位）| cs_zscore（门槛是 σ 单位）
    entry_thresh: float = 0.0020
    exit_thresh: float = 0.0004
    pred_ema_halflife_days: float | None = None  # 因果预测平滑的半衰期（天）；None = 关
    path: str = "D"  # A | D
    resize_fraction: float | None = None  # D 路径的同向调仓比例；None = A 路径
    mode: str = REGIME_OFF  # off | defensive
    defillama_lag: int = 1
    stride: int = 1  # 阶段二十七只登记每日决策的格（保留字段与阶段二十六的汇总口径对齐）

    def __post_init__(self) -> None:
        if (self.path == "D") != (self.resize_fraction is not None):
            raise ValueError(f"{self.id}：D 路径与 resize_fraction 必须同时给出")


_P27_LOCAL_PREFIX = f"{LOCAL_ROOT}/"  # 矩阵里 Track 1 的来源写成仓内相对路径（outputs/<运行名>），格定义里统一用运行名


def _p27_cell(item: Mapping[str, Any]) -> Cell27:
    source = str(item["source"])
    if source.startswith(_P27_LOCAL_PREFIX):  # Track 1 的登记写法；Track 2 的登记直接写运行名
        source = source[len(_P27_LOCAL_PREFIX):]
    return Cell27(
        id=str(item["id"]), prediction_run=source, hold_hours=int(item["hold_hours"]), signal_mode=str(item["signal_mode"]),
        entry_thresh=float(item["entry_thresh"]), exit_thresh=float(item["exit_thresh"]),
        pred_ema_halflife_days=None if item.get("pred_ema_halflife_days") is None else float(item["pred_ema_halflife_days"]),
        path="D" if item.get("resize_fraction") is not None else "A",
        resize_fraction=None if item.get("resize_fraction") is None else float(item["resize_fraction"]),
        mode=str(item.get("regime") or REGIME_OFF),
    )


def p27_load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P27_MATRIX_PATH).read_text(encoding="utf-8"))


def p27_track1_cells(matrix: Mapping[str, Any]) -> list[Cell27]:
    """Track 1 登记的 8 个零重训量纲修复格（矩阵 ``track1_dimensional_repair_cells.mandatory_cells``，登记顺序即落盘顺序）。"""
    return [_p27_cell(item) for item in matrix[P27_T1_SECTION]["mandatory_cells"]]


def p27_track2_cells(matrix: Mapping[str, Any]) -> list[Cell27]:
    """Track 2 登记的 4 个零重训格（矩阵 ``track2_scale_aligned_and_336h.mandatory_cells``）。"""
    return [_p27_cell(item) for item in matrix[P27_T2_SECTION]["mandatory_cells"]]


def p27_all_cells(matrix: Mapping[str, Any]) -> list[Cell27]:
    """矩阵登记的全部 12 个零重训格（Track 1 的 8 个在前、Track 2 的 4 个在后）。"""
    cells = [*p27_track1_cells(matrix), *p27_track2_cells(matrix)]
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("Phase 27 登记的格 ID 有重复")
    return cells


def p27_track_of(cell: Cell27, matrix: Mapping[str, Any]) -> str:
    return "t1" if cell.id in {item.id for item in p27_track1_cells(matrix)} else "t2"


def p27_find_cell(matrix: Mapping[str, Any], cell_id: str) -> Cell27:
    for cell in p27_all_cells(matrix):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 27 登记的格清单里")


def p27_params_config(cell: Cell27) -> str:
    return f"configs/indep_ai/{cell.prediction_run}.yaml"


def p27_params(root: Path, cell: Cell27) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数（来源运行的配置；只换运行名）。"""
    return ai.load_params(yaml.safe_load((root / p27_params_config(cell)).read_text(encoding="utf-8")), run_id=cell.id)


def p27_rules(root: Path, cell: Cell27) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：来源运行的规则（预算 / 决策时钟 / 资金费过滤都在它的配置里）+ 矩阵列出的覆写键
    （信号模式 / 门槛 / 预测平滑 / 路径 / Regime；口径 K27-3）。"""
    rules = p27_params(root, cell).rules
    if rules.phase_budget is not None:
        raise ValueError(f"{cell.id}：Phase 27 只登记 A / D 两条路径")
    rules = dataclasses.replace(
        rules, signal_mode=cell.signal_mode, entry_thresh=cell.entry_thresh, exit_thresh=cell.exit_thresh,
        pred_ema_halflife_days=cell.pred_ema_halflife_days, resize_fraction=cell.resize_fraction,
        regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag), execution_watch=True,
    )
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    if rules.decision_hours != 24:
        raise ValueError(f"{cell.id}：Phase 27 的格只配每日 UTC 00 决策的来源运行（decision_hours = 24）")
    return rules


class P27Worlds(P25Worlds):
    """阶段二十七全部格共用的缓存（各来源运行自己的样本世界按四段指纹各建一个、组级预测、Regime 序列）；冒烟模式同阶段二十五。"""


def p27_run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell27, worlds: P27Worlds, *, log: Callable[[str], None] = print,
    stage: str = P27_STAGE, track: str | None = None,  # 阶段二十八 Track 3 的格沿用同一重放（只换阶段标签与轨道号）；缺省与阶段二十七逐字节相同
    params: ai.AiParams | None = None, rules: bt.TradingRules | None = None,  # 阶段二十九 Track 4A：来源运行没有 configs/indep_ai/<名>.yaml 时由调用方显式给出（缺省 None = 阶段二十七的原样解析）
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 27 格（每格只跑一次）：全部 5 档 + 日频相位。返回 (入库汇总, 逐单明细)。"""
    started = time.perf_counter()
    if params is None:
        params = p27_params(root, cell)
    world = worlds.world(params)
    if rules is None:
        rules = p27_rules(root, cell)
    members, source = worlds.groups(cell, params, world)
    primary = P27_PRIMARY
    levels, phases = params.cost.levels, bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = worlds.regime(cell, world)
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": stage, "track": p27_track_of(cell, matrix) if track is None else track, "kind": "cell", "path": cell.path,
        "mode": cell.mode, "defillama_lag": int(cell.defillama_lag), "stride": int(cell.stride), "prediction_run": cell.prediction_run,
        "hold_hours": int(cell.hold_hours), "signal_mode": cell.signal_mode,
        "pred_ema_halflife_days": cell.pred_ema_halflife_days, "pred_ema_reset_gap_days": P27_EMA_RESET_GAP_DAYS, "pred_ema_rule": bt.PRED_EMA_RULE,
        "constrained": False, "identity": False, "capital": float(rules.initial_equity), "min_notional": rules.min_notional,
        "min_notional_strict": rules.min_notional_strict, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt,
        "predictions": source.relative_to(worlds.root).as_posix(), "reused_predictions_from": source.relative_to(worlds.root).as_posix(),
        "rules_source": p27_params_config(cell), "primary_tag": primary,
        "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"primary_tag": primary, "base_tag": primary, "fee_one_way": params.cost.levels[primary].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members.values())),
        "prediction_sha256": worlds.sha.get(source.as_posix(), {}),
        "rules": _rules_dict(rules), "groups": {}, "execution": {},
        "path_switch": {
            "phase_budget": None, "resize_fraction": rules.resize_fraction,
            "decision_stride_days": rules.decision_stride_days, "decision_day_phase": rules.decision_day_phase,
        },
    }
    details: dict[str, pl.DataFrame] = {}
    for group, member in members.items():
        replayed = bt.replay(
            world.dense, world.universe.pools, dg.predictions_of(world, member), rules, levels, base_tag=primary, start=world.oos_start,
            end=world.oos_end, btc_ret=world.btc_ret, phases=phases, shock_top_quantile=params.shock_top_quantile, aux=world.aux,
            folds=world.folds, regime_scale=regime_scale,
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径）
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        if "regime" in replayed:
            summary["regime"] = {
                "mode": cell.mode, "code": bt.REGIME_CODE[cell.mode], "defillama_lag": int(cell.defillama_lag), "rule": bt.REGIME_RULE, **replayed["regime"],
            }
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][primary]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:
            summary.setdefault("execution_watch", {})[group] = exposure_watch_stats(replayed.get("execution_watch"), replayed.get("execution_watch_coverage"))
        if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:
            details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][primary]['metrics']['sharpe']:.4f}（{primary} 档），成交 {replayed['fills'].height} 笔")
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def p27_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / str(summary["rules_source"])).read_text(encoding="utf-8"))
    cell = p27_find_cell(p27_load_matrix(root), str(summary["cell"]))
    resolved = yaml.safe_load(ai.snapshot(cfg, p27_params(root, cell)))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "kind", "path", "mode", "defillama_lag", "stride", "prediction_run", "hold_hours", "signal_mode", "pred_ema_halflife_days", "capital", "min_notional", "primary_tag")}
    head["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p27_cell_markdown(summary: Mapping[str, Any]) -> str:
    """格汇总的 Markdown（只描述）：主计分档各集成组的净夏普 / 年化收益 / 最大回撤 / 年化单边换手，另列 0.15% 压力档与相位下限。"""
    primary = str(summary["primary_tag"])
    what = "D 路径" if summary["path"] == "D" else "A 路径"
    ema = summary.get("pred_ema_halflife_days")
    gap = summary.get("pred_ema_reset_gap_days", P27_EMA_RESET_GAP_DAYS)
    smoothing = "关闭" if ema is None else f"半衰期 {ema:g} 天（缺席超过 {gap:g} 天重置）"
    lines = [
        f"# {summary['cell']} — 阶段二十七 Track {1 if summary['track'] == 't1' else 2} 零重训量纲修复格（{summary['signal_mode']} {summary['tier']['entry']:g} / {summary['tier']['exit']:g} / {what}"
        + ("" if summary.get("mode") in (None, "off") else f" / Regime {summary['mode']}") + ("" if ema is None else f" / 预测平滑 {ema:g} 天") + "）", "",
        f"- 来源运行的组级预测：`{summary['prediction_run']}`（{summary['hold_hours']}H 标签）；规则来源：`{summary['rules_source']}`",
        f"- 窗口：{summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；主计分档 {primary}",
        f"- 执行档：开仓 {summary['tier']['entry']:.4f} / 平仓 {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:.2f}；D 路径 resize_fraction = {summary['path_switch']['resize_fraction']}；"
        f"调仓日历 decision_stride_days = {summary['path_switch']['decision_stride_days']}（相位 {summary['path_switch']['decision_day_phase']} 时）",
        f"- 因果预测平滑：{smoothing}；平滑发生在截面去均值 / 标准化之前，只用已过去的决策点",
        "",
        f"| 集成组 | 净夏普（{primary}） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["groups"].items():
        level, stress = block["levels"][primary], block["levels"].get("0.1500%")
        phase_low = min((float(item["metrics"]["sharpe"]) for item in block["phases"].values()), default=None)
        lines.append(
            f"| {group} | {level['metrics']['sharpe']:.4f} | {level['metrics']['ann_return']:.2%} | {level['metrics']['max_drawdown']:.2%} | "
            f"{level.get('turnover_annual', float('nan')):.1f}× | {'—' if stress is None else format(stress['metrics']['sharpe'], '.4f')} | "
            f"{'—' if phase_low is None else format(phase_low, '.4f')} |"
        )
    if summary.get("execution_watch"):
        lines += ["", "- 成交之后的全账户事后敞口观测（`execution_watch`）只观测、不补成交；逐组统计见 `summary.json`。"]
    lines += ["", "- 每格只跑一次、零调参；本文件只描述，判定见本轨的 `trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def p27_write_cell(
    root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str, *,
    runs_dir: str = P27_RUNS_DIR, detail_dir: str = P27_DETAIL_DIR, markdown: Callable[[Mapping[str, Any]], str] = p27_cell_markdown,
) -> Path:
    """Phase 27 格落盘（与阶段二十二 ~ 二十六同一状态机）：``summary.json`` → ``_source.json`` → 报告与快照 → ``_complete.json``；已落盘的格拒绝覆写。

    阶段二十八 Track 3 的格经同一状态机落盘，只换目录与 Markdown（缺省与阶段二十七逐字节相同）。"""
    runs = root / runs_dir / str(summary["cell"])
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")
    detail = root / detail_dir / str(summary["cell"])
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    _write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps({"cell": str(summary["cell"]), "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=1) + "\n",
    )
    (runs / "summary.md").write_text(markdown(summary), encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def p27_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell27, worlds: P27Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 27 格并落盘（已落盘的格拒绝覆盖）。"""
    what = "D 路径" if cell.path == "D" else "A 路径"
    log(
        f"[{cell.id}] {cell.signal_mode} {cell.entry_thresh:g} / {cell.exit_thresh:g} {what} 预测集 {cell.prediction_run}"
        + ("" if cell.pred_ema_halflife_days is None else f" 预测平滑 {cell.pred_ema_halflife_days:g} 天")
        + ("" if cell.mode == b2f.REGIME_OFF else f" + Regime {cell.mode}")
    )
    summary, details = p27_run_cell(root, matrix, cell, worlds, log=log)
    return p27_write_cell(worlds.out_root, summary, details, p27_cell_snapshot(root, summary))


def p27_summary_path(root: Path, cell: Cell27) -> Path:
    return root / P27_RUNS_DIR / cell.id / "summary.json"


def p27_load_summary(root: Path, cell: Cell27) -> dict[str, Any]:
    path = p27_summary_path(root, cell)
    if not path.exists():
        raise FileNotFoundError(f"{cell.id} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p27_candidate_order(matrix: Mapping[str, Any]) -> list[tuple[str, str]]:
    """K_SLOW27 的 18 个候选（登记顺序）：Track 2 训练场 / 融合运行 6 个 + 零重训格 12 个（Track 1 的 8 个在前），附类别（run / blend / cell）。"""
    order = [(str(item["id"]), "blend" if str(item.get("type")) == "zero_retrain_blend" else "run") for item in matrix[P27_T2_SECTION]["mandatory_runs"]]
    return order + [(cell.id, "cell") for cell in p27_all_cells(matrix)]


def p27_load_candidate(root: Path, matrix: Mapping[str, Any], name: str, kind: str) -> dict[str, Any]:
    if kind == "cell":
        return p27_load_summary(root, p27_find_cell(matrix, name))
    path = root / "reports/indep_ai" / name / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{name} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p27_slow_trigger(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """K_SLOW27：6 场 Track 2 运行 + 12 个格全部落盘之后的触发判定（只读；阈值逐项取自矩阵的 ``pass_gate_k_slow27``；口径 K27-4）。"""
    gate = matrix[P27_GATE]
    candidates: dict[str, dict[str, Any]] = {}
    for name, kind in p27_candidate_order(matrix):
        summary = p27_load_candidate(root, matrix, name, kind)
        values = {
            "median_sharpe_008": p25_median_sharpe(summary, P27_PRIMARY),
            "median_sharpe_015": p25_median_sharpe(summary, "0.1500%"),
            "recent10_sharpe_008": p25_recent_sharpe(summary, P27_PRIMARY, start=P27_RECENT_START),
            "ann_turnover": p25_turnover(summary, P27_PRIMARY),
            "abs_corr_vs_regime_d": p25_abs_corr_vs_regime_d(root, summary, P27_PRIMARY),
        }
        checks = {
            "median_sharpe_008": values["median_sharpe_008"] >= float(gate["min_sharpe_008"]),
            "median_sharpe_015": values["median_sharpe_015"] >= float(gate["min_sharpe_015"]),
            "recent10_sharpe_008": values["recent10_sharpe_008"] >= float(gate["min_recent10_sharpe_008"]),
            "ann_turnover": values["ann_turnover"] <= float(gate["max_ann_turnover"]),
            "abs_corr_vs_regime_d": values["abs_corr_vs_regime_d"] is not None and values["abs_corr_vs_regime_d"] <= float(gate["max_abs_corr_vs_regime_d"]),
        }
        seed_range = p25_seed_range(summary, P27_PRIMARY)
        rules = summary.get("rules") or {}
        candidates[name] = {
            "kind": kind, "source": str(summary.get("prediction_run") or summary.get("reused_predictions_from") or name),
            "path": str(summary.get("path") or "A"), "mode": str(summary.get("mode") or "off"), "stride": int(summary.get("stride") or 1),
            "signal_mode": str(summary.get("signal_mode") or (summary.get("switches") or {}).get("signal_mode") or rules.get("signal_mode") or "cs_demean"),
            "pred_ema_halflife_days": summary.get("pred_ema_halflife_days"),
            "tier": summary.get("tier") or {"entry": rules.get("entry_thresh"), "exit": rules.get("exit_thresh"), "deadband": rules.get("rebalance_deadband")},
            **values, "seed_range_008": seed_range, "checks": checks, "passed": all(checks.values()),
            "q3_eligible": all(checks.values()) and seed_range <= float(gate[P27_MAX_SEED_RANGE]),
        }
    eligible = [name for name, item in candidates.items() if item["q3_eligible"]]
    best = max(eligible, key=lambda name: (candidates[name]["median_sharpe_008"], -list(candidates).index(name))) if eligible else None  # 同分取登记顺序靠前的
    return {
        "stage": P27_STAGE, "track": "slow27", "gate": "K_SLOW27", "primary_tag": P27_PRIMARY, "thresholds": gate,
        "candidates": candidates,
        "passed": best is not None,
        "best": None if best is None else {"label": "Slow_best", "candidate": best, **{key: candidates[best][key] for key in ("kind", "source", "path", "mode", "stride", "signal_mode", "pred_ema_halflife_days", "tier", "median_sharpe_008", "seed_range_008")}},
        "n_passed": sum(item["passed"] for item in candidates.values()), "trigger_run": P27_TRIGGER_RUN,
        "rule": "五条同时满足才过线；Slow_best = 过线者里种子组极差 <= max_seed_range_for_q3 的候选中 0.08% 档跨组中位净夏普最高的一个；都不满足则 K_SLOW27 不过线，条件联合运行严禁补跑",
        "conventions": {"recent_start": P27_RECENT_START, "corr_tag": "两侧同取 0.08% 基准档", "seed_range": "三个集成组 0.08% 档净夏普 max − min"},
    }


def p27_write_trigger(root: Path, trigger: Mapping[str, Any]) -> Path:
    """触发判定落盘（只写一次；已存在即拒绝覆写）。"""
    path = root / P27_OUT_DIR / P27_TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} 已经存在：触发判定只写一次")
    _write_atomic(path, json.dumps(trigger, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    return path


# ======================================================================================
# 阶段二十八 Track 1：零重训信号层大小周期结合的格（docs/PHASE28_REGISTER.md 第 3.2 节与口径 K28-2 ~ K28-4；
# 全部只用 21 折开发窗的开发面板，零重训、零调参；每格只跑一次）
# ======================================================================================
P28_MH_MATRIX_PATH = "docs/phase28_matrix.yaml"
P28_MH_STAGE = ai.STAGE_P28
P28_MH_SECTION = "track1_multi_horizon_zero_retrain"
P28_MH_OUT_DIR = "reports/indep_ai/phase28_mh"
P28_MH_RUNS_DIR = f"{P28_MH_OUT_DIR}/runs"
P28_MH_DETAIL_DIR = f"{LOCAL_ROOT}/p28_mh_cells"
P28_MH_PRIMARY = "0.0800%"
P28_MH_RULES_CONFIG = "configs/indep_ai/p23_blend_base_v2_r1.yaml"  # 24H 主预测源的配置：格的交易规则来源（db03 + P0 执行基线）
P28_MH_MAIN = "h24"  # 量纲来源与 macro_gate 的主预测
P28_MH_RESIZE_FRACTION = 0.5  # 路径 D（矩阵 base_rules）
P28_MH_REGIME = REGIME_DEFENSIVE  # R0_DEF（矩阵 base_rules）
P28_MH_DEFILLAMA_LAG = 1
P28_MH_MANIFEST = "blend_manifest.json"  # weighted 格落盘预测目录里的来源 / 权重 / SHA-256 登记
P28_MH_REGISTRY_KIND = "multi_horizon_weighted_registry"


@dataclass(frozen=True)
class Cell28:
    """阶段二十八 Track 1 的一个零重训多周期结合格（矩阵 ``track1_multi_horizon_zero_retrain.mandatory_cells``）：``weighted`` 把登记的几个
    周期源在同一决策时点的截面上加权合成（乘回 24H 源的截面标准差）并落盘组级预测；``macro_gate`` 预测原值不动、只把慢源的截面 Z-score
    交给回测器的 ``entry_gate``。全部套 D 路径（``resize_fraction = 0.5``）与 ``R0_DEF``（口径 K28-2 ~ K28-4）。"""

    id: str
    mode: str  # weighted | macro_gate
    weights: tuple[tuple[str, float], ...]  # weighted：[(源代号, 权重)]（矩阵顺序）；macro_gate：[(主源代号, 1.0)]
    gate_source: str | None  # macro_gate：门控源代号；weighted：None
    gate_min_z: float | None  # macro_gate：trading.macro_gate_min_z；weighted：None
    signal_mode: str = bt.CS_DEMEAN
    entry_thresh: float = 0.0020
    exit_thresh: float = 0.0004
    save_group_preds: bool = False

    @property
    def sources(self) -> tuple[str, ...]:
        """这一格读到的预测源代号（weighted：全部权重源；macro_gate：主源 + 门控源），矩阵顺序。"""
        extra = (self.gate_source,) if self.gate_source else ()
        return tuple(name for name, _ in self.weights) + tuple(name for name in extra if name not in dict(self.weights))

    def __post_init__(self) -> None:
        if self.mode not in mh.MH_MODES:
            raise ValueError(f"{self.id}：mode 只能是 {mh.MH_MODES}，得到 {self.mode!r}")
        if self.mode == mh.WEIGHTED:
            if self.gate_source is not None or self.gate_min_z is not None or not self.weights:
                raise ValueError(f"{self.id}：weighted 格只给权重，不给门控源 / 门控下限")
            if any(not weight > 0.0 for _, weight in self.weights) or not math.isclose(math.fsum(w for _, w in self.weights), 1.0, abs_tol=1e-12):
                raise ValueError(f"{self.id}：weighted 格的权重必须是正数且和为 1，得到 {self.weights}")
        elif self.weights != ((P28_MH_MAIN, 1.0),) or self.gate_source is None or self.gate_min_z is None or self.gate_min_z >= 0.0:
            raise ValueError(f"{self.id}：macro_gate 格 = 主源 {P28_MH_MAIN} + 门控源 + 负的 gate_min_z，得到 {self}")
        if self.signal_mode not in (bt.CS_DEMEAN, bt.CS_ZSCORE):
            raise ValueError(f"{self.id}：signal_mode 只能是 cs_demean / cs_zscore，得到 {self.signal_mode!r}")


def _p28_mh_cell(item: Mapping[str, Any]) -> Cell28:
    mode = str(item["mode"])
    weights = item.get("weights") or {P28_MH_MAIN: 1.0}
    return Cell28(
        id=str(item["id"]), mode=mode, weights=tuple((str(name), float(weight)) for name, weight in weights.items()),
        gate_source=None if item.get("gate_source") is None else str(item["gate_source"]),
        gate_min_z=None if item.get("gate_min_z") is None else float(item["gate_min_z"]),
        signal_mode=str(item.get("signal_mode") or bt.CS_DEMEAN), entry_thresh=float(item["entry_thresh"]), exit_thresh=float(item["exit_thresh"]),
        save_group_preds=bool(item.get("save_group_preds", False)),
    )


def p28_mh_load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P28_MH_MATRIX_PATH).read_text(encoding="utf-8"))


def p28_mh_cells(matrix: Mapping[str, Any]) -> list[Cell28]:
    """Track 1 登记的 6 个零重训多周期结合格（矩阵 ``track1_multi_horizon_zero_retrain.mandatory_cells``，登记顺序即落盘顺序）。"""
    cells = [_p28_mh_cell(item) for item in matrix[P28_MH_SECTION]["mandatory_cells"]]
    registered = matrix[P28_MH_SECTION].get("sources") or {}
    for cell in cells:
        for name in cell.sources:
            if name not in registered:
                raise ValueError(f"{cell.id}：矩阵没有登记预测源 {name!r}")
    gate = float(matrix[P28_MH_SECTION].get("macro_gate_threshold", -0.25))
    for cell in cells:
        if cell.mode == mh.MACRO_GATE and cell.gate_min_z != gate:
            raise ValueError(f"{cell.id}：gate_min_z {cell.gate_min_z} 与矩阵 macro_gate_threshold {gate} 不一致")
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("Phase 28 Track 1 登记的格 ID 有重复")
    return cells


def p28_mh_find_cell(matrix: Mapping[str, Any], cell_id: str) -> Cell28:
    for cell in p28_mh_cells(matrix):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 28 Track 1 登记的格清单里")


def p28_mh_source_dir(root: Path, matrix: Mapping[str, Any], name: str) -> Path:
    """预测源的本地目录（矩阵 ``sources`` 写成仓内相对路径）。"""
    return root / str(matrix[P28_MH_SECTION]["sources"][name])


def p28_mh_params(root: Path, cell: Cell28) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数（24H 主预测源的配置；只换运行名）。"""
    cfg = yaml.safe_load((root / P28_MH_RULES_CONFIG).read_text(encoding="utf-8"))
    return ai.load_params({**cfg, "run": {**cfg["run"], "name": cell.id}}, run_id=cell.id)


def p28_mh_rules(root: Path, cell: Cell28) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：24H 源的规则 + 矩阵的 base_rules（D 路径 0.5×、R0_DEF）+ 格的信号 / 门槛 / 门控键（口径 K28-4）。"""
    rules = p28_mh_params(root, cell).rules
    if rules.phase_budget is not None or rules.decision_hours != 24:
        raise ValueError(f"{cell.id}：Phase 28 Track 1 只登记每日 UTC 00 决策的 A / D 两条路径")
    rules = dataclasses.replace(
        rules, signal_mode=cell.signal_mode, entry_thresh=cell.entry_thresh, exit_thresh=cell.exit_thresh,
        resize_fraction=P28_MH_RESIZE_FRACTION, regime_scale_mode=P28_MH_REGIME, regime_defillama_lag=P28_MH_DEFILLAMA_LAG,
        macro_gate_min_z=cell.gate_min_z, execution_watch=True,
    )
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    return rules


class P28Worlds(P25Worlds):
    """阶段二十八 Track 1 全部格共用的缓存（24H 源的样本世界一个、各源的组级预测与 SHA-256、Regime 序列）。"""

    def __init__(self, root: Path, *, smoke: bool = False, out_root: Path | None = None) -> None:
        super().__init__(root, smoke=smoke, out_root=out_root)
        self.mh_members: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}  # (源代号, 组代号) → 对齐到 24H 源行的成员

    def regime_for(self, world: ai.World, mode: str, lag: int) -> Any:
        """与阶段二十五 ``regime`` 同一缓存与同一算式（只是不再经格对象取模式 / 滞后）。"""
        if mode == b2f.REGIME_OFF:
            return None
        key = (mode, int(lag), world.dense.start.isoformat(), int(world.dense.n_hours))
        if key not in self.regimes:
            market = b2f.synthetic_batch2(world.dense)[1] if self.smoke else b2f.load_market(b2f.default_panel_dir())
            self.regimes[key] = b2f.regime_scale(market, mode, start=world.dense.start, n_hours=world.dense.n_hours, defillama_lag=key[1])
        return self.regimes[key]


def _p28_mh_keys(world: ai.World, member: Mapping[str, Any]) -> pl.DataFrame:
    """一份成员的 ``(timestamp, symbol, fold)`` 主键与行序号（样本表行序）。"""
    table, rows = world.table, np.asarray(member["rows"])
    return pl.DataFrame({
        "timestamp": pl.Series([table.start + ai.HOUR * int(hour) for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
        "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": np.asarray(member["fold_ids"], dtype=np.int32),
        "_order": np.arange(rows.size, dtype=np.int64),
    })


def _p28_mh_aligned(world: ai.World, main: Mapping[str, Any], frame: pl.DataFrame, label: str) -> dict[str, Any]:
    """把另一个源的组级预测文件按主键对齐到 24H 源这一组的行（严格：行数相同、无缺失无重复、``sigma_day`` 逐位相同；``y_true`` 是各源自己跨度的标签，不比较）。"""
    keys = _p28_mh_keys(world, main)
    columns = list(ai.PREDICTION_COLUMNS)
    if frame.height != keys.height or frame.select("timestamp", "symbol", "fold").unique().height != frame.height:
        raise ValueError(f"{label}：预测主键的行数 / 唯一性与 24H 源不一致（{frame.height:,} 对 {keys.height:,}）")
    aligned = keys.join(frame.select(columns), on=["timestamp", "symbol", "fold"], how="left").sort("_order")
    if aligned.height != keys.height or aligned["y_hat"].null_count() or aligned["sigma_day"].null_count():
        raise ValueError(f"{label}：预测主键 (timestamp, symbol, fold) 与 24H 源不逐行全等（有缺失或重复）")
    if not np.array_equal(aligned["sigma_day"].to_numpy(), world.table.sigma_day[np.asarray(main["rows"])]):
        raise ValueError(f"{label}：sigma_day 与 24H 源不逐位相同")
    # 各源的真实标签是各自跨度的前向收益（24H / 168H / 336H），不比较；合成预测的 y_true 取 24H 源的（样本表的 24H 标签）
    pred = aligned["y_hat"].to_numpy().astype(np.float64)
    if not np.isfinite(pred).all():
        raise ValueError(f"{label}：y_hat 有非有限值")
    return {**main, "pred": pred, "source": label}


def p28_mh_members(
    root: Path, matrix: Mapping[str, Any], worlds: P28Worlds, cell: Cell28, params: ai.AiParams, world: ai.World,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    """这一格读到的全部源 × 组级预测（``{组代号: {源代号: 成员}}``，非主源的预测已按主键严格对齐到主源的行）与来源登记
    （``{源代号: {run_id, dir, sha256: {组: SHA-256}, member_keys: {组: [成员名]}}}``）。只读，绝不回写源预测文件。"""
    main_dir = p28_mh_source_dir(root, matrix, P28_MH_MAIN)
    main_label = main_dir.as_posix()
    if main_label not in worlds.members:
        worlds.members[main_label] = dg.load_groups(world, params, main_dir)  # 24H 源：既有的组级复用闸（六段配置 + 完整性）
        worlds.sha[main_label] = {group: ai.sha256_file(main_dir / f"predictions_{group}.parquet") for group in worlds.members[main_label]}
    registry: dict[str, Any] = {}
    out: dict[str, dict[str, dict[str, Any]]] = {group: {} for group in params.repetitions}
    for name in cell.sources:
        source = p28_mh_source_dir(root, matrix, name)
        label = source.as_posix()
        if label not in registry:
            summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
            registry[name] = {
                "run_id": str(summary.get("run_id") or source.name), "dir": source.relative_to(root).as_posix(),
                "sha256": {group: ai.sha256_file(source / f"predictions_{group}.parquet") for group in params.repetitions},
                "member_keys": {group: sorted(((summary.get("runs") or {}).get(group) or {}).get("training", {}).get("members") or {}) for group in params.repetitions},
            }
        if name == P28_MH_MAIN:
            for group, member in worlds.members[main_label].items():
                out[group][name] = dict(member)
            continue
        for group in params.repetitions:
            key = (name, group)
            if key not in worlds.mh_members:
                frame = pl.read_parquet(source / f"predictions_{group}.parquet", columns=list(ai.PREDICTION_COLUMNS))
                member = _p28_mh_aligned(world, worlds.members[main_label][group], frame, f"{name}/{group}")
                folds = ((json.loads((source / "summary.json").read_text(encoding="utf-8")).get("runs") or {}).get(group) or {}).get("training", {})
                member["member_folds"] = dict(folds.get("members") or {})
                worlds.mh_members[key] = member
            out[group][name] = worlds.mh_members[key]
    return out, registry


def p28_mh_write_group_preds(
    root: Path, cell: Cell28, worlds: P28Worlds, world: ai.World, members: dict[str, dict[str, Any]], registry: Mapping[str, Any], blend: Mapping[str, Any],
) -> tuple[Path, dict[str, str]]:
    """``weighted`` 格的合成组级预测落盘 ``outputs/<格 ID>/``（口径 K28-2）：``predictions_g*.parquet``（按 (折号, 时点, 合约) 升序，与运行落盘同序）
    + ``config_snapshot.yaml``（24H 源的配置只换运行名——联合层 ``group_preds_mode`` 的六段核对据此通过）+ ``summary.json``（来源登记，
    :func:`src.indep_ai.pipeline.load_reused_groups` 的 multi_horizon 分支读它核对集成员诊断）+ ``blend_manifest.json``（完整 SHA-256）。
    已落盘且逐字节相同即复用；不同即报错（每格只跑一次，不覆盖）。返回 ``(目录, {组: predictions_<组>.parquet 的 SHA-256})``。"""
    folder = worlds.out_root / LOCAL_ROOT / cell.id
    cfg = yaml.safe_load((root / P28_MH_RULES_CONFIG).read_text(encoding="utf-8"))
    params = ai.load_params({**cfg, "run": {**cfg["run"], "name": cell.id}}, run_id=cell.id)
    frames: dict[str, pl.DataFrame] = {}
    digests: dict[str, str] = {}
    table = world.table
    for group, member in members.items():
        rows = np.asarray(member["rows"])
        frame = pl.DataFrame({
            "timestamp": pl.Series([table.start + ai.HOUR * int(hour) for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
            "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": np.asarray(member["fold_ids"], dtype=np.int32),
            "y_true": table.y[rows], "y_hat": np.asarray(member["pred"], dtype=np.float64), "sigma_day": table.sigma_day[rows],
        }).sort(["fold", "timestamp", "symbol"])
        frames[group] = frame
    groups = [{"id": group, "seeds": [int(seed) for seed in params.ensemble_groups[params.repetitions.index(group)]],
               "members": [{"seed": int(seed), "source": registry[name]["run_id"]} for name in cell.sources for seed in params.ensemble_groups[params.repetitions.index(group)]]}
              for group in params.repetitions]
    summary = {
        "kind": P28_MH_REGISTRY_KIND, "run_id": cell.id, "smoke": False, "stage": P28_MH_STAGE, "multi_horizon": {
            "mode": mh.WEIGHTED, "weights": {name: weight for name, weight in cell.weights}, "main": P28_MH_MAIN,
            "sources": [{"code": name, **registry[name]} for name in cell.sources],
        },
        "ensemble": {"groups": groups},
        "runs": {group: {"training": {"folds": [], "members": dict(members[group].get("member_folds") or {})}} for group in params.repetitions},
    }
    if any(not registry[name]["member_keys"][group] for name in cell.sources for group in params.repetitions):
        raise ValueError(f"{cell.id}：某个源的汇总里没有该组的集成员逐折登记（{ {name: registry[name]['member_keys'] for name in cell.sources} }）")
    manifest = {
        "kind": P28_MH_REGISTRY_KIND, "cell": cell.id, "mode": mh.WEIGHTED, "weights": {name: weight for name, weight in cell.weights}, "main": P28_MH_MAIN,
        "sources": {name: {key: value for key, value in registry[name].items()} for name in cell.sources},
        "blend": blend, "n_rows": {group: frame.height for group, frame in frames.items()},
    }
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = ai.snapshot({**cfg, "run": {**cfg["run"], "name": cell.id}}, params)
    for group, frame in frames.items():
        path = folder / f"predictions_{group}.parquet"
        if path.exists():
            old = pl.read_parquet(path, columns=list(ai.PREDICTION_COLUMNS))
            if not old.equals(frame):
                raise FileExistsError(f"{path} 已存在且与本次合成的预测不同：每格只跑一次，不覆盖")
        else:
            frame.write_parquet(path)
        digests[group] = ai.sha256_file(path)
    manifest["written"] = {f"predictions_{group}.parquet": digests[group] for group in params.repetitions}
    for name, payload in (("config_snapshot.yaml", snapshot), ("summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")):
        path = folder / name
        if path.exists():
            if path.read_text(encoding="utf-8") != payload:
                raise FileExistsError(f"{path} 已存在且内容不同：每格只跑一次，不覆盖")
            continue
        path.write_text(payload, encoding="utf-8", newline="\n")
    # 回读核对：联合层 ``ai.group_preds_mode`` 走的是同一道组级复用闸（六段配置 + 主键逐条对齐 + y_true 相等 + 集成员诊断完整），
    # 回读的预测必须与进程内合成逐位相同（有决策时点被跳过时文件行数不足、闸必然拒绝，如实记「不可核对」而不伪造通过）
    skipped = sum(int(item.get("n_skipped_few_members", 0)) + int(item.get("n_skipped_flat", 0)) for item in blend.values())
    if skipped == 0:
        ai.check_reuse_config(params, folder)
        reloaded, _ = ai.load_reused_groups(world, params, folder, smoke=False)
        for group, member in members.items():
            if not (
                np.array_equal(np.asarray(reloaded[group]["rows"]), np.asarray(member["rows"]))
                and np.array_equal(np.asarray(reloaded[group]["pred"], dtype=np.float64), np.asarray(member["pred"], dtype=np.float64))
            ):
                raise ValueError(f"{cell.id}/{group}：落盘的合成组级预测回读后与进程内合成不逐位相同")
        manifest["reuse_gate"] = "passed（check_reuse_config + load_reused_groups，回读预测与进程内合成逐位相同）"
    else:
        manifest["reuse_gate"] = f"not_verifiable（{skipped} 个决策时点被跳过：文件行数不足，组级复用闸必然拒绝）"
    (folder / P28_MH_MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=_jsonable) + "\n", encoding="utf-8", newline="\n")
    return folder, digests
def p28_mh_run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell28, worlds: P28Worlds, *, log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 28 Track 1 格（每格只跑一次）：全部 5 档成本 + 日频 6 相位；``weighted`` 格另把合成预测落盘。返回 (入库汇总, 逐单明细)。"""
    started = time.perf_counter()
    params = p28_mh_params(root, cell)
    world = worlds.world(params)
    rules = p28_mh_rules(root, cell)
    by_group, registry = p28_mh_members(root, matrix, worlds, cell, params, world)
    regime_scale = worlds.regime_for(world, P28_MH_REGIME, P28_MH_DEFILLAMA_LAG)
    primary = P28_MH_PRIMARY
    levels, phases = params.cost.levels, bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    members: dict[str, dict[str, Any]] = {}
    gates: dict[str, dict[int, dict[int, float]]] = {}
    blend_stats: dict[str, Any] = {}
    gate_stats: dict[str, Any] = {}
    weights = dict(cell.weights)
    if cell.mode == mh.WEIGHTED:
        for group, sources in by_group.items():
            merged = mh.weighted_members(
                sources, world.table.hour_idx, weights=weights, main=P28_MH_MAIN, labels={name: registry[name]["run_id"] for name in sources},
            )
            members[group], blend_stats[group] = merged, merged["multi_horizon"]
        if cell.save_group_preds:
            folder, digests = p28_mh_write_group_preds(root, cell, worlds, world, members, registry, blend_stats)
            predictions, sha = (folder.relative_to(root) if folder.is_relative_to(root) else folder).as_posix(), digests
        else:
            predictions, sha = "（进程内合成，未落盘）", {}
        gate_stats = {}
    else:
        for group, sources in by_group.items():
            main, slow = sources[P28_MH_MAIN], sources[cell.gate_source]
            table = world.table
            gates[group], gate_stats[group] = mh.gate_scores(
                table.hour_idx[np.asarray(main["rows"])], table.symbol_idx[np.asarray(main["rows"])], np.asarray(slow["pred"], dtype=np.float64),
            )
            members[group] = {key: main[key] for key in ("rows", "pred", "fold_ids", "training", "member_folds", "source")}
        predictions, sha = registry[P28_MH_MAIN]["dir"], registry[P28_MH_MAIN]["sha256"]
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P28_MH_STAGE, "track": "t1_mh", "kind": "cell", "path": "D",
        "mode": P28_MH_REGIME, "defillama_lag": int(P28_MH_DEFILLAMA_LAG), "stride": 1,
        "prediction_run": cell.id if cell.mode == mh.WEIGHTED else registry[P28_MH_MAIN]["run_id"], "hold_hours": int(params.window.hold_hours),
        "signal_mode": cell.signal_mode, "constrained": False, "identity": False, "capital": float(rules.initial_equity), "min_notional": rules.min_notional,
        "min_notional_strict": rules.min_notional_strict, "qty_step": rules.qty_step, "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt,
        "predictions": predictions, "reused_predictions_from": predictions, "rules_source": P28_MH_RULES_CONFIG, "primary_tag": primary,
        "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"primary_tag": primary, "base_tag": primary, "fee_one_way": params.cost.levels[primary].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members.values())),
        "prediction_sha256": sha,
        "rules": _rules_dict(rules), "groups": {}, "execution": {},
        "path_switch": {"phase_budget": None, "resize_fraction": rules.resize_fraction, "decision_stride_days": rules.decision_stride_days, "decision_day_phase": rules.decision_day_phase},
        "multi_horizon": {
            "mode": cell.mode, "rule": mh.MH_RULES[cell.mode], "main": P28_MH_MAIN, "weights": weights, "gate_source": cell.gate_source, "gate_min_z": cell.gate_min_z,
            "sources": registry, "blend": blend_stats, "gate": gate_stats, "save_group_preds": bool(cell.save_group_preds),
        },
    }
    details: dict[str, pl.DataFrame] = {}
    for group, member in members.items():
        replayed = bt.replay(
            world.dense, world.universe.pools, dg.predictions_of(world, member), rules, levels, base_tag=primary, start=world.oos_start,
            end=world.oos_end, btc_ret=world.btc_ret, phases=phases, shock_top_quantile=params.shock_top_quantile, aux=world.aux,
            folds=world.folds, regime_scale=regime_scale, entry_gate=gates.get(group),
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径）
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        if "regime" in replayed:
            summary["regime"] = {"mode": P28_MH_REGIME, "code": bt.REGIME_CODE[P28_MH_REGIME], "defillama_lag": int(P28_MH_DEFILLAMA_LAG), "rule": bt.REGIME_RULE, **replayed["regime"]}
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "macro_gate_events" in replayed:
            details[f"macro_gate_events_{group}"] = replayed["macro_gate_events"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][primary]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:
            summary.setdefault("execution_watch", {})[group] = exposure_watch_stats(replayed.get("execution_watch"), replayed.get("execution_watch_coverage"))
        if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:
            details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][primary]['metrics']['sharpe']:.4f}（{primary} 档），成交 {replayed['fills'].height} 笔")
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def p28_mh_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / P28_MH_RULES_CONFIG).read_text(encoding="utf-8"))
    cell = p28_mh_find_cell(p28_mh_load_matrix(root), str(summary["cell"]))
    cfg = {**cfg, "run": {**cfg["run"], "name": cell.id}}
    params = ai.load_params(cfg, run_id=cell.id)
    resolved = yaml.safe_load(ai.snapshot(cfg, params))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "kind", "path", "mode", "defillama_lag", "stride", "prediction_run", "hold_hours", "signal_mode", "capital", "min_notional", "primary_tag")}
    head["path_switch"] = summary["path_switch"]
    head["multi_horizon"] = {key: summary["multi_horizon"][key] for key in ("mode", "rule", "main", "weights", "gate_source", "gate_min_z", "save_group_preds")}
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p28_mh_cell_markdown(summary: Mapping[str, Any]) -> str:
    """格汇总的 Markdown（只描述）：结合规则、来源与 SHA-256、主计分档各集成组的净夏普 / 年化收益 / 最大回撤 / 年化单边换手、0.15% 压力档与相位下限。"""
    primary = str(summary["primary_tag"])
    info = summary["multi_horizon"]
    how = (
        f"`weighted`：{' + '.join(f'{weight:.2f} × {name}' for name, weight in info['weights'].items())}（截面标准化后合成，乘回 24H 源截面标准差）"
        if info["mode"] == mh.WEIGHTED else
        f"`macro_gate`：主预测 `{info['main']}` 原值进出，门控源 `{info['gate_source']}`，`sign(s_24) × z_slow < {info['gate_min_z']:g}` 的新开 / 反手新腿被拦"
    )
    lines = [
        f"# {summary['cell']} — 阶段二十八 Track 1 零重训多周期结合格（{how}；{summary['signal_mode']} {summary['tier']['entry']:g} / {summary['tier']['exit']:g} / D 路径 / Regime {summary['mode']}）", "",
        f"- 规则：{info['rule']}",
        "- 预测来源：" + "、".join(f"`{name}` = `{item['dir']}`" for name, item in info["sources"].items()) + "（`(timestamp, symbol, fold)` 主键逐行全等；绝不回写源文件）",
        "- 组级预测 SHA-256：" + "；".join(f"{group} `{digest[:16]}…`" for group, digest in summary["prediction_sha256"].items()) if summary["prediction_sha256"] else "- 组级预测：进程内合成（未落盘）",
        f"- 窗口：{summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；主计分档 {primary}",
        f"- 执行档：开仓 {summary['tier']['entry']:.4f} / 平仓 {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:.2f}；D 路径 resize_fraction = {summary['path_switch']['resize_fraction']}",
        "",
        "| 集成组 | 净夏普（主档） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 | 门控拦新开 / 拦反手 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["groups"].items():
        level, stress = block["levels"][primary], block["levels"].get("0.1500%")
        phase_low = min((float(item["metrics"]["sharpe"]) for item in block["phases"].values()), default=None)
        gate = level.get("macro_gate")
        gate_text = "—" if gate is None else f"{gate['n_macro_stay']} / {gate['n_macro_exit']}"
        lines.append(
            f"| {group} | {level['metrics']['sharpe']:.4f} | {level['metrics']['ann_return']:.2%} | {level['metrics']['max_drawdown']:.2%} | "
            f"{level.get('turnover_annual', float('nan')):.1f}× | {'—' if stress is None else format(stress['metrics']['sharpe'], '.4f')} | "
            f"{'—' if phase_low is None else format(phase_low, '.4f')} | {gate_text} |"
        )
    if info["mode"] == mh.WEIGHTED:
        blend = info["blend"]
        lines += ["", "- 合成统计（逐组）：" + "；".join(
            f"{group} 时点 {item['n_timestamps_kept']} / {item['n_timestamps']}（成员不足跳过 {item['n_skipped_few_members']}、截面退化跳过 {item['n_skipped_flat']}）"
            for group, item in blend.items()
        )]
    else:
        lines += ["", "- 门控统计（逐组）：" + "；".join(
            f"{group} 有门控的时点 {item['n_timestamps_gated']} / {item['n_timestamps']}（退化跳过 {item['n_skipped_sections']}）" for group, item in info["gate"].items()
        )]
    lines += ["", "- 每格只跑一次、零调参；本文件只描述，判定见 `reports/indep_ai/phase28_multiscale/trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def p28_mh_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 28 Track 1 格落盘（与阶段二十二 ~ 二十七同一状态机）：``summary.json`` → ``_source.json`` → 报告与快照 → ``_complete.json``；已落盘的格拒绝覆写。"""
    runs = root / P28_MH_RUNS_DIR / str(summary["cell"])
    state = cell_state(runs)
    if state["state"] in (STATE_COMPLETED, STATE_RECOVERABLE) or any((runs / name).exists() for name in ("summary.json", COMPLETE_MARK, SOURCE_MARK)):
        raise FileExistsError(f"{runs} 已经落盘（{state['state']}）：每格只跑一次")
    detail = root / P28_MH_DETAIL_DIR / str(summary["cell"])
    detail.mkdir(parents=True, exist_ok=True)
    for name, frame in details.items():
        frame.write_csv(detail / f"{name}.csv")
    runs.mkdir(parents=True, exist_ok=True)
    _write_atomic(runs / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(
        runs / SOURCE_MARK,
        json.dumps({"cell": str(summary["cell"]), "source": _digest(runs / "summary.json"), "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=1) + "\n",
    )
    (runs / "summary.md").write_text(p28_mh_cell_markdown(summary), encoding="utf-8", newline="\n")
    (runs / "config_snapshot.yaml").write_text(snapshot, encoding="utf-8", newline="\n")
    return _seal_cell(runs)


def p28_mh_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell28, worlds: P28Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 28 Track 1 格并落盘（已落盘的格拒绝覆盖）。"""
    log(f"[{cell.id}] {cell.mode} {' / '.join(f'{name} {weight:g}' for name, weight in cell.weights)}"
        + ("" if cell.gate_source is None else f" 门控源 {cell.gate_source}") + f"；{cell.signal_mode} {cell.entry_thresh:g} / {cell.exit_thresh:g}；D 路径 + {P28_MH_REGIME}")
    summary, details = p28_mh_run_cell(root, matrix, cell, worlds, log=log)
    return p28_mh_write_cell(worlds.out_root, summary, details, p28_mh_cell_snapshot(root, summary))


def p28_mh_summary_path(root: Path, cell: Cell28) -> Path:
    return root / P28_MH_RUNS_DIR / cell.id / "summary.json"


def p28_mh_load_summary(root: Path, cell: Cell28) -> dict[str, Any]:
    path = p28_mh_summary_path(root, cell)
    if not path.exists():
        raise FileNotFoundError(f"{cell.id} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


# ======================================================================================
# 阶段二十八 Track 3：三个零重训格与 K_AI28 / K_AI28_AUX 的触发判定（docs/PHASE28_REGISTER.md 第 3.4 / 3.5 节与口径 K28-11 / K28-13；
# 全部只用 21 折开发窗的开发面板，零重训、零调参；每格只跑一次、触发判定只写一次）
# ======================================================================================
P28_MS_SECTION = "track3_native_multiscale_mlp"
P28_T1_SECTION = P28_MH_SECTION
P28_T2_SECTION = "track2_multiscale_features_and_lgbm"
P28_MS_OUT_DIR = "reports/indep_ai/phase28_multiscale"
P28_MS_RUNS_DIR = f"{P28_MS_OUT_DIR}/runs"
P28_MS_DETAIL_DIR = f"{LOCAL_ROOT}/p28_ms_cells"
P28_MS_TRIGGER_FILE = "trigger.json"
P28_AI28_GATES = "pass_gates_ai28"
P28_AI28_GATE, P28_AI28_AUX_GATE = "primary_replace_k_ai28", "orthogonal_aux_k_ai28_aux"
P28_MS_TRACK = "t3"
P28_RECENT_START = P27_RECENT_START  # 近 10 折（2023-12 ~ 2026-05）
P28_T3_RULE_RUN = "p23_ref_t3_dev"  # ⑤ 的参照：纯开发窗的 T3_ASVOL（逐日序列由调用方经登记册核验后读入；本模块不读联合层）


def p28_ms_cells(root: Path, matrix: Mapping[str, Any]) -> list[Cell27]:
    """Track 3 登记的 3 个零重训格（矩阵 ``track3_native_multiscale_mlp.mandatory_cells``，登记顺序即落盘顺序）：沿用 ``Cell27`` 的覆写口径
    （口径 K28-11）——来源 = 融合运行的组级预测、规则 = 融合配置的规则（24H 执行档）+ D 路径 ``resize_fraction`` + ``R0_DEF``。"""
    out: list[Cell27] = []
    for item in matrix[P28_MS_SECTION]["mandatory_cells"]:
        source = str(item["source"])
        if source.startswith(_P27_LOCAL_PREFIX):  # 矩阵里写成仓内相对路径（outputs/<融合运行名>），格定义里统一用运行名
            source = source[len(_P27_LOCAL_PREFIX):]
        cell = Cell27(
            id=str(item["id"]), prediction_run=source, hold_hours=24, path="D" if item.get("resize_fraction") is not None else "A",
            resize_fraction=None if item.get("resize_fraction") is None else float(item["resize_fraction"]),
            mode=str(item.get("regime") or REGIME_OFF), defillama_lag=int(item.get("defillama_lag", 1)), entry_thresh=0.0, exit_thresh=0.0,
        )
        rules = p27_params(root, cell).rules  # 门槛取来源融合配置的规则（矩阵不另列）
        out.append(dataclasses.replace(cell, entry_thresh=rules.entry_thresh, exit_thresh=rules.exit_thresh))
    ids = [cell.id for cell in out]
    if len(set(ids)) != len(ids):
        raise ValueError("Phase 28 Track 3 登记的格 ID 有重复")
    return out


def p28_ms_find_cell(root: Path, matrix: Mapping[str, Any], cell_id: str) -> Cell27:
    for cell in p28_ms_cells(root, matrix):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 28 Track 3 登记的格清单里")


def p28_ms_run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell27, worlds: P25Worlds, *, log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 28 Track 3 格（每格只跑一次）：与阶段二十七的格同一重放（全部 5 档 + 日频相位），阶段标签换成阶段二十八。"""
    return p27_run_cell(root, matrix, cell, worlds, log=log, stage=P28_MH_STAGE, track=P28_MS_TRACK)


def p28_ms_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / str(summary["rules_source"])).read_text(encoding="utf-8"))
    cell = p28_ms_find_cell(root, p28_mh_load_matrix(root), str(summary["cell"]))
    resolved = yaml.safe_load(ai.snapshot(cfg, p27_params(root, cell)))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "kind", "path", "mode", "defillama_lag", "stride", "prediction_run", "hold_hours", "signal_mode", "pred_ema_halflife_days", "capital", "min_notional", "primary_tag")}
    head["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p28_ms_cell_markdown(summary: Mapping[str, Any]) -> str:
    """格汇总的 Markdown（只描述）：主计分档各集成组的净夏普 / 年化收益 / 最大回撤 / 年化单边换手，另列 0.15% 压力档与相位下限。"""
    primary = str(summary["primary_tag"])
    lines = [
        f"# {summary['cell']} — 阶段二十八 Track 3 零重训格（融合预测 `{summary['prediction_run']}` + D 路径 resize_fraction {summary['path_switch']['resize_fraction']:g}"
        + ("" if summary.get("mode") in (None, "off") else f" + Regime {summary['mode']}") + "）", "",
        f"- 来源融合运行的组级预测：`{summary['prediction_run']}`（{summary['hold_hours']}H 标签）；规则来源：`{summary['rules_source']}`",
        f"- 窗口：{summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；主计分档 {primary}",
        f"- 执行档：开仓 {summary['tier']['entry']:.4f} / 平仓 {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:.2f}；DefiLlama 滞后 {summary['defillama_lag']} 天；"
        f"调仓日历 decision_stride_days = {summary['path_switch']['decision_stride_days']}（相位 {summary['path_switch']['decision_day_phase']} 时）",
        "",
        f"| 集成组 | 净夏普（{primary}） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["groups"].items():
        level, stress = block["levels"][primary], block["levels"].get("0.1500%")
        phase_low = min((float(item["metrics"]["sharpe"]) for item in block["phases"].values()), default=None)
        lines.append(
            f"| {group} | {level['metrics']['sharpe']:.4f} | {level['metrics']['ann_return']:.2%} | {level['metrics']['max_drawdown']:.2%} | "
            f"{level.get('turnover_annual', float('nan')):.1f}× | {'—' if stress is None else format(stress['metrics']['sharpe'], '.4f')} | "
            f"{'—' if phase_low is None else format(phase_low, '.4f')} |"
        )
    if summary.get("execution_watch"):
        lines += ["", "- 成交之后的全账户事后敞口观测（`execution_watch`）只观测、不补成交；逐组统计见 `summary.json`。"]
    lines += ["", "- 每格只跑一次、零调参；本文件只描述，判定见 `reports/indep_ai/phase28_multiscale/trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def p28_ms_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 28 Track 3 格落盘（与阶段二十二 ~ 二十七同一状态机）；已落盘的格拒绝覆写。"""
    return p27_write_cell(root, summary, details, snapshot, runs_dir=P28_MS_RUNS_DIR, detail_dir=P28_MS_DETAIL_DIR, markdown=p28_ms_cell_markdown)


def p28_ms_land_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell27, worlds: P25Worlds, *, log: Callable[[str], None] = print,
) -> Path:
    """跑一个 Phase 28 Track 3 格并落盘（已落盘的格拒绝覆盖）。"""
    log(
        f"[{cell.id}] 融合预测 {cell.prediction_run}；{cell.signal_mode} {cell.entry_thresh:g} / {cell.exit_thresh:g}；"
        f"D 路径 resize_fraction {cell.resize_fraction:g} + Regime {cell.mode}"
    )
    summary, details = p28_ms_run_cell(root, matrix, cell, worlds, log=log)
    return p28_ms_write_cell(worlds.out_root, summary, details, p28_ms_cell_snapshot(root, summary))


def p28_ms_summary_path(root: Path, cell: Cell27) -> Path:
    return root / P28_MS_RUNS_DIR / cell.id / "summary.json"


def p28_ms_load_summary(root: Path, cell: Cell27) -> dict[str, Any]:
    path = p28_ms_summary_path(root, cell)
    if not path.exists():
        raise FileNotFoundError(f"{cell.id} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p28_candidate_order(matrix: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """K_AI28 的 19 个候选（登记顺序）：Track 1 的 6 格、Track 2 的 4 场、Track 3 的 3 场 MLP + 3 场融合 + 3 格；每项 ``(名称, 类别, 汇总所在目录)``。"""
    track3 = matrix[P28_MS_SECTION]
    return (
        [(str(item["id"]), "cell", P28_MH_RUNS_DIR) for item in matrix[P28_T1_SECTION]["mandatory_cells"]]
        + [(str(item["id"]), "run", "reports/indep_ai") for item in matrix[P28_T2_SECTION]["mandatory_runs"]]
        + [(str(item["id"]), "run", "reports/indep_ai") for item in track3["mandatory_gpu_runs"]]
        + [(str(item["id"]), "blend", "reports/indep_ai") for item in track3["mandatory_blends"]]
        + [(str(item["id"]), "cell", P28_MS_RUNS_DIR) for item in track3["mandatory_cells"]]
    )


def p28_load_candidate(root: Path, name: str, kind: str, folder: str) -> dict[str, Any]:
    path = root / folder / name / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{name} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p25_median_mdd(summary: Mapping[str, Any], tag: str) -> float:
    """某成本档跨集成组的中位日线最大回撤（负数）。"""
    return float(np.median([float(block["levels"][tag]["metrics"]["max_drawdown"]) for block in _p25_units(summary).values()]))


def p28_abs_corr_vs_t3(
    summary: Mapping[str, Any], tag: str, t3_daily: tuple[list[str], list[float]] | None,
) -> tuple[float | None, dict[str, int]]:
    """与纯开发窗 ``T3_ASVOL`` 参照的日收益 Pearson 相关（口径 K28-13 ⑤，与阶段二十三第五项同一算式）：候选的每个集成组与参照在共同日期上
    逐日对齐后取相关系数的绝对值，三个配对取中位数；返回 ``(中位绝对值, {组: 共同天数})``。参照缺证（``None``）或任何一组不足 3 个共同日期 /
    某侧方差为 0 时 ``(None, ...)``——不可判定、不算通过。"""
    if t3_daily is None:
        return None, {}
    table = {day: value for day, value in zip(*t3_daily, strict=True)}
    values: list[float] = []
    overlap: dict[str, int] = {}
    for unit, (dates, returns) in p25_daily(summary, tag).items():
        pairs = [(table[day], float(value)) for day, value in zip(dates, returns, strict=True) if day in table]
        overlap[unit] = len(pairs)
        if len(pairs) < 3:
            return None, overlap
        left, right = (np.asarray([pair[k] for pair in pairs], dtype=np.float64) for k in (0, 1))
        if left.std() == 0.0 or right.std() == 0.0:
            return None, overlap
        values.append(abs(float(np.corrcoef(left, right)[0, 1])))
    return (float(np.median(values)) if values else None), overlap


def _p28_candidate_rules(root: Path, summary: Mapping[str, Any], name: str) -> dict[str, Any]:
    """候选的交易规则字典：零重训格的汇总自带 ``rules``；训练场 / 融合场的汇总不带门槛，从它们的配置解析（与运行时同一份文件）。"""
    rules = summary.get("rules")
    if rules:
        return dict(rules)
    path = root / "configs" / "indep_ai" / f"{name}.yaml"
    if not path.exists():
        return {}
    return _rules_dict(ai.load_params(yaml.safe_load(path.read_text(encoding="utf-8")), run_id=name).rules)


def p28_ai28_trigger(
    root: Path, matrix: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None, t3_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """K_AI28 / K_AI28_AUX：19 个候选全部落盘之后的机械判定（只读；阈值逐项取自矩阵的 ``pass_gates_ai28``；口径 K28-13）。

    ``t3_daily`` 是纯开发窗 ``p23_ref_t3_dev`` 的 ``(日期, 日收益)``（由调用方经登记册核验后读入；来源核验不通过时给 ``None`` 并把证据放进
    ``t3_evidence``——⑤ 不可判定、不算通过）。``MH_best`` = Track 1 过线者里 ``0.08%`` 中位最高者、``MS_best`` = Track 2 / 3 过线者里最高者
    （同分取登记顺序靠前）；``MS_aux`` = 未走主替换的 Track 2 / 3 候选里过 ``K_AI28_AUX`` 的最高者。"""
    gates = matrix[P28_AI28_GATES]
    main_gate, aux_gate = gates[P28_AI28_GATE], gates[P28_AI28_AUX_GATE]
    order = p28_candidate_order(matrix)
    candidates: dict[str, dict[str, Any]] = {}
    for index, (name, kind, folder) in enumerate(order):
        summary = p28_load_candidate(root, name, kind, folder)
        tag = P28_MH_PRIMARY
        corr_t3, overlap = p28_abs_corr_vs_t3(summary, tag, t3_daily)
        values = {
            "median_sharpe_008": p25_median_sharpe(summary, tag),
            "median_mdd_008": p25_median_mdd(summary, tag),
            "median_sharpe_015": p25_median_sharpe(summary, "0.1500%"),
            "recent10_sharpe_008": p25_recent_sharpe(summary, tag, start=P28_RECENT_START),
            "ann_turnover": p25_turnover(summary, tag),
            "abs_corr_vs_t3": corr_t3,
            "abs_corr_vs_regime_d": p25_abs_corr_vs_regime_d(root, summary, tag),
            "seed_range_008": p25_seed_range(summary, tag),
        }
        alt = main_gate["sharpe_008_or_low_mdd"]
        checks = {
            "sharpe_008_or_low_mdd": values["median_sharpe_008"] >= float(alt["min_sharpe_008"])
            or (values["median_sharpe_008"] >= float(alt["alt_sharpe_008"]) and values["median_mdd_008"] >= -abs(float(alt["alt_max_mdd"]))),
            "sharpe_015": values["median_sharpe_015"] >= float(main_gate["min_sharpe_015"]),
            "recent10_sharpe_008": values["recent10_sharpe_008"] >= float(main_gate["min_recent10_sharpe_008"]),
            "ann_turnover": values["ann_turnover"] <= float(main_gate["max_ann_turnover"]),
            "abs_corr_vs_t3": corr_t3 is not None and corr_t3 <= float(main_gate["max_abs_corr_vs_t3"]),
            "seed_range": values["seed_range_008"] <= float(main_gate["max_seed_range"]),
        }
        rules = _p28_candidate_rules(root, summary, name)
        track = "t1" if index < len(matrix[P28_T1_SECTION]["mandatory_cells"]) else ("t2" if index < len(matrix[P28_T1_SECTION]["mandatory_cells"]) + len(matrix[P28_T2_SECTION]["mandatory_runs"]) else "t3")
        candidates[name] = {
            "kind": kind, "track": track, "source": str(summary.get("prediction_run") or summary.get("reused_predictions_from") or name),
            "path": str(summary.get("path") or "A"), "mode": str(summary.get("mode") or "off"), "stride": int(summary.get("stride") or 1),
            "signal_mode": str(summary.get("signal_mode") or (summary.get("switches") or {}).get("signal_mode") or rules.get("signal_mode") or "cs_demean"),
            "multi_horizon": summary.get("multi_horizon") or None,
            "tier": summary.get("tier") or {"entry": rules.get("entry_thresh"), "exit": rules.get("exit_thresh"), "deadband": rules.get("rebalance_deadband")},
            **values, "t3_overlap_days": overlap, "checks": checks, "passed": all(checks.values()),
        }

    def passed_in(tracks: tuple[str, ...]) -> list[str]:
        return [name for name, item in candidates.items() if item["track"] in tracks and item["passed"]]

    def describe(name: str | None) -> dict[str, Any] | None:
        if name is None:
            return None
        keys = ("kind", "track", "source", "path", "mode", "stride", "signal_mode", "multi_horizon", "tier", "median_sharpe_008", "median_mdd_008", "seed_range_008", "ann_turnover")
        return {"candidate": name, **{key: candidates[name][key] for key in keys}}

    mh_pool, ms_pool = passed_in(("t1",)), passed_in(("t2", "t3"))
    mh_best = max(mh_pool, key=lambda name: candidates[name]["median_sharpe_008"]) if mh_pool else None  # 同分取登记顺序靠前的（max 取第一个）
    ms_best = max(ms_pool, key=lambda name: candidates[name]["median_sharpe_008"]) if ms_pool else None
    for item in candidates.values():  # K_AI28_AUX：未走主替换的 Track 2 / 3 候选
        item["aux_checks"] = None
        if item["track"] in ("t2", "t3") and not item["passed"]:
            corr = item["abs_corr_vs_regime_d"]
            item["aux_checks"] = {
                "abs_corr_vs_regime_d": corr is not None and corr <= float(aux_gate["max_abs_corr_vs_regime_d"]),
                "sharpe_008": item["median_sharpe_008"] >= float(aux_gate["min_sharpe_008"]),
                "sharpe_015": item["median_sharpe_015"] >= float(aux_gate["min_sharpe_015"]),
                "recent10_sharpe_008": item["recent10_sharpe_008"] >= float(aux_gate["min_recent10_sharpe_008"]),
                "ann_turnover": item["ann_turnover"] <= float(aux_gate["max_ann_turnover"]),
                "seed_range": item["seed_range_008"] <= float(aux_gate["max_seed_range"]),
            }
            item["aux_passed"] = all(item["aux_checks"].values())
        else:
            item["aux_passed"] = False
    aux_pool = [name for name, item in candidates.items() if item["aux_passed"]]
    ms_aux = max(aux_pool, key=lambda name: candidates[name]["median_sharpe_008"]) if aux_pool else None
    return {
        "stage": P28_MH_STAGE, "gate": "K_AI28", "aux_gate": "K_AI28_AUX", "primary_tag": P28_MH_PRIMARY,
        "thresholds": gates,
        "candidates": candidates,
        "MH_best": describe(mh_best), "MS_best": describe(ms_best), "MS_aux": describe(ms_aux),
        "n_passed": sum(1 for item in candidates.values() if item["passed"]), "n_candidates": len(candidates),
        "rule": (
            "K_AI28：① 0.08% 档跨集成组中位净夏普 ≥ 1.65（或 ≥ 1.58 且跨组中位日线最大回撤 > -12.0%）、② 0.15% 档中位 ≥ 1.45、③ 近 10 折（2023-12 ~ 2026-05）"
            " 日收益净夏普跨组中位 ≥ 1.95、④ 年化单边换手跨组中位 ≤ 65.0×、⑤ 与 p23_ref_t3_dev 的日收益 Pearson 相关（按集成组配对、共同日期对齐）"
            "绝对值中位 ≤ 0.15（T3 缺证时不可判定、不算通过）、种子组极差 ≤ 0.25 同时满足；MH_best = Track 1 过线者里 0.08% 中位最高者、MS_best = "
            "Track 2 / 3 过线者里最高者（同分取登记顺序靠前）。K_AI28_AUX：未走主替换的 Track 2 / 3 候选里，与 REGIME_D 的 |ρ| ≤ 0.65、0.08% ≥ 1.30、"
            " 0.15% ≥ 1.10、近 10 折 ≥ 1.20、换手 ≤ 55×、极差 ≤ 0.25 同时满足者里 0.08% 最高者为 MS_aux。"
        ),
        "t3_reference": {"run": P28_T3_RULE_RUN, "status": None if t3_evidence is None else t3_evidence.get("status"),
                         "reason": None if t3_evidence is None else t3_evidence.get("reason"), "n_days": None if t3_daily is None else len(t3_daily[0])},
        "conventions": {"recent_start": P28_RECENT_START, "corr_tag": "两侧同取 0.08% 基准档", "seed_range": "三个集成组 0.08% 档净夏普 max − min",
                        "median_mdd": "三个集成组 0.08% 档日线最大回撤的中位数（负数）"},
    }


def p28_ms_write_trigger(root: Path, trigger: Mapping[str, Any]) -> Path:
    """触发判定落盘（只写一次；已存在即拒绝覆写）。"""
    path = root / P28_MS_OUT_DIR / P28_MS_TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} 已经存在：触发判定只写一次")
    _write_atomic(path, json.dumps(trigger, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    return path


# ======================================================================================
# 阶段二十九 Track 4A：R1_B3 跨市场 Regime 缩放的两个零重训格与 K_AI29 触发判定
# （docs/PHASE29_REGISTER.md 第 3.5 节、口径 K29-16 ~ K29-19）
# ======================================================================================
P29_MATRIX_PATH = "docs/phase29_matrix.yaml"
P29_STAGE = ai.STAGE_P29
P29_AI_SECTION = "track4_ai_and_joint_q_v3"  # 矩阵里的段名
P29_OUT_DIR = "reports/indep_ai/phase29_b3"
P29_RUNS_DIR = f"{P29_OUT_DIR}/runs"
P29_DETAIL_DIR = f"{LOCAL_ROOT}/p29_b3_cells"
P29_TRIGGER_FILE = "trigger.json"
P29_GATE = "pass_gate_k_ai29"
P29_PRIMARY = "0.0800%"
P29_RECENT_START = P27_RECENT_START  # 近 10 折（2023-12 ~ 2026-05）
P29_T3_RULE_RUN = P28_T3_RULE_RUN  # ⑥ 的参照：纯开发窗的 T3_ASVOL（逐日序列由调用方经登记册核验后读入；本模块不读联合层）
P29_TRACK = "4a"
P29_RULES_CONFIG = "configs/indep_ai/p23_blend_base_v2_r1.yaml"  # 两个预测来源入库时的 trading 段都出自它（24H 执行档 db03 + 统一 P0 执行基线；阶段二十八 Track 1 同一来源）
P29_TRAIN_RUN = "p29_lgbm_b3_24h"  # 训练场（配置 configs/indep_ai/p29_lgbm_b3_24h.yaml，汇总落 reports/indep_ai/）
P29_TRAIN_FOLDER = "reports/indep_ai"
P29_OVERRIDDEN_RULE_KEYS = ("regime_scale_mode", "regime_defillama_lag", "resize_fraction", "execution_watch")  # 覆写键：与来源入库快照逐键核对时跳过
P29_COUNTERPART = {  # K29-19 ①：候选 → 各自的对照（同预测 / 同骨架的 R0_DEF 版本或 36 维场）
    "p29_ai_r1b3_24h": "p23_blend_best_regime_d", "p29_ai_r1b3_mh7030": "p28_mh_24_168_7030", "p29_lgbm_b3_24h": "p23_lgbm_pm",
}
P29_COUNTERPART_FOLDER = {"p23_blend_best_regime_d": P23_RUNS_DIR, "p28_mh_24_168_7030": P28_MH_RUNS_DIR, "p23_lgbm_pm": "reports/indep_ai"}
P29_AI29_RULE = (
    "K_AI29：候选 = 两个零重训格 + 一场训练（3 个）。① 0.08% 档跨集成组中位净夏普 > 1.644 且严格高于各自的对照（p29_ai_r1b3_24h 对 REGIME_D、"
    "p29_ai_r1b3_mh7030 对 p28_mh_24_168_7030、p29_lgbm_b3_24h 对 p23_lgbm_pm）；② 0.15% 档中位 ≥ 1.47；③ 近 10 折（2023-12-01 ~ 2026-05-31 的日收益净夏普，"
    "跨组中位）≥ 2.00；④ 年化单边换手（按初始权益归一化、跨组中位）≤ 60×；⑤ 种子组极差（三组 0.08% 档 max − min）≤ 0.25；⑥ 与 p23_ref_t3_dev 的 |ρ| ≤ 0.15"
    "（T3 缺证时不可判定、不算通过）。AI29_best = 过线者里 0.08% 中位最高者（同分取登记顺序靠前）。"
)


def p29_load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P29_MATRIX_PATH).read_text(encoding="utf-8"))


def p29_cells(root: Path, matrix: Mapping[str, Any]) -> list[Cell27]:
    """Track 4A 登记的两个零重训格（矩阵 ``track4_ai_and_joint_q_v3.track4a_ai_runs`` 里 ``type: zero_retrain_cell`` 的两项，登记顺序即落盘顺序）：
    沿用 ``Cell27`` 的覆写口径（口径 K29-17）——来源 = 预测来源运行的组级预测、规则 = 来源入库时的 trading 段 + D 路径 ``resize_fraction`` +
    ``trading.regime_scale_mode: r1_b3_defensive``；门槛取规则来源的值（矩阵不另列）。"""
    out: list[Cell27] = []
    for item in matrix[P29_AI_SECTION]["track4a_ai_runs"]:
        if str(item["type"]) != "zero_retrain_cell":
            continue
        source = str(item["source"])
        if source.startswith(_P27_LOCAL_PREFIX):  # 矩阵里写成仓内相对路径（outputs/<运行名>），格定义里统一用运行名
            source = source[len(_P27_LOCAL_PREFIX):]
        if str(item["regime_mode"]) != b2f.REGIME_B3:
            raise ValueError(f"{item['id']}：阶段二十九 Track 4A 只登记 {b2f.REGIME_B3!r}，得到 {item['regime_mode']!r}")
        cell = Cell27(
            id=str(item["id"]), prediction_run=source, hold_hours=24, path="D" if item.get("resize_fraction") is not None else "A",
            resize_fraction=None if item.get("resize_fraction") is None else float(item["resize_fraction"]),
            mode=b2f.REGIME_B3, defillama_lag=int(item.get("defillama_lag", 1)), entry_thresh=0.0, exit_thresh=0.0,
        )
        rules = p29_rules(root, cell)
        out.append(dataclasses.replace(cell, entry_thresh=rules.entry_thresh, exit_thresh=rules.exit_thresh))
    ids = [cell.id for cell in out]
    if len(set(ids)) != len(ids):
        raise ValueError("Phase 29 Track 4A 登记的格 ID 有重复")
    return out


def p29_find_cell(root: Path, matrix: Mapping[str, Any], cell_id: str) -> Cell27:
    for cell in p29_cells(root, matrix):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 29 Track 4A 登记的格清单里")


def p29_params(root: Path, cell: Cell27) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数（规则来源配置；只换运行 ID）。"""
    cfg = yaml.safe_load((root / P29_RULES_CONFIG).read_text(encoding="utf-8"))
    return ai.load_params(cfg, run_id=cell.id)


def p29_check_rules_source(root: Path, cell: Cell27, rules: bt.TradingRules) -> dict[str, Any]:
    """口径 K29-17「规则 = 预测来源入库时的 trading 段」的证据：来源目录里入库的 ``config_snapshot.yaml`` 的 ``resolved.trading`` 逐键等于这一格的
    规则（覆写键 regime_scale_mode / regime_defillama_lag / resize_fraction / execution_watch 除外；非 ``TradingRules`` 字段的键不比）。对不上即拒绝。"""
    path = root / LOCAL_ROOT / cell.prediction_run / "config_snapshot.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{cell.id}：预测来源 {cell.prediction_run} 没有入库的配置快照（{path.as_posix()}）")
    landed = dict((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("resolved", {}).get("trading", {}) or {})
    fields = {f.name for f in dataclasses.fields(bt.TradingRules)}
    checked, skipped = {}, []
    for key, value in landed.items():
        if key in P29_OVERRIDDEN_RULE_KEYS:
            continue
        if key not in fields:
            skipped.append(key)
            continue
        mine = getattr(rules, key)
        if mine != value:
            raise ValueError(
                f"{cell.id}：规则来源 {P29_RULES_CONFIG} 解析出的 trading.{key} = {mine!r} 与预测来源入库快照的 {value!r} 不一致——来源的规则段不是这份配置"
            )
        checked[key] = mine
    return {"source": path.relative_to(root).as_posix(), "n_checked": len(checked), "overridden": list(P29_OVERRIDDEN_RULE_KEYS), "not_rule_fields": skipped}


def p29_rules(root: Path, cell: Cell27) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：来源入库时的 trading 段（规则来源配置，经 :func:`p29_check_rules_source` 与来源快照逐键核对）+ D 路径
    ``resize_fraction`` + ``R1_B3``（口径 K29-17）；统一 P0 执行基线必须已经全部打开。"""
    rules = p29_params(root, cell).rules
    if rules.phase_budget is not None or rules.decision_hours != 24:
        raise ValueError(f"{cell.id}：阶段二十九 Track 4A 只登记每日 UTC 00 决策的 A / D 两条路径")
    rules = dataclasses.replace(
        rules, resize_fraction=cell.resize_fraction, regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag), execution_watch=True,
    )
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    p29_check_rules_source(root, cell, rules)
    return rules


class P29Worlds(P25Worlds):
    """阶段二十九 Track 4A 两个格共用的缓存（样本世界、组级预测、Regime 序列）。Regime 序列按模式分流：``r1_b3_defensive`` = Batch 2 市场级面板
    （R0_DEF 的 4 个指标）+ Batch 3 宏面板（另 4 个），经 :func:`batch3_features.regime_scale_b3`；其他模式同阶段二十五。冒烟用合成面板。"""

    def __init__(self, root: Path, *, smoke: bool = False, out_root: Path | None = None) -> None:
        super().__init__(root, smoke=smoke, out_root=out_root)
        self.regime_panels: dict[tuple[str, int], dict[str, Any]] = {}

    def regime(self, cell: Cell27, world: ai.World) -> Any:
        if cell.mode != b2f.REGIME_B3:
            return super().regime(cell, world)
        key = (cell.mode, int(cell.defillama_lag))
        if key not in self.regimes:
            folder, macro_folder = b2f.default_panel_dir(), b3f.default_panel_dir()
            if self.smoke:
                market, macro = b2f.synthetic_batch2(world.dense)[1], b3f.synthetic_macro(world.dense)
                self.regime_panels[key] = {
                    "source": "synthetic", "identity": None, "batch3": {"source": "synthetic", "identity": None},
                }
            else:
                market, macro = b2f.load_market(folder), b3f.load_macro(macro_folder)
                self.regime_panels[key] = {
                    "source": repo_path_text(folder), "identity": {b2f.MARKET_FILE: b2f.file_identity(folder / b2f.MARKET_FILE)},
                    "batch3": {"source": repo_path_text(macro_folder), "identity": b3f.panel_identity(macro_folder)},
                }
            self.regimes[key] = b3f.regime_scale_b3(market, macro, start=world.dense.start, n_hours=world.dense.n_hours, defillama_lag=key[1])
        return self.regimes[key]


def p29_run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell27, worlds: P29Worlds, *, log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 29 Track 4A 格（每格只跑一次；全部 5 档 + 日频相位）：与阶段二十七 / 二十八同一重放，阶段标签换成阶段二十九，另登记
    R1_B3 的规则原文、两份面板的身份、指标清单与 K_AI29 ① 的对照名。返回 (入库汇总, 逐单明细)。"""
    summary, details = p27_run_cell(
        root, matrix, cell, worlds, log=log, stage=P29_STAGE, track=P29_TRACK, params=p29_params(root, cell), rules=p29_rules(root, cell),
    )
    key = (cell.mode, int(cell.defillama_lag))
    summary["rules_source"] = P29_RULES_CONFIG
    summary["regime"].update({
        "rule": b2f.regime_rule(cell.mode), "indicators": [list(pair) for pair in b2f.REGIME_B3_INDICATORS], "panels": worlds.regime_panels[key],
    })
    summary["compare_against"] = P29_COUNTERPART[cell.id]
    summary["rules_source_check"] = p29_check_rules_source(root, cell, p29_params(root, cell).rules)  # 覆写键之外的规则与来源入库快照逐键相同
    return summary, details


def p29_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / P29_RULES_CONFIG).read_text(encoding="utf-8"))
    cell = p29_find_cell(root, p29_load_matrix(root), str(summary["cell"]))
    resolved = yaml.safe_load(ai.snapshot(cfg, p29_params(root, cell)))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "kind", "path", "mode", "defillama_lag", "stride", "prediction_run", "hold_hours", "signal_mode", "pred_ema_halflife_days", "capital", "min_notional", "primary_tag")}
    head["path_switch"] = summary["path_switch"]
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p29_cell_markdown(summary: Mapping[str, Any]) -> str:
    """格汇总的 Markdown（只描述）：主计分档各集成组的净夏普 / 年化收益 / 最大回撤 / 年化单边换手，另列 0.15% 压力档与相位下限。"""
    primary = str(summary["primary_tag"])
    regime = summary.get("regime") or {}
    lines = [
        f"# {summary['cell']} — 阶段二十九 Track 4A 零重训格（预测 `{summary['prediction_run']}` + D 路径 resize_fraction {summary['path_switch']['resize_fraction']:g}"
        f" + Regime {summary['mode']}）", "",
        f"- 来源运行的组级预测：`{summary['prediction_run']}`（{summary['hold_hours']}H 标签）；规则来源：`{summary['rules_source']}`（与来源入库快照的 trading 段逐键核对 "
        f"{summary['rules_source_check']['n_checked']} 项）",
        f"- 窗口：{summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；主计分档 {primary}",
        f"- 执行档：开仓 {summary['tier']['entry']:.4f} / 平仓 {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:.2f}；DefiLlama 滞后 T−{summary['defillama_lag']}；"
        f"调仓日历 decision_stride_days = {summary['path_switch']['decision_stride_days']}（相位 {summary['path_switch']['decision_day_phase']} 时）",
        f"- Regime：`{regime.get('code')}`（{regime.get('rule')}）；序列在回放窗口上的均值 {regime.get('mean', float('nan')):.4f}、最小 {regime.get('min', float('nan')):.4f}；"
        f"K_AI29 ① 的对照：`{summary['compare_against']}`",
        "",
        f"| 集成组 | 净夏普（{primary}） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["groups"].items():
        level, stress = block["levels"][primary], block["levels"].get("0.1500%")
        phase_low = min((float(item["metrics"]["sharpe"]) for item in block["phases"].values()), default=None)
        lines.append(
            f"| {group} | {level['metrics']['sharpe']:.4f} | {level['metrics']['ann_return']:.2%} | {level['metrics']['max_drawdown']:.2%} | "
            f"{level.get('turnover_annual', float('nan')):.1f}× | {'—' if stress is None else format(stress['metrics']['sharpe'], '.4f')} | "
            f"{'—' if phase_low is None else format(phase_low, '.4f')} |"
        )
    if summary.get("execution_watch"):
        lines += ["", "- 成交之后的全账户事后敞口观测（`execution_watch`）只观测、不补成交；逐组统计见 `summary.json`。"]
    lines += ["", "- 每格只跑一次、零重训、零调参；本文件只描述，判定见 `reports/indep_ai/phase29_b3/trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def p29_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 29 Track 4A 格落盘（与阶段二十二 ~ 二十八同一状态机）；已落盘的格拒绝覆写。"""
    return p27_write_cell(root, summary, details, snapshot, runs_dir=P29_RUNS_DIR, detail_dir=P29_DETAIL_DIR, markdown=p29_cell_markdown)


def p29_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell27, worlds: P29Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 29 Track 4A 格并落盘（已落盘的格拒绝覆盖）。"""
    log(
        f"[{cell.id}] 预测 {cell.prediction_run}；{cell.signal_mode} {cell.entry_thresh:g} / {cell.exit_thresh:g}；"
        f"D 路径 resize_fraction {cell.resize_fraction:g} + Regime {cell.mode}（K_AI29 ① 对照 {P29_COUNTERPART[cell.id]}）"
    )
    summary, details = p29_run_cell(root, matrix, cell, worlds, log=log)
    return p29_write_cell(worlds.out_root, summary, details, p29_cell_snapshot(root, summary))


def p29_summary_path(root: Path, cell: Cell27) -> Path:
    return root / P29_RUNS_DIR / cell.id / "summary.json"


def p29_load_summary(root: Path, cell: Cell27) -> dict[str, Any]:
    path = p29_summary_path(root, cell)
    if not path.exists():
        raise FileNotFoundError(f"{cell.id} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p29_candidate_order(matrix: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """K_AI29 的 3 个候选（登记顺序）：两个零重训格 + 一场训练；每项 ``(名称, 类别, 汇总所在目录)``。"""
    section = matrix[P29_AI_SECTION]["track4a_ai_runs"]
    return (
        [(str(item["id"]), "cell", P29_RUNS_DIR) for item in section if str(item["type"]) == "zero_retrain_cell"]
        + [(str(item["id"]), "run", P29_TRAIN_FOLDER) for item in section if str(item["type"]) == "lgbm_train"]
    )


def p29_load_counterpart(root: Path, name: str) -> dict[str, Any]:
    return p28_load_candidate(root, name, "counterpart", P29_COUNTERPART_FOLDER[name])


def p29_ai29_trigger(
    root: Path, matrix: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None, t3_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """K_AI29：3 个候选全部落盘之后的机械判定（只读；阈值逐项取自矩阵的 ``pass_gate_k_ai29``；口径 K29-19）。

    ``t3_daily`` 是纯开发窗 ``p23_ref_t3_dev`` 的 ``(日期, 日收益)``（由调用方经登记册核验后读入；来源核验不通过时给 ``None`` 并把证据放进
    ``t3_evidence``——⑥ 不可判定、不算通过）。① 的对照按 :data:`P29_COUNTERPART` 读已入库汇总的 0.08% 档中位净夏普，候选必须严格高于它；
    ``AI29_best`` = 过线者里 0.08% 中位最高者（同分取登记顺序靠前）。"""
    gate = matrix[P29_AI_SECTION][P29_GATE]
    candidates: dict[str, dict[str, Any]] = {}
    for index, (name, kind, folder) in enumerate(p29_candidate_order(matrix)):
        summary = p28_load_candidate(root, name, kind, folder)
        tag = P29_PRIMARY
        corr_t3, overlap = p28_abs_corr_vs_t3(summary, tag, t3_daily)
        counterpart = P29_COUNTERPART[name]
        counterpart_sharpe = p25_median_sharpe(p29_load_counterpart(root, counterpart), tag)
        values = {
            "median_sharpe_008": p25_median_sharpe(summary, tag),
            "median_mdd_008": p25_median_mdd(summary, tag),
            "median_sharpe_015": p25_median_sharpe(summary, "0.1500%"),
            "recent10_sharpe_008": p25_recent_sharpe(summary, tag, start=P29_RECENT_START),
            "ann_turnover": p25_turnover(summary, tag),
            "seed_range_008": p25_seed_range(summary, tag),
            "abs_corr_vs_t3": corr_t3, "abs_corr_vs_regime_d": p25_abs_corr_vs_regime_d(root, summary, tag),
            "counterpart": counterpart, "counterpart_median_sharpe_008": counterpart_sharpe,
        }
        checks = {
            "sharpe_008": values["median_sharpe_008"] > float(gate["min_sharpe_008"]),
            "beats_counterpart": values["median_sharpe_008"] > counterpart_sharpe,
            "sharpe_015": values["median_sharpe_015"] >= float(gate["min_sharpe_015"]),
            "recent10_sharpe_008": values["recent10_sharpe_008"] >= float(gate["min_recent10_sharpe_008"]),
            "ann_turnover": values["ann_turnover"] <= float(gate["max_ann_turnover"]),
            "seed_range": values["seed_range_008"] <= float(gate["max_seed_range"]),
            "abs_corr_vs_t3": corr_t3 is not None and corr_t3 <= float(gate["max_abs_corr_vs_t3"]),
        }
        if not gate["beat_r0_def_counterpart"]:  # 登记为 true；为 false 时对照项不参与判定（只描述）
            checks["beats_counterpart"] = True
        rules = summary.get("rules") or _p28_candidate_rules(root, summary, name)
        candidates[name] = {
            "kind": kind, "order": index, "source": str(summary.get("prediction_run") or summary.get("reused_predictions_from") or name),
            "path": str(summary.get("path") or "A"), "mode": str(summary.get("mode") or (summary.get("regime") or {}).get("mode") or "off"),
            "signal_mode": str(summary.get("signal_mode") or (summary.get("switches") or {}).get("signal_mode") or rules.get("signal_mode") or "cs_demean"),
            "tier": summary.get("tier") or {"entry": rules.get("entry_thresh"), "exit": rules.get("exit_thresh"), "deadband": rules.get("rebalance_deadband")},
            **values, "t3_overlap_days": overlap, "checks": checks, "passed": all(checks.values()),
        }

    def describe(name: str | None) -> dict[str, Any] | None:
        if name is None:
            return None
        keys = ("kind", "source", "path", "mode", "signal_mode", "tier", "median_sharpe_008", "median_sharpe_015", "recent10_sharpe_008", "ann_turnover",
                "seed_range_008", "abs_corr_vs_t3", "counterpart", "counterpart_median_sharpe_008")
        return {"candidate": name, **{key: candidates[name][key] for key in keys}}

    pool = [name for name, item in candidates.items() if item["passed"]]
    best = max(pool, key=lambda name: candidates[name]["median_sharpe_008"]) if pool else None  # 同分取登记顺序靠前的（max 取第一个）
    return {
        "stage": P29_STAGE, "gate": "K_AI29", "primary_tag": P29_PRIMARY, "thresholds": gate, "rule": P29_AI29_RULE,
        "candidates": candidates, "AI29_best": describe(best),
        "n_passed": len(pool), "n_candidates": len(candidates),
        "t3_reference": {"run": P29_T3_RULE_RUN, "status": None if t3_evidence is None else t3_evidence.get("status"),
                         "reason": None if t3_evidence is None else t3_evidence.get("reason"), "n_days": None if t3_daily is None else len(t3_daily[0])},
        "conventions": {"recent_start": P29_RECENT_START, "corr_tag": "两侧同取 0.08% 基准档", "seed_range": "三个集成组 0.08% 档净夏普 max − min",
                        "counterpart": "对照的 0.08% 档跨组中位净夏普（已入库汇总现读）；格的三个集成组账本同法"},
    }


def p29_trigger_markdown(trigger: Mapping[str, Any]) -> str:
    """触发判定的 Markdown（只描述）。"""
    lines = [
        "# 阶段二十九 Track 4A · `K_AI29` 触发判定", "",
        f"- 过线：{trigger['n_passed']} / {trigger['n_candidates']}；`AI29_best` = {(trigger['AI29_best'] or {}).get('candidate') or '无'}",
        f"- 判定规则：{trigger['rule']}", "",
        "| 候选 | 类别 | 0.08% 中位 | 对照 | 对照 0.08% | ① 夏普 > 1.644 | ① 严格高于对照 | ② 0.15% 中位 ≥ 1.47 | ③ 近 10 折 ≥ 2.00 | ④ 换手 ≤ 60× | ⑤ 极差 ≤ 0.25 | ⑥ \\|ρ(T3)\\| ≤ 0.15 | 通过 |",
        "| :--- | :--- | ---: | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    def mark(ok: bool) -> str:
        return "✓" if ok else "✗"

    for name, item in trigger["candidates"].items():
        corr = "缺证" if item["abs_corr_vs_t3"] is None else f"{item['abs_corr_vs_t3']:.3f}"
        lines.append(
            f"| `{name}` | {item['kind']} | {item['median_sharpe_008']:.4f} | `{item['counterpart']}` | {item['counterpart_median_sharpe_008']:.4f} | "
            f"{mark(item['checks']['sharpe_008'])} | {mark(item['checks']['beats_counterpart'])} | {item['median_sharpe_015']:.4f} {mark(item['checks']['sharpe_015'])} | "
            f"{item['recent10_sharpe_008']:.4f} {mark(item['checks']['recent10_sharpe_008'])} | {item['ann_turnover']:.1f}× {mark(item['checks']['ann_turnover'])} | "
            f"{item['seed_range_008']:.4f} {mark(item['checks']['seed_range'])} | {corr} {mark(item['checks']['abs_corr_vs_t3'])} | {'过线' if item['passed'] else '不过线'} |"
        )
    ref = trigger["t3_reference"]
    lines += [
        "", f"- ⑥ 的参照 `{ref['run']}`：{'可判定' if ref['status'] is None else ref['status']}（{ref['reason'] or '登记册核验通过'}；{ref['n_days'] or 0} 天）",
        "- 只读、机械判定；过线只触发 Track 4B 的条件运行 `p29_q3_r1b3`，不构成提名或晋级。", "",
    ]
    return "\n".join(lines)


def p29_write_trigger(root: Path, trigger: Mapping[str, Any]) -> Path:
    """触发判定落盘（只写一次；已存在即拒绝覆写）。"""
    path = root / P29_OUT_DIR / P29_TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} 已经存在：触发判定只写一次")
    _write_atomic(path, json.dumps(trigger, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(path.with_suffix(".md"), p29_trigger_markdown(trigger))
    return path


# ======================================================================================
# 阶段三十：零重训格（Track 0B 交叉融合诊断 / Track 1 慢入快出 / Track 2B 适应格 / Track 3 FiLM 格）与三份触发判定
# （docs/PHASE30_REGISTER.md 第 3.3 ~ 3.6 节与口径 K30-1 ~ K30-14；全部只用 21 折开发窗的开发面板，零重训、零调参；每格只跑一次）
# ======================================================================================
P30_MATRIX_PATH = "docs/phase30_matrix.yaml"
P30_STAGE = ai.STAGE_P30
P30_PRIMARY = "0.0800%"
P30_STRESS = "0.1500%"
P30_TRACKS: tuple[str, ...] = ("0b", "exec", "adapt", "film")
P30_TRACK_LABEL = {"0b": "Track 0B", "exec": "Track 1", "adapt": "Track 2B", "film": "Track 3"}
P30_OUT_DIR = {
    "0b": "reports/indep_ai/phase30_diag", "exec": "reports/indep_ai/phase30_exec",
    "adapt": "reports/indep_ai/phase30_adapt", "film": "reports/indep_ai/phase30_film",
}
P30_RUNS_DIR = {track: f"{folder}/runs" for track, folder in P30_OUT_DIR.items()}
P30_DETAIL_DIR = {track: f"{LOCAL_ROOT}/p30_{track}_cells" for track in P30_TRACKS}
P30_TRIGGER_FILE = "trigger.json"
P30_OVERRIDDEN_RULE_KEYS = ("resize_fraction", "resize_reduce_fraction", "open_fraction", "regime_scale_mode", "regime_defillama_lag", "execution_watch")
P30_REGIME_D_RUN = P25_REGIME_D_RUN  # 24H 族 / Adapt / Film 的对照：Phase 23 的 REGIME_D 格
P30_MH_RUN = "p28_mh_24_168_7030"  # MH 族的对照：Phase 28 Track 1 的 70 / 30 多周期格
P30_ANCHOR_FOLDER = {P30_REGIME_D_RUN: P23_RUNS_DIR, P30_MH_RUN: P28_MH_RUNS_DIR}
P30_HOURS = (0, 4, 8, 12, 16, 20)
P30_AGING_BUCKETS: dict[str, tuple[int, ...]] = {"M1": (3, 6, 9, 12), "M2": (4, 7, 10, 1), "M3": (5, 8, 11, 2)}  # 自然月（口径 K30-1）
P30_REVERSAL_LABELS = ("TOP_69K", "CRASH_LUNA", "VSQ_2301", "VSQ_2310", "VSQ_2408")


@dataclass(frozen=True)
class Cell30:
    """阶段三十的一个零重训格：复用来源运行（训练场 / 融合运行 / 多周期合成）的组级预测，只换路径 D、慢入快出的两个键与 Regime。
    ``params_config`` 给出解析参数与规则的配置（缺省 ``configs/indep_ai/<prediction_run>.yaml``；多周期合成源没有自己的配置文件，用 24H 源的）。"""

    id: str
    track: str  # 0b | exec | adapt | film
    prediction_run: str
    family: str = "24h"  # 24h | mh | diag
    anchor: str | None = None  # 对照格（K_EXEC30 / K_ADAPT30 / K_FILM30 的比较对象）
    resize_fraction: float | None = None
    resize_reduce_fraction: float | None = None
    open_fraction: float | None = None
    mode: str = REGIME_OFF
    defillama_lag: int = 1
    params_config: str | None = None

    @property
    def config(self) -> str:
        return self.params_config or f"configs/indep_ai/{self.prediction_run}.yaml"

    @property
    def source(self) -> str:
        return self.config


def p30_load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P30_MATRIX_PATH).read_text(encoding="utf-8"))


def _p30_opt(value: Any) -> float | None:
    return None if value is None else float(value)


def _p30_exec(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "resize_fraction": _p30_opt(item.get("resize_fraction")), "resize_reduce_fraction": _p30_opt(item.get("resize_reduce_fraction")),
        "open_fraction": _p30_opt(item.get("open_fraction")),
    }


def p30_diag_cells(matrix: Mapping[str, Any]) -> list[Cell30]:
    """Track 0B 的两个交叉融合格（矩阵 ``track0b_p28_cross_diag.cells``）：预测源 = 本阶段为它落盘的融合运行 ``p30_diag_blend_<代号>``
    （左源 × 右源，50 / 50 截面 Z-score 融合），规则 = D 路径 0.5× + R0_DEF（与对角线格逐键相同；口径 K30-3）。"""

    def blend_name(cell_id: str) -> str:
        if not cell_id.startswith("p30_diag_") or not cell_id.endswith("_reg_d"):
            raise ValueError(f"Track 0B 的格 ID 应形如 p30_diag_<代号>_reg_d，得到 {cell_id!r}")
        return f"p30_diag_blend_{cell_id[len('p30_diag_'): -len('_reg_d')]}"  # = 融合运行名 = configs/indep_ai/<融合运行名>.yaml

    return [
        Cell30(
            id=str(item["id"]), track="0b", family="diag", prediction_run=blend_name(str(item["id"])),
            resize_fraction=0.5, resize_reduce_fraction=None, open_fraction=None, mode=REGIME_DEFENSIVE,
        )
        for item in matrix["track0b_p28_cross_diag"]["cells"]
    ]


def p30_exec_cells(matrix: Mapping[str, Any]) -> list[Cell30]:
    """Track 1 的四个慢入快出格（矩阵 ``track1_debt5_asymmetric_exec.cells``）：预测源与对照按矩阵，执行开关按矩阵逐格。"""
    return [
        Cell30(
            id=str(item["id"]), track="exec", family=str(item["family"]), anchor=str(item["anchor_run"]), prediction_run=str(item["prediction_source"]),
            mode=str(item["regime_scale_mode"]), defillama_lag=int(item.get("defillama_lag", 1)), **_p30_exec(item),
            params_config=P28_MH_RULES_CONFIG if str(item["prediction_source"]) == P30_MH_RUN else None,
        )
        for item in matrix["track1_debt5_asymmetric_exec"]["cells"]
    ]


def p30_adapt_cells(matrix: Mapping[str, Any], *, exec_best: Mapping[str, Any] | None = None) -> list[Cell30]:
    """Track 2B 的适应格（矩阵 ``track2_debt4_adaptation.stage2b_fusion_and_cells.cells``）：``p30_adapt_reg_d`` 恒登记；``p30_adapt_exec_reg_d``
    只在 ``exec_best``（K_EXEC30 过线的 24H 格的执行开关）给出时登记，并沿用它的两个键。"""
    section = matrix["track2_debt4_adaptation"]["stage2b_fusion_and_cells"]
    blend = str(section["blend_id"])
    out: list[Cell30] = []
    for item in section["cells"]:
        if item.get("conditional_on"):
            if exec_best is None:
                continue
            out.append(Cell30(
                id=str(item["id"]), track="adapt", anchor=matrix["track2_debt4_adaptation"]["gate_K_ADAPT30"]["anchor"], prediction_run=blend,
                resize_fraction=float(item.get("resize_fraction", 0.5)),  # 矩阵只写条件：规则与 p30_adapt_reg_d 相同，另加 Exec_best 的两个键
                mode=str(item.get("regime_scale_mode") or REGIME_DEFENSIVE),
                **{key: exec_best[key] for key in ("open_fraction", "resize_reduce_fraction") if key in exec_best},
            ))
        else:
            out.append(Cell30(
                id=str(item["id"]), track="adapt", anchor=matrix["track2_debt4_adaptation"]["gate_K_ADAPT30"]["anchor"], prediction_run=blend,
                resize_fraction=float(item["resize_fraction"]), mode=str(item["regime_scale_mode"]),
            ))
    return out


def p30_film_cells(matrix: Mapping[str, Any]) -> list[Cell30]:
    """Track 3 的两个融合格（矩阵 ``track3_debt12_film_ctx.fusion_and_cells``）：预测源 = ``p30_blend_film_raw``；``d_only`` 有路径 D、无 R0_DEF，
    ``reg_d`` 路径 D + R0_DEF。"""
    section = matrix["track3_debt12_film_ctx"]["fusion_and_cells"]
    return [
        Cell30(
            id=str(item["id"]), track="film", family="24h", anchor=str(section.get("anchor") or P30_REGIME_D_RUN), prediction_run=str(section["blend_id"]),
            resize_fraction=float(item["resize_fraction"]), mode=REGIME_OFF if item.get("regime_scale_mode") is None else str(item["regime_scale_mode"]),
        )
        for item in section["cells"]
    ]


def p30_all_cells(matrix: Mapping[str, Any], *, exec_best: Mapping[str, Any] | None = None) -> list[Cell30]:
    cells = [*p30_diag_cells(matrix), *p30_exec_cells(matrix), *p30_adapt_cells(matrix, exec_best=exec_best), *p30_film_cells(matrix)]
    ids = [cell.id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("Phase 30 登记的格 ID 有重复")
    return cells


def p30_find_cell(matrix: Mapping[str, Any], cell_id: str, *, exec_best: Mapping[str, Any] | None = None) -> Cell30:
    for cell in p30_all_cells(matrix, exec_best=exec_best):
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 30 登记的格清单里（或它的条件尚未成立）")


def p30_params(root: Path, cell: Cell30) -> ai.AiParams:
    """这一格用于建世界与六段核对的解析参数（预测来源的配置；只换运行名）。"""
    cfg = yaml.safe_load((root / cell.config).read_text(encoding="utf-8"))
    return ai.load_params({**cfg, "run": {**cfg["run"], "name": cell.id}}, run_id=cell.id)


def p30_check_rules_source(root: Path, cell: Cell30, rules: bt.TradingRules) -> dict[str, Any]:
    """「规则 = 预测来源入库时的 trading 段」的证据：来源目录里 ``config_snapshot.yaml`` 的 ``resolved.trading`` 逐键等于这一格的规则
    （覆写键之外；非 ``TradingRules`` 字段的键不比）。对不上即拒绝。"""
    path = root / LOCAL_ROOT / cell.prediction_run / "config_snapshot.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{cell.id}：预测来源 {cell.prediction_run} 没有入库的配置快照（{path.as_posix()}）")
    landed = dict((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("resolved", {}).get("trading", {}) or {})
    fields = {f.name for f in dataclasses.fields(bt.TradingRules)}
    checked, skipped = {}, []
    for key, value in landed.items():
        if key in P30_OVERRIDDEN_RULE_KEYS:
            continue
        if key not in fields:
            skipped.append(key)
            continue
        mine = getattr(rules, key)
        if mine != value:
            raise ValueError(
                f"{cell.id}：规则来源 {cell.config} 解析出的 trading.{key} = {mine!r} 与预测来源入库快照的 {value!r} 不一致——来源的规则段不是这份配置"
            )
        checked[key] = mine
    return {"source": path.relative_to(root).as_posix(), "n_checked": len(checked), "overridden": list(P30_OVERRIDDEN_RULE_KEYS), "not_rule_fields": skipped}


def p30_rules(root: Path, cell: Cell30) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：预测来源配置的 trading 段 + 路径 D + 慢入快出的两个键 + Regime（口径 K30-4 / K30-5）；统一 P0 执行基线必须已经全部打开。"""
    rules = p30_params(root, cell).rules
    if rules.phase_budget is not None or rules.decision_hours != 24:
        raise ValueError(f"{cell.id}：Phase 30 的格只登记每日 UTC 00 决策的 A / D 两条路径")
    rules = dataclasses.replace(
        rules, resize_fraction=cell.resize_fraction, resize_reduce_fraction=cell.resize_reduce_fraction, open_fraction=cell.open_fraction,
        regime_scale_mode=cell.mode, regime_defillama_lag=int(cell.defillama_lag), execution_watch=True,
    )
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    p30_check_rules_source(root, cell, rules)
    return rules


def p30_units(summary: Mapping[str, Any]) -> dict[str, Any]:
    return summary["groups"] if "groups" in summary else summary["runs"]


def p30_phase_medians(summary: Mapping[str, Any], tag: str = P30_PRIMARY) -> list[float]:
    """六个相位各自「三个集成组净夏普的中位数」（口径 K30-1 的 six_phase 基础量，顺序 00 / 04 / 08 / 12 / 16 / 20）。"""
    units = p30_units(summary)
    return [float(np.median([float(units[g]["phases"][str(hour)]["metrics"]["sharpe"]) for g in units])) for hour in P30_HOURS]


def p30_six_phase(summary: Mapping[str, Any], tag: str = P30_PRIMARY) -> dict[str, Any]:
    """``{"median": 六个相位中位数的中位, "min": 六个相位中位数的最小值（最差时点）, "per_phase": {...}}``（口径 K30-1）。"""
    medians = p30_phase_medians(summary, tag)
    return {"median": float(np.median(medians)), "min": float(min(medians)), "per_phase": {str(hour): value for hour, value in zip(P30_HOURS, medians, strict=True)}}


def p30_m123(summary: Mapping[str, Any], tag: str = P30_PRIMARY) -> dict[str, Any]:
    """季度内老化（口径 K30-1）：三个集成组的基准档日收益先逐日平均成一条序列，再在自然月桶 M1 / M2 / M3 上算年化夏普；``gap`` = M1 − M3。"""
    daily = p25_daily(summary, tag)
    dates = next(iter(daily.values()))[0]
    if any(other[0] != dates for other in daily.values()):
        raise RuntimeError("三个集成组的日收益日期向量不一致，无法逐日平均")
    mean_series = np.mean([values for _, values in daily.values()], axis=0)
    out: dict[str, Any] = {}
    for name, months in P30_AGING_BUCKETS.items():
        mask = np.asarray([int(day[5:7]) in months for day in dates])
        out[name] = float(bt.sharpe_of(mean_series[mask]))
    out["gap"] = out["M1"] - out["M3"]
    return out


def p30_reversal(summary: Mapping[str, Any], windows: Mapping[str, Sequence[str]], tag: str = P30_PRIMARY) -> dict[str, Any]:
    """五大反转窗口的累计净收益（口径 K30-2）：每窗 ``Π(1 + r_d) − 1``（两端含），跨组中位与逐组读数；``sum`` = 五窗之和的跨组中位与逐组读数。"""
    daily = p25_daily(summary, tag)
    out: dict[str, Any] = {"windows": {}, "sum": {}}
    totals: dict[str, float] = {}
    for name, (start, end) in windows.items():
        per: dict[str, float] = {}
        for unit, (dates, returns) in daily.items():
            mask = np.asarray([(start <= day <= end) for day in dates])
            per[unit] = float(np.prod(1.0 + returns[mask]) - 1.0) if mask.any() else 0.0
            totals[unit] = totals.get(unit, 0.0) + per[unit]
        out["windows"][name] = {"start": start, "end": end, "median": float(np.median(list(per.values()))), "groups": per}
    out["sum"] = {"median": float(np.median(list(totals.values()))), "groups": totals}
    return out


def p30_exec_switches(cell: Cell30) -> dict[str, Any]:
    return {key: getattr(cell, key) for key in ("resize_fraction", "resize_reduce_fraction", "open_fraction")}


def p30_run_cell(
    root: Path, matrix: Mapping[str, Any], cell: Cell30, worlds: P25Worlds, *, log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 30 格（每格只跑一次；全部 5 档 + 日频相位 + 事后敞口观测）：与阶段二十七 / 二十八同一重放（:func:`p27_run_cell`），
    阶段标签换成阶段三十，另登记本格的执行开关、对照与规则来源核对。返回 (入库汇总, 逐单明细)。"""
    params, rules = p30_params(root, cell), p30_rules(root, cell)
    view = Cell27(
        id=cell.id, prediction_run=cell.prediction_run, hold_hours=int(params.window.hold_hours), path="D" if cell.resize_fraction is not None else "A",
        resize_fraction=cell.resize_fraction, mode=cell.mode, defillama_lag=cell.defillama_lag,
    )
    summary, details = p27_run_cell(root, matrix, view, worlds, log=log, stage=P30_STAGE, track=f"t{cell.track}", params=params, rules=rules)
    summary["rules_source"] = cell.config
    summary["path_switch"].update({"resize_reduce_fraction": rules.resize_reduce_fraction, "open_fraction": rules.open_fraction})
    summary["phase30"] = {
        "track": cell.track, "family": cell.family, "anchor": cell.anchor, "exec_switches": p30_exec_switches(cell),
        "rules_source_check": p30_check_rules_source(root, cell, rules),
    }
    return summary, details


def p30_cell_markdown(summary: Mapping[str, Any]) -> str:
    """格汇总的 Markdown（只描述）：主计分档各集成组的净夏普 / 年化收益 / 最大回撤 / 年化单边换手，另列 0.15% 压力档、相位下限，以及 UTC 00:00
    主指标旁并列的六时点中位 / 最差时点（口径 K30-1，D03 纪律）。"""
    primary = str(summary["primary_tag"])
    info = summary.get("phase30") or {}
    six = p30_six_phase(summary, primary)
    label = P30_TRACK_LABEL.get(str(info.get("track") or ""), "Phase 30")
    switches = info.get("exec_switches") or {}
    exec_text = "、".join(
        f"{key} {value:g}" for key, value in switches.items() if value is not None
    ) or "A 路径（无调仓比例）"
    lines = [
        f"# {summary['cell']} — 阶段三十 {label} 零重训格（预测 `{summary['prediction_run']}`；{exec_text}"
        + ("" if summary.get("mode") in (None, "off") else f"；Regime {summary['mode']}") + "）", "",
        f"- 来源运行的组级预测：`{summary['prediction_run']}`（{summary['hold_hours']}H 标签）；规则来源：`{summary['rules_source']}`"
        + ("" if not info.get("anchor") else f"；对照：`{info['anchor']}`"),
        f"- 窗口：{summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；主计分档 {primary}",
        f"- 执行档：开仓 {summary['tier']['entry']:.4f} / 平仓 {summary['tier']['exit']:.4f} / 死区 {summary['tier']['deadband']:.2f}；DefiLlama 滞后 {summary['defillama_lag']} 天",
        f"- 六时点（{primary}，各相位跨组中位净夏普再取中位 / 最小）：中位 {six['median']:.4f}、最差时点 {six['min']:.4f}", "",
        f"| 集成组 | 净夏普 UTC 00（{primary}） | 年化收益 | 日线最大回撤 | 年化单边换手 | 净夏普（0.15%） | 相位下限 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, block in summary["groups"].items():
        level, stress = block["levels"][primary], block["levels"].get(P30_STRESS)
        phase_low = min((float(item["metrics"]["sharpe"]) for item in block["phases"].values()), default=None)
        lines.append(
            f"| {group} | {level['metrics']['sharpe']:.4f} | {level['metrics']['ann_return']:.2%} | {level['metrics']['max_drawdown']:.2%} | "
            f"{level.get('turnover_annual', float('nan')):.1f}× | {'—' if stress is None else format(stress['metrics']['sharpe'], '.4f')} | "
            f"{'—' if phase_low is None else format(phase_low, '.4f')} |"
        )
    if summary.get("execution_watch"):
        lines += ["", "- 成交之后的全账户事后敞口观测（`execution_watch`）只观测、不补成交；逐组统计见 `summary.json`。"]
    lines += ["", "- 每格只跑一次、零调参；本文件只描述，判定见本轨的 `trigger.json` 与横向对比报告。", ""]
    return "\n".join(lines)


def _p30_cell_from_summary(summary: Mapping[str, Any]) -> Cell30:
    """落盘汇总里登记的格定义（快照 / 复现用；与 :func:`p30_run_cell` 写进汇总的键一一对应）。"""
    info, switches = summary["phase30"], summary["path_switch"]
    return Cell30(
        id=str(summary["cell"]), track=str(info["track"]), prediction_run=str(summary["prediction_run"]), family=str(info["family"]),
        anchor=info.get("anchor"), resize_fraction=switches.get("resize_fraction"), resize_reduce_fraction=switches.get("resize_reduce_fraction"),
        open_fraction=switches.get("open_fraction"), mode=str(summary.get("mode") or REGIME_OFF), defillama_lag=int(summary["defillama_lag"]),
        params_config=str(summary["rules_source"]),
    )


def p30_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / str(summary["rules_source"])).read_text(encoding="utf-8"))
    info = summary["phase30"]
    resolved = yaml.safe_load(ai.snapshot(cfg, p30_params(root, _p30_cell_from_summary(summary))))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "kind", "path", "mode", "defillama_lag", "stride", "prediction_run", "hold_hours", "signal_mode", "pred_ema_halflife_days", "capital", "min_notional", "primary_tag")}
    head["path_switch"], head["phase30"] = summary["path_switch"], {key: value for key, value in info.items() if key != "rules_source_check"}
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p30_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 30 格落盘（与阶段二十二 ~ 二十九同一状态机）；已落盘的格拒绝覆写。"""
    track = str(summary["phase30"]["track"])
    return p27_write_cell(root, summary, details, snapshot, runs_dir=P30_RUNS_DIR[track], detail_dir=P30_DETAIL_DIR[track], markdown=p30_cell_markdown)


def p30_land_cell(root: Path, matrix: Mapping[str, Any], cell: Cell30, worlds: P25Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 30 格并落盘（已落盘的格拒绝覆盖）。"""
    log(f"[{cell.id}] 预测集 {cell.prediction_run}；{p30_exec_switches(cell)}；Regime {cell.mode}")
    summary, details = p30_run_cell(root, matrix, cell, worlds, log=log)
    return p30_write_cell(worlds.out_root, summary, details, p30_cell_snapshot(root, summary))


def p30_summary_path(root: Path, cell: Cell30) -> Path:
    return root / P30_RUNS_DIR[cell.track] / cell.id / "summary.json"


def p30_load_summary(root: Path, cell: Cell30) -> dict[str, Any]:
    path = p30_summary_path(root, cell)
    if not path.exists():
        raise FileNotFoundError(f"{cell.id} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p30_load_run(root: Path, name: str) -> dict[str, Any]:
    """一场入库的 AI 线运行（训练场 / 融合运行）的汇总。"""
    path = root / "reports/indep_ai" / name / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{name} 尚未落盘（{path.as_posix()}）")
    return json.loads(path.read_text(encoding="utf-8"))


def p30_write_trigger(root: Path, track: str, trigger: Mapping[str, Any]) -> Path:
    """触发判定落盘（JSON + Markdown；只写一次，已存在即拒绝覆写）。"""
    path = root / P30_OUT_DIR[track] / P30_TRIGGER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} 已经存在：触发判定只写一次")
    _write_atomic(path, json.dumps(trigger, ensure_ascii=False, indent=1, default=_jsonable) + "\n")
    _write_atomic(path.with_suffix(".md"), trigger["markdown"])
    return path


def p30_candidate_facts(summary: Mapping[str, Any], windows: Mapping[str, Sequence[str]], tag: str = P30_PRIMARY) -> dict[str, Any]:
    """一个候选（格或运行）在门禁里用到的全部读数：UTC 00 两个成本档的跨组中位净夏普、六时点中位 / 最差时点、老化三桶与落差、五大反转窗口与
    之和、回撤 / 换手 / 极差的中位数（口径 K30-1 / K30-2）。只读。"""
    try:
        stress = p25_median_sharpe(summary, P30_STRESS)
    except KeyError:  # 只有主计分档的受限格没有 0.15% 档
        stress = None
    return {
        "utc00_08": p25_median_sharpe(summary, tag), "utc00_15": stress,
        "six_phase_median": p30_six_phase(summary, tag)["median"], "six_phase_min": p30_six_phase(summary, tag)["min"],
        "six_phase_per_phase": p30_six_phase(summary, tag)["per_phase"], "m123": p30_m123(summary, tag),
        "reversal": p30_reversal(summary, windows, tag), "reversal_sum": p30_reversal(summary, windows, tag)["sum"]["median"],
        "mdd": p25_median_mdd(summary, tag), "ann_turnover": p25_turnover(summary, tag), "seed_range": p25_seed_range(summary, tag),
    }


def _p30_mark(ok: bool | None) -> str:
    return "✗" if ok is False else "✓" if ok else "缺证"


def _p30_table(header: Sequence[str], rows: Sequence[Sequence[str]], *, align: str | None = None) -> list[str]:
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(align or ([":---"] + ["---:"] * (len(header) - 1))) + " |", *(
        "| " + " | ".join(row) + " |" for row in rows
    )]


def p30_exec_decide(candidates: dict[str, dict[str, Any]], anchors: dict[str, dict[str, Any]], gate: Mapping[str, Any], order: Sequence[str]) -> dict[str, Any]:
    """``K_EXEC30`` 的机械判定（纯函数；规格书 3.2 节）：24H 格对照 ``p23_blend_best_regime_d``、MH 格对照 ``p28_mh_24_168_7030``。每格三条：
    ① 五大反转窗口累计收益之和严格高于对照 且 全期日线最大回撤不深于对照 ``max_drawdown_worse_tol``；② 「UTC 00 0.08% ≥ 对照」或
    「全 6 时点中位 ≥ 对照 + 0.03 且 UTC 00 退步 ≤ 0.02」；③ 0.15% 档 ≥ 对照 − 0.01、换手 ≤ ``max_turnover``、种子组极差 ≤ ``max_seed_range``。
    ``Exec_best`` = 过线的 24H 组格里六时点中位最高者（同分取登记顺序靠前）；``K_EXEC30_24h_passed`` = 有 24H 格过线。"""
    out: dict[str, dict[str, Any]] = {}
    for name in order:
        item, anchor = candidates[name], anchors[candidates[name]["anchor"]]
        reversal = item["reversal_sum"] > anchor["reversal_sum"]
        checks = {
            "reversal_sum_better": bool(reversal),
            "mdd_not_deeper": bool(item["mdd"] >= anchor["mdd"] - float(gate["max_drawdown_worse_tol"])),
            "utc00_not_worse": bool(item["utc00_08"] >= anchor["utc00_08"]),
            "six_phase_gain": bool(item["six_phase_median"] >= anchor["six_phase_median"] + 0.03 and item["utc00_08"] >= anchor["utc00_08"] - 0.02),
            "stress_15": bool(item["utc00_15"] >= anchor["utc00_15"] + float(gate["stress_15_tol"])),
            "turnover": bool(item["ann_turnover"] <= float(gate["max_turnover"])),
            "seed_range": bool(item["seed_range"] <= float(gate["max_seed_range"])),
        }
        checks["physical"] = checks["reversal_sum_better"] and checks["mdd_not_deeper"]
        checks["sharpe_rule"] = checks["utc00_not_worse"] or checks["six_phase_gain"]
        passed = checks["physical"] and checks["sharpe_rule"] and checks["stress_15"] and checks["turnover"] and checks["seed_range"]
        out[name] = {**item, "checks": checks, "passed": bool(passed)}
    passing_24h = [name for name in order if out[name]["passed"] and candidates[name]["family"] == "24h"]
    best = max(passing_24h, key=lambda name: (candidates[name]["six_phase_median"], -order.index(name))) if passing_24h else None
    passing_mh = [name for name in order if out[name]["passed"] and candidates[name]["family"] == "mh"]
    return {
        "candidates": out, "n_passed": sum(item["passed"] for item in out.values()), "K_EXEC30_24h_passed": best is not None,
        "Exec_best": None if best is None else {"cell": best, "family": "24h", "six_phase_median": candidates[best]["six_phase_median"]},
        "MH_passed": passing_mh,
    }


def p30_adapt_decide(candidates: dict[str, dict[str, Any]], anchor: dict[str, Any], gate: Mapping[str, Any], order: Sequence[str]) -> dict[str, Any]:
    """``K_ADAPT30`` 的机械判定（纯函数；规格书 4.3 节，对照 ``p23_blend_best_regime_d``）：① M3 夏普相对对照提升 ≥ ``m3_gain_min`` 或
    M1 − M3 老化落差收窄 ≥ ``or_aging_gap_reduction_min``，且五大反转窗口之和严格高于对照；② 六时点中位 > ``six_phase_median_gt`` 且最差时点
    ≥ ``six_phase_min_ge``；③ UTC 00 0.08% ≥ ``utc00_08_ge``、0.15% ≥ ``utc00_15_ge``、换手 ≤ ``max_turnover``、极差 ≤ ``max_seed_range``、
    ``|ρ|`` vs ``p23_ref_t3_dev`` ≤ ``max_abs_rho_t3``（缺证不算通过）。``Adapt_best`` = 过线格里 UTC 00 0.08% 最高者（同分取登记顺序靠前）。"""
    out: dict[str, dict[str, Any]] = {}
    for name in order:
        item = candidates[name]
        gain = item["m123"]["M3"] - anchor["m123"]["M3"]
        reduction = (anchor["m123"]["gap"] - item["m123"]["gap"]) / anchor["m123"]["gap"] if anchor["m123"]["gap"] > 0 else float("-inf")
        checks = {
            "m3_gain": bool(gain >= float(gate["m3_gain_min"])), "aging_gap_reduction": bool(reduction >= float(gate["or_aging_gap_reduction_min"])),
            "reversal_sum_better": bool(item["reversal_sum"] > anchor["reversal_sum"]),
            "six_phase_median": bool(item["six_phase_median"] > float(gate["six_phase_median_gt"])),
            "six_phase_min": bool(item["six_phase_min"] >= float(gate["six_phase_min_ge"])),
            "utc00_08": bool(item["utc00_08"] >= float(gate["utc00_08_ge"])), "utc00_15": bool(item["utc00_15"] >= float(gate["utc00_15_ge"])),
            "turnover": bool(item["ann_turnover"] <= float(gate["max_turnover"])), "seed_range": bool(item["seed_range"] <= float(gate["max_seed_range"])),
            "abs_corr_vs_t3": None if item["abs_corr_vs_t3"] is None else bool(item["abs_corr_vs_t3"] <= float(gate["max_abs_rho_t3"])),
        }
        checks["physical"] = (checks["m3_gain"] or checks["aging_gap_reduction"]) and checks["reversal_sum_better"]
        checks["robust"] = checks["six_phase_median"] and checks["six_phase_min"]
        passed = all(value is True for key, value in checks.items() if key not in ("m3_gain", "aging_gap_reduction")) and (
            checks["m3_gain"] or checks["aging_gap_reduction"]
        )
        out[name] = {**item, "m3_gain": gain, "aging_gap_reduction": reduction, "checks": checks, "passed": bool(passed)}
    passing = [name for name in order if out[name]["passed"]]
    best = max(passing, key=lambda name: (candidates[name]["utc00_08"], -order.index(name))) if passing else None
    return {
        "candidates": out, "n_passed": len(passing), "K_ADAPT30_passed": best is not None,
        "Adapt_best": None if best is None else {"cell": best, "utc00_08": candidates[best]["utc00_08"]},
    }


def p30_film_decide(
    single: dict[str, Any], single_anchor: dict[str, Any], candidates: dict[str, dict[str, Any]], gate: Mapping[str, Any], order: Sequence[str],
) -> dict[str, Any]:
    """``K_FILM30`` 的机械判定（纯函数；规格书 5.2 节）：① 单模 ``p30_mlp_film_ctx`` 的六时点中位严格高于 ``p23_mlp_base_v2`` 或五大反转窗口之和
    严格优于它；② 任一融合格（``reg_d`` / ``d_only``）UTC 00 0.08% ≥ ``cell_utc00_08_ge`` 且六时点中位 ≥ ``cell_six_ph_med_ge``、0.15% ≥
    ``cell_utc00_15_ge``、换手 ≤ ``max_turnover``、极差 ≤ ``max_seed_range``、``|ρ|`` vs T3 ≤ ``max_abs_rho_t3``（缺证不算通过）。
    ``Film_best`` = 过线格里 UTC 00 0.08% 最高者（同分取登记顺序靠前）。"""
    single_checks = {
        "six_phase_median": bool(single["six_phase_median"] > single_anchor["six_phase_median"]),
        "reversal_sum_better": bool(single["reversal_sum"] > single_anchor["reversal_sum"]),
    }
    out: dict[str, dict[str, Any]] = {}
    for name in order:
        item = candidates[name]
        checks = {
            "utc00_08": bool(item["utc00_08"] >= float(gate["cell_utc00_08_ge"])), "six_phase_median": bool(item["six_phase_median"] >= float(gate["cell_six_ph_med_ge"])),
            "utc00_15": bool(item["utc00_15"] >= float(gate["cell_utc00_15_ge"])), "turnover": bool(item["ann_turnover"] <= float(gate["max_turnover"])),
            "seed_range": bool(item["seed_range"] <= float(gate["max_seed_range"])),
            "abs_corr_vs_t3": None if item["abs_corr_vs_t3"] is None else bool(item["abs_corr_vs_t3"] <= float(gate["max_abs_rho_t3"])),
        }
        out[name] = {**item, "checks": checks, "passed": bool(all(value is True for value in checks.values()))}
    passing = [name for name in order if out[name]["passed"]]
    best = max(passing, key=lambda name: (candidates[name]["utc00_08"], -order.index(name))) if passing else None
    single_ok = single_checks["six_phase_median"] or single_checks["reversal_sum_better"]
    keys = ("utc00_08", "utc00_15", "six_phase_median", "six_phase_min", "m123", "reversal", "reversal_sum", "ann_turnover", "seed_range")
    return {
        "single": {**{key: single[key] for key in keys}, "checks": single_checks, "passed": bool(single_ok)},
        "single_anchor": {key: single_anchor[key] for key in ("utc00_08", "six_phase_median", "m123", "reversal", "reversal_sum")},
        "candidates": out, "n_passed": len(passing), "K_FILM30_passed": bool(single_ok and best is not None),
        "Film_best": None if best is None else {"cell": best, "utc00_08": candidates[best]["utc00_08"]},
    }


def _p30_anchor_facts(root: Path, names: Sequence[str], windows: Mapping[str, Sequence[str]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        path = root / P30_ANCHOR_FOLDER[name] / name / "summary.json"
        if not path.exists():
            raise FileNotFoundError(f"对照 {name} 尚未落盘（{path.as_posix()}）")
        out[name] = p30_candidate_facts(json.loads(path.read_text(encoding="utf-8")), windows)
    return out


def p30_exec_trigger(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """``K_EXEC30``：Track 1 四格全部落盘之后的触发判定（只读；阈值取自矩阵 ``gate_K_EXEC30``，对照格的读数全部来自入库汇总、不重跑）。"""
    section = matrix["track1_debt5_asymmetric_exec"]
    windows = section.get("reversal_windows") or matrix["physical_diagnostics"]["reversal_windows"]
    cells = p30_exec_cells(matrix)
    missing = [cell.id for cell in cells if not p30_summary_path(root, cell).exists()]
    if missing:
        raise FileNotFoundError(f"Track 1 的格还没有全部落盘（缺 {len(missing)} 个：{', '.join(missing)}）")
    anchors = _p30_anchor_facts(root, sorted({cell.anchor for cell in cells if cell.anchor}), windows)
    candidates = {
        cell.id: {**p30_candidate_facts(p30_load_summary(root, cell), windows), "family": cell.family, "anchor": cell.anchor, "exec_switches": p30_exec_switches(cell)}
        for cell in cells
    }
    decision = p30_exec_decide(candidates, anchors, section["gate_K_EXEC30"], [cell.id for cell in cells])
    trigger = {
        "stage": P30_STAGE, "track": "exec", "gate": "K_EXEC30", "primary_tag": P30_PRIMARY, "stress_tag": P30_STRESS,
        "thresholds": section["gate_K_EXEC30"], "reversal_windows": {name: list(pair) for name, pair in windows.items()}, "anchors": anchors,
        **decision, "n_candidates": len(candidates),
        "rule": "三条同时满足才过线：① 五大反转窗口累计净收益之和严格高于对照 且 全期日线最大回撤不深于对照 + max_drawdown_worse_tol；"
                "② UTC 00 0.08% 档净夏普 ≥ 对照，或 全 6 时点中位 ≥ 对照 + 0.03 且 UTC 00 退步 ≤ 0.02；③ 0.15% 档 ≥ 对照 − 0.01、年化单边换手 ≤ 60.0×、"
                "种子组极差 ≤ 0.25。Exec_best = 过线的 24H 组格里全 6 时点中位最高者；K_EXEC30_24h_passed 只看 24H 组（MH 组过线只记录、不触发 Track 4）",
        "conventions": {"six_phase": "各相位跨集成组中位净夏普 → 六个数的中位 / 最小（口径 K30-1）", "reversal": "两端含的窗口内日收益复合 − 1，跨组中位；五窗算术和（口径 K30-2）",
                        "mdd": "三个集成组日线最大回撤的中位数（负数）", "seed_range": "三个集成组 0.08% 档净夏普 max − min"},
    }
    trigger["markdown"] = p30_exec_trigger_markdown(trigger)
    return trigger


def _p30_cells_mark(trigger: Mapping[str, Any], keys: Sequence[str], cols: Sequence[str], cell_of) -> list[str]:
    """候选格表：``keys`` 是每个数据列在 ``cell_of`` 里的键（与 ``cols[1:-1]`` 一一对应）。"""
    if len(keys) != len(cols) - 2:
        raise ValueError("触发判定表的列名与取值键个数不一致")
    rows = []
    for name, item in trigger["candidates"].items():
        rows.append([f"`{name}`", *[cell_of(name, item, key) for key in keys], "过线" if item["passed"] else "不过线"])
    return _p30_table(cols, rows)


def p30_exec_trigger_markdown(trigger: Mapping[str, Any]) -> str:
    cand, anc = trigger["candidates"], trigger["anchors"]
    cell = lambda name, item, key: {  # noqa: E731
        "family": item["family"], "anchor": f"`{item['anchor']}`", "utc00": f"{item['utc00_08']:.4f} / {anc[item['anchor']]['utc00_08']:.4f}",
        "six": f"{item['six_phase_median']:.4f} / {anc[item['anchor']]['six_phase_median']:.4f}",
        "rev": f"{item['reversal_sum']:+.4f} / {anc[item['anchor']]['reversal_sum']:+.4f}", "mdd": f"{item['mdd']:.2%} / {anc[item['anchor']]['mdd']:.2%}",
        "s15": f"{item['utc00_15']:.4f} / {anc[item['anchor']]['utc00_15']:.4f}", "turn": f"{item['ann_turnover']:.1f}×", "range": f"{item['seed_range']:.3f}",
        "c1": _p30_mark(item["checks"]["physical"]), "c2": _p30_mark(item["checks"]["sharpe_rule"]), "c3": _p30_mark(
            item["checks"]["stress_15"] and item["checks"]["turnover"] and item["checks"]["seed_range"]),
    }[key]
    cols = ("格", "族", "对照", "UTC 00 净夏普 0.08%（格 / 对照）", "六时点中位（格 / 对照）", "五窗之和（格 / 对照）", "日线最大回撤（格 / 对照）",
            "0.15% 档（格 / 对照）", "换手", "极差", "① 物理", "② 时点", "③ 底线", "结论")
    best = trigger["Exec_best"]
    lines = [
        "# 阶段三十 Track 1 · `K_EXEC30` 触发判定", "",
        f"- 过线：{trigger['n_passed']} / {trigger['n_candidates']}；`K_EXEC30_24h_passed` = {trigger['K_EXEC30_24h_passed']}；"
        f"`Exec_best` = {(best or {}).get('cell') or '无'}" + (f"；仅 MH 组过线：{', '.join(trigger['MH_passed'])}" if trigger["MH_passed"] and best is None else ""),
        f"- 判定规则：{trigger['rule']}", "",
        *_p30_cells_mark(trigger, ("family", "anchor", "utc00", "six", "rev", "mdd", "s15", "turn", "range", "c1", "c2", "c3"), cols, cell), "",
        "## 五大历史反转窗口的累计净收益（跨集成组中位；两端含）", "",
        *_p30_table(
            ("对象", *P30_REVERSAL_LABELS, "五窗之和"),
            [(f"`{name}`", *[f"{item['reversal']['windows'][label]['median']:+.2%}" for label in P30_REVERSAL_LABELS], f"{item['reversal_sum']:+.2%}")
             for name, item in {**anc, **cand}.items()], align=[":---"] + ["---:"] * 6,
        ), "",
        "## 季度内老化（三组均值日收益的年化夏普；口径 K30-1）", "",
        *_p30_table(
            ("对象", "M1", "M2", "M3", "M1 − M3"),
            [(f"`{name}`", *[f"{item['m123'][key]:.4f}" for key in ("M1", "M2", "M3")], f"{item['m123']['gap']:.4f}") for name, item in {**anc, **cand}.items()],
        ), "",
        "- 只读、机械判定；过线只触发 Track 4 的条件运行 `p30_q4_exec`（仅 24H 组）与 `p30_adapt_exec_reg_d`，不构成提名或晋级。", "",
    ]
    return "\n".join(lines)


def p30_adapt_trigger(root: Path, matrix: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None, t3_evidence: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``K_ADAPT30``：Track 2B 的格（``p30_adapt_reg_d`` 恒有；``p30_adapt_exec_reg_d`` 落盘时才参与）全部落盘之后的触发判定（只读）。"""
    section = matrix["track2_debt4_adaptation"]
    gate, windows = section["gate_K_ADAPT30"], matrix["physical_diagnostics"]["reversal_windows"]
    cells = [cell for cell in p30_adapt_cells(matrix, exec_best=p30_exec_best_of(root, matrix)) if p30_summary_path(root, cell).exists()]
    if not cells or not any(cell.id == "p30_adapt_reg_d" for cell in cells):
        raise FileNotFoundError("Track 2B 的 p30_adapt_reg_d 尚未落盘")
    anchor_name = str(gate["anchor"])
    anchors = _p30_anchor_facts(root, [anchor_name], windows)
    candidates = {}
    for cell in cells:
        summary = p30_load_summary(root, cell)
        corr, overlap = p28_abs_corr_vs_t3(summary, P30_PRIMARY, t3_daily)
        candidates[cell.id] = {**p30_candidate_facts(summary, windows), "abs_corr_vs_t3": corr, "t3_overlap_days": overlap, "exec_switches": p30_exec_switches(cell)}
    decision = p30_adapt_decide(candidates, anchors[anchor_name], gate, [cell.id for cell in cells])
    trigger = {
        "stage": P30_STAGE, "track": "adapt", "gate": "K_ADAPT30", "primary_tag": P30_PRIMARY, "stress_tag": P30_STRESS, "thresholds": gate,
        "anchor_name": anchor_name, "anchor": anchors[anchor_name], "reversal_windows": {name: list(pair) for name, pair in windows.items()},
        "t3_reference": {"run": P28_T3_RULE_RUN, "status": None if t3_daily is not None else "missing", "evidence": dict(t3_evidence or {})},
        **decision, "n_candidates": len(candidates),
        "rule": "三条同时满足才过线：① 季末 M3 夏普相对对照提升 ≥ 0.15（或 M1 − M3 老化落差收窄 ≥ 25%）且五大反转窗口之和严格高于对照；"
                "② 全 6 时点中位 > 1.176 且最差时点 ≥ 0.95；③ UTC 00 0.08% ≥ 1.644、0.15% ≥ 1.46、换手 ≤ 65.0×、极差 ≤ 0.25、|ρ| vs p23_ref_t3_dev ≤ 0.15（缺证不算通过）。"
                "Adapt_best = 过线格里 UTC 00 0.08% 档净夏普最高者",
        "conventions": {"six_phase": "各相位跨集成组中位净夏普 → 六个数的中位 / 最小（口径 K30-1）", "m123": "三组均值日收益在自然月桶上的年化夏普；落差 = M1 − M3",
                        "reversal": "两端含的窗口内日收益复合 − 1，跨组中位；五窗算术和（口径 K30-2）", "abs_corr_vs_t3": "同代号集成组日收益 Pearson 相关的绝对值，跨组中位"},
    }
    trigger["markdown"] = p30_adapt_trigger_markdown(trigger)
    return trigger


def p30_exec_best_of(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any] | None:
    """K_EXEC30 的 24H 过线格的执行开关（``p30_adapt_exec_reg_d`` 与 Track 4 的 ``p30_q4_exec`` 据它登记）；触发判定未落盘或 24H 组没过线时 None。"""
    path = root / P30_OUT_DIR["exec"] / P30_TRIGGER_FILE
    if not path.exists():
        return None
    best = json.loads(path.read_text(encoding="utf-8")).get("Exec_best")
    if not best:
        return None
    cell = p30_find_cell(matrix, best["cell"])
    return {"cell": cell.id, "open_fraction": cell.open_fraction, "resize_reduce_fraction": cell.resize_reduce_fraction}


P30_STAGE2A_MODES: tuple[str, ...] = ("m63_eq", "q21_hl540", "m63_hl540")  # Stage 2A 三场的 Adapt_mode 代号（登记顺序）


def p30_stage2a_decide(medians: Mapping[str, float], tie_tol: float) -> dict[str, Any]:
    """Stage 2A 的机械选型（纯函数；规格书 4.3 节 / 口径 K30-8）：按全 6 UTC 时点中位净夏普（0.08% 档、三组中位）取最高者为 ``Adapt_mode``；
    若 ``m63_eq`` 与 ``m63_hl540`` 的差值 < ``tie_tol`` 且两者都不劣于 ``q21_hl540``，优先取更简洁 ``m63_eq``（规则分支记 ``tie_prefer_m63_eq``）。
    平局（恰相等）取登记顺序靠前的一场。"""
    missing = [mode for mode in P30_STAGE2A_MODES if mode not in medians]
    if missing:
        raise ValueError(f"Stage 2A 选型缺场：{', '.join(missing)}")
    order = list(P30_STAGE2A_MODES)
    best = max(order, key=lambda mode: (float(medians[mode]), -order.index(mode)))
    branch = "highest_six_phase_median"
    a, b, c = (float(medians[mode]) for mode in P30_STAGE2A_MODES)
    if abs(a - c) < float(tie_tol) and a >= b and c >= b and best != "m63_eq":  # 并列带内不看谁略高：两者都不劣于 q21 就取更简洁的
        best, branch = "m63_eq", "tie_prefer_m63_eq"
    return {"Adapt_mode": best, "rule_branch": branch, "six_phase_median": {mode: float(medians[mode]) for mode in order}, "tie_tol": float(tie_tol)}


def p30_stage2a_select(root: Path, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """Stage 2A 选型记录（只读入库汇总；三场任何一场未落盘即拒绝）：每场的六时点中位（口径 K30-1）与门禁用到的全部读数，另记选型结果。"""
    section = matrix["track2_debt4_adaptation"]
    rule, windows = section["stage2b_selection_rule"], matrix["physical_diagnostics"]["reversal_windows"]
    runs = {f"p30_lgbm_{mode}": mode for mode in P30_STAGE2A_MODES}
    facts = {name: p30_candidate_facts(p30_load_run(root, name), windows) for name in runs}
    decision = p30_stage2a_decide({runs[name]: facts[name]["six_phase_median"] for name in runs}, rule["tie_tol_m63_eq_prefer"])
    return {
        "stage": P30_STAGE, "track": "2a", "metric": rule["metric"], "primary_tag": P30_PRIMARY, "runs": {name: {"mode": runs[name], **facts[name]} for name in runs},
        **decision, "rule": "按 metric 取最高者为 Adapt_mode；若 m63_eq 与 m63_hl540 的差值 < tie_tol 且两者都不劣于 q21_hl540，优先取更简洁的 m63_eq；平局取登记顺序靠前",
    }


def p30_adapt_trigger_markdown(trigger: Mapping[str, Any]) -> str:
    anc = trigger["anchor"]
    cell = lambda name, item, key: {  # noqa: E731
        "utc00": f"{item['utc00_08']:.4f}", "six": f"{item['six_phase_median']:.4f} / {item['six_phase_min']:.4f}", "m3": f"{item['m123']['M3']:.4f}（{item['m3_gain']:+.4f}）",
        "gap": f"{item['m123']['gap']:.4f}（收窄 {item['aging_gap_reduction']:+.1%}）", "rev": f"{item['reversal_sum']:+.4f}", "s15": f"{item['utc00_15']:.4f}",
        "turn": f"{item['ann_turnover']:.1f}×", "range": f"{item['seed_range']:.3f}", "rho": "缺证" if item["abs_corr_vs_t3"] is None else f"{item['abs_corr_vs_t3']:.3f}",
        "c1": _p30_mark(item["checks"]["physical"]), "c2": _p30_mark(item["checks"]["robust"]),
        "c3": _p30_mark(all(item["checks"][key] for key in ("utc00_08", "utc00_15", "turnover", "seed_range")) and item["checks"]["abs_corr_vs_t3"]),
    }[key]
    cols = ("格", "UTC 00 净夏普 0.08%", "六时点中位 / 最差时点", "M3（对对照的提升）", "M1 − M3（收窄）", "五窗之和", "0.15% 档", "换手", "极差", "abs ρ vs T3", "① 物理", "② 稳健", "③ 底线", "结论")
    best = trigger["Adapt_best"]
    lines = [
        "# 阶段三十 Track 2B · `K_ADAPT30` 触发判定", "",
        f"- 过线：{trigger['n_passed']} / {trigger['n_candidates']}；`K_ADAPT30_passed` = {trigger['K_ADAPT30_passed']}；`Adapt_best` = {(best or {}).get('cell') or '无'}",
        f"- 对照 `{trigger['anchor_name']}`：UTC 00 0.08% {anc['utc00_08']:.4f}、六时点中位 {anc['six_phase_median']:.4f} / 最差 {anc['six_phase_min']:.4f}、"
        f"M1 / M2 / M3 {anc['m123']['M1']:.4f} / {anc['m123']['M2']:.4f} / {anc['m123']['M3']:.4f}（落差 {anc['m123']['gap']:.4f}）、五窗之和 {anc['reversal_sum']:+.4f}",
        f"- 判定规则：{trigger['rule']}", "",
        *_p30_cells_mark(trigger, ("utc00", "six", "m3", "gap", "rev", "s15", "turn", "range", "rho", "c1", "c2", "c3"), cols, cell), "",
        f"- T3 参照 `{P28_T3_RULE_RUN}`：{'可判定' if trigger['t3_reference']['status'] is None else '缺证'}；缺证时 ③ 不算通过。", "",
        "## 五大历史反转窗口的累计净收益（跨集成组中位；两端含）", "",
        *_p30_table(
            ("对象", *P30_REVERSAL_LABELS, "五窗之和"),
            [(name, *[f"{item['reversal']['windows'][label]['median']:+.2%}" for label in P30_REVERSAL_LABELS], f"{item['reversal_sum']:+.2%}")
             for name, item in {f"对照 `{trigger['anchor_name']}`": anc, **{f"`{k}`": v for k, v in trigger['candidates'].items()}}.items()],
        ), "",
        "- 只读、机械判定；过线只触发 Track 4 的条件运行 `p30_q4_adapt`，不构成提名或晋级。", "",
    ]
    return "\n".join(lines)


def p30_film_trigger(root: Path, matrix: Mapping[str, Any], t3_daily: tuple[list[str], list[float]] | None, t3_evidence: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``K_FILM30``：``p30_mlp_film_ctx`` 与两个融合格全部落盘之后的触发判定（只读；单模对照 ``p23_mlp_base_v2``）。"""
    section = matrix["track3_debt12_film_ctx"]
    gate, windows = section["gate_K_FILM30"], matrix["physical_diagnostics"]["reversal_windows"]
    cells = p30_film_cells(matrix)
    missing = [cell.id for cell in cells if not p30_summary_path(root, cell).exists()]
    if missing or not (root / "reports/indep_ai" / section["run"]["id"] / "summary.json").exists():
        raise FileNotFoundError(f"Track 3 的对象还没有全部落盘（缺格：{', '.join(missing) or '无'}；单模 {section['run']['id']}）")
    single = p30_candidate_facts(p30_load_run(root, section["run"]["id"]), windows)
    single_anchor = p30_candidate_facts(p30_load_run(root, str(matrix["incumbent_references"]["ai_single_legs_28d"]["mlp_21f"])), windows)
    candidates = {}
    for cell in cells:
        summary = p30_load_summary(root, cell)
        corr, overlap = p28_abs_corr_vs_t3(summary, P30_PRIMARY, t3_daily)
        candidates[cell.id] = {**p30_candidate_facts(summary, windows), "abs_corr_vs_t3": corr, "t3_overlap_days": overlap, "mode": cell.mode}
    decision = p30_film_decide(single, single_anchor, candidates, gate, [cell.id for cell in cells])
    trigger = {
        "stage": P30_STAGE, "track": "film", "gate": "K_FILM30", "primary_tag": P30_PRIMARY, "stress_tag": P30_STRESS, "thresholds": gate,
        "single_run": section["run"]["id"], "single_anchor_run": str(matrix["incumbent_references"]["ai_single_legs_28d"]["mlp_21f"]),
        "reversal_windows": {name: list(pair) for name, pair in windows.items()},
        "t3_reference": {"run": P28_T3_RULE_RUN, "status": None if t3_daily is not None else "missing", "evidence": dict(t3_evidence or {})},
        **decision, "n_candidates": len(candidates),
        "rule": "两条同时满足才过线：① 单模 p30_mlp_film_ctx 的全 6 时点中位严格高于 p23_mlp_base_v2 或五大反转窗口之和严格优于它；"
                "② 任一融合格 UTC 00 0.08% ≥ 1.644 且六时点中位 ≥ 1.20、0.15% ≥ 1.46、换手 ≤ 60.0×、极差 ≤ 0.25、|ρ| vs p23_ref_t3_dev ≤ 0.15（缺证不算通过）。"
                "Film_best = 过线格里 UTC 00 0.08% 档净夏普最高者",
        "conventions": {"six_phase": "各相位跨集成组中位净夏普 → 六个数的中位 / 最小（口径 K30-1）", "reversal": "两端含的窗口内日收益复合 − 1，跨组中位；五窗算术和（口径 K30-2）"},
    }
    trigger["markdown"] = p30_film_trigger_markdown(trigger)
    return trigger


def p30_film_trigger_markdown(trigger: Mapping[str, Any]) -> str:
    single, anchor = trigger["single"], trigger["single_anchor"]
    cell = lambda name, item, key: {  # noqa: E731
        "utc00": f"{item['utc00_08']:.4f}", "six": f"{item['six_phase_median']:.4f} / {item['six_phase_min']:.4f}", "rev": f"{item['reversal_sum']:+.4f}",
        "s15": f"{item['utc00_15']:.4f}", "turn": f"{item['ann_turnover']:.1f}×", "range": f"{item['seed_range']:.3f}",
        "rho": "缺证" if item["abs_corr_vs_t3"] is None else f"{item['abs_corr_vs_t3']:.3f}",
        "c2": _p30_mark(all(item["checks"][key] for key in ("utc00_08", "six_phase_median", "utc00_15", "turnover", "seed_range")) and item["checks"]["abs_corr_vs_t3"]),
    }[key]
    cols = ("融合格", "UTC 00 净夏普 0.08%", "六时点中位 / 最差时点", "五窗之和", "0.15% 档", "换手", "极差", "abs ρ vs T3", "② 融合达标", "结论")
    best = trigger["Film_best"]
    lines = [
        "# 阶段三十 Track 3 · `K_FILM30` 触发判定", "",
        f"- `K_FILM30_passed` = {trigger['K_FILM30_passed']}；① 单模纯净胜出 = {trigger['single']['passed']}（六时点中位严格高于对照 "
        f"{single['checks']['six_phase_median'] and '✓' or '✗'}、五窗之和严格优于对照 {single['checks']['reversal_sum_better'] and '✓' or '✗'}）；"
        f"过线的融合格 {trigger['n_passed']} / {trigger['n_candidates']}；`Film_best` = {(best or {}).get('cell') or '无'}",
        f"- 单模 `{trigger['single_run']}` 对 `{trigger['single_anchor_run']}`：UTC 00 0.08% {single['utc00_08']:.4f} / {anchor['utc00_08']:.4f}、"
        f"六时点中位 {single['six_phase_median']:.4f} / {anchor['six_phase_median']:.4f}、五窗之和 {single['reversal_sum']:+.4f} / {anchor['reversal_sum']:+.4f}",
        f"- 判定规则：{trigger['rule']}", "",
        *_p30_cells_mark(trigger, ("utc00", "six", "rev", "s15", "turn", "range", "rho", "c2"), cols, cell), "",
        "## 五大历史反转窗口的累计净收益（跨集成组中位；两端含）", "",
        *_p30_table(
            ("对象", *P30_REVERSAL_LABELS, "五窗之和"),
            [(f"`{trigger['single_anchor_run']}`（对照）", *[f"{anchor['reversal']['windows'][label]['median']:+.2%}" for label in P30_REVERSAL_LABELS], f"{anchor['reversal_sum']:+.2f}"),
             (f"`{trigger['single_run']}`", *[f"{single['reversal']['windows'][label]['median']:+.2%}" for label in P30_REVERSAL_LABELS], f"{single['reversal_sum']:+.2f}"),
             *[(f"`{name}`", *[f"{item['reversal']['windows'][label]['median']:+.2%}" for label in P30_REVERSAL_LABELS], f"{item['reversal_sum']:+.2%}")
               for name, item in trigger["candidates"].items()]],
        ), "",
        f"- T3 参照 `{P28_T3_RULE_RUN}`：{'可判定' if trigger['t3_reference']['status'] is None else '缺证'}；缺证时 ② 不算通过。", "",
        "- 只读、机械判定；过线只触发 Track 4 的条件运行 `p30_q4_film`，不构成提名或晋级。", "",
    ]
    return "\n".join(lines)


# ======================================================================================
# 阶段三十二：Track 1A 多批分时 × Regime / 部分调仓、Track 1B 因果暴跌防线、Track 2 / 3 的零重训派生格
# （docs/PHASE32_REGISTER.md 口径 K32-2 / K32-3 / K32-10；每格只跑一次，落盘 reports/indep_ai/phase32_<track>/runs/<cell>/）
# ======================================================================================
from . import blend as bld  # noqa: E402
from . import models_asym_ls as als  # noqa: E402

P32_MATRIX_PATH = "docs/phase32_matrix.yaml"
P32_STAGE = ai.STAGE_P32
P32_TRACK_DIRS: dict[str, str] = {"1a": "reports/indep_ai/phase32_tranche", "1b": "reports/indep_ai/phase32_selloff", "2": "reports/indep_ai/phase32_asym", "3": "reports/indep_ai/phase32_tcn"}
P32_TRACK_DETAILS: dict[str, str] = {"1a": "p32_tranche_cells", "1b": "p32_selloff_cells", "2": "p32_asym_cells", "3": "p32_tcn_cells"}
P32_PRIMARY = "0.0800%"
P32_RULES_CONFIG = "configs/indep_ai/p23_blend_base_v2_r1.yaml"  # BL_28_R1 的配置：全部格的交易规则来源（db03 + 统一 P0 执行基线）
P32_ASYM_RUN, P32_TCN_RUN = "p32_mlp_asym_ls", "p32_tcn_ca"
P32_ASYM_PREFIX = "p32_mlp_asym_"
P32_LGBM_RUN, P32_MLP_RUN, P32_BLEND_RUN, P32_MH_RUN = "p23_lgbm_base_v2", "p23_mlp_base_v2", "p23_blend_base_v2_r1", "p28_mh_24_168_7030"
P32_SOURCE_CONFIGS: dict[str, str] = {P32_MH_RUN: P28_MH_RULES_CONFIG}  # 预测来源的六段配置（缺省 configs/indep_ai/<运行名>.yaml）
P32_CONSTRAINED_GROUP = "g2"  # 小资金离散过滤器敏感性只在中位集成组上评估（规格书 3.1 Step 1A-2）
P32_A_EQUIVALENT_CELLS: tuple[str, ...] = ("p32_tranche6_regd", "p32_tranche3_regd")  # 只有这两个主格另跑 A 等价规则的六时点表（EW6 / EW3 对账的参照；退化核对格的参照就是 REGIME_D 自己，无 Regime / D 的对照格不问 EW）


@dataclass(frozen=True)
class Cell32:
    """阶段三十二的一个零重训格：``track`` 是 ``1a``（多批分时）/ ``1b``（暴跌防线）/ ``2``（多空解耦派生）/ ``3``（三家族融合）。

    ``prediction_run`` 是主侧预测来源（``outputs/<运行名>``）；``sides`` 是其余融合侧 ``(运行名, 权重)``（主侧权重 = 1 − Σ）；
    ``asym_mode`` 是主侧 ``p32_mlp_asym_ls`` 预测的零重训变换（dir / sqgate / unif_short，其余来源恒为 ``none``）。"""

    id: str
    track: str
    prediction_run: str
    alt: bool = False
    asym_mode: str = "none"
    sides: tuple[tuple[str, float], ...] = ()
    phase_budget: tuple[int, ...] | None = None
    regime_resize: bool = False
    regime: str = REGIME_OFF
    resize_fraction: float | None = None
    selloff: float | None = None
    capital: float | None = None
    min_notional: float | None = None
    groups: tuple[str, ...] = ()
    label: str = ""

    @property
    def constrained(self) -> bool:
        return self.min_notional is not None


@dataclass(frozen=True)
class _P32RegimeCell:  # 只给 P23Worlds.regime 读 mode / defillama_lag 两个属性
    mode: str
    defillama_lag: int = 1


def p32_load_matrix(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / P32_MATRIX_PATH).read_text(encoding="utf-8"))


def p32_source_config(run: str) -> str:
    return P32_SOURCE_CONFIGS.get(run, f"configs/indep_ai/{run}.yaml")


def p32_tranche_cells(matrix: Mapping[str, Any]) -> list[Cell32]:
    """Track 1A 的四个多批格（矩阵 ``track1a_multi_tranche_regime_resize.cells``）：退化核对 + 对照 + 两个主格。"""
    out: list[Cell32] = []
    for item in matrix["track1a_multi_tranche_regime_resize"]["cells"]:
        out.append(Cell32(
            str(item["id"]), "1a", P32_BLEND_RUN, phase_budget=None if item.get("phase_budget") is None else tuple(int(h) for h in item["phase_budget"]),
            regime=str(item.get("regime_scale_mode") or REGIME_OFF), resize_fraction=item.get("resize_fraction"),
            regime_resize=bool(item.get("phase_budget_allow_regime_resize", False)), label=str(item["kind"]),
        ))
    return out


def p32_tranche_small_cells(matrix: Mapping[str, Any]) -> list[Cell32]:
    """Track 1A 的小资金离散过滤器敏感性：矩阵 ``eval_cells`` × 资金档 × 最小名义（只评估中位集成组）。"""
    block = matrix["track1a_multi_tranche_regime_resize"]["small_capital_discrete_check"]
    base = {cell.id: cell for cell in p32_tranche_cells(matrix)}
    out: list[Cell32] = []
    for name in block["eval_cells"]:
        for capital in block["capitals_usd"]:
            for min_notional in block["min_notional_usd"]:
                out.append(dataclasses.replace(
                    base[str(name)], id=f"{name}_k{int(capital)}_u{int(min_notional)}", capital=float(capital), min_notional=float(min_notional),
                    groups=(P32_CONSTRAINED_GROUP,), label="small_capital",
                ))
    return out


def p32_selloff_cells(matrix: Mapping[str, Any]) -> list[Cell32]:
    """Track 1B 的四个暴跌防线格（矩阵 ``track1b_selloff_open_guard.cells``）。"""
    out: list[Cell32] = []
    for item in matrix["track1b_selloff_open_guard"]["cells"]:
        out.append(Cell32(
            str(item["id"]), "1b", str(item["prediction_run"]), regime=str(item.get("regime_scale_mode") or REGIME_OFF),
            resize_fraction=item.get("resize_fraction"), selloff=float(item["selloff_open_fraction"]), label=str(item.get("purpose") or ""),
        ))
    return out


def p32_asym_cells(matrix: Mapping[str, Any], *, alt: bool = False) -> list[Cell32]:
    """Track 2 的六个零重训格（矩阵 ``track2_mlp_asym_ls.derived_cells``）：三个单腿（A 路径、与 ``p23_mlp_base_v2`` 同规则）+ 三个
    ``50% LGBM + R0_DEF + D 0.50`` 融合（融合侧的 ``p32_mlp_asym_<mode>`` 是变换后的多空解耦预测，这里当主侧）。``alt`` 为真读 R2 检查点。"""
    out: list[Cell32] = []
    for item in matrix["track2_mlp_asym_ls"]["derived_cells"]:
        weights = item.get("weights")
        if weights is None:
            mode, sides = str(item["mode"]), ()
        else:
            asym_keys = [run for run in weights if str(run).startswith(P32_ASYM_PREFIX)]
            if len(asym_keys) != 1:
                raise ValueError(f"矩阵 Track 2 融合格 {item['id']} 必须恰有一个多空解耦侧")
            mode = asym_keys[0][len(P32_ASYM_PREFIX):]
            sides = tuple((str(run), float(weight)) for run, weight in weights.items() if str(run) not in asym_keys)
        out.append(Cell32(
            f"{item['id']}{'_r2' if alt else ''}", "2", P32_ASYM_RUN, alt=alt, asym_mode=mode, sides=sides,
            regime=str(item.get("regime_scale_mode") or REGIME_OFF), resize_fraction=item.get("resize_fraction"), label=str(item.get("role") or item["id"]),
        ))
    return out


def p32_tcn_cells(matrix: Mapping[str, Any], *, asym_best: str | None = None) -> list[Cell32]:
    """Track 3 的融合格（矩阵 ``track3_tcn_ca_3family.derived_blends``）：必跑三格 + 条件格 ``p32_blend3_asym_regd``——只在 ``asym_best``
    （K_ASYM32 standalone 过线的那一派生格的变换名：dir / sqgate / unif_short）给出时列出；条件格以变换后的多空解耦预测为主侧
    （等权 Z-score 融合与侧的次序无关），其余两侧各 1/3。"""
    out: list[Cell32] = []
    for item in matrix["track3_tcn_ca_3family"]["derived_blends"]:
        weights = {str(run): float(weight) for run, weight in item["weights"].items()}
        if "conditional_on" in item:
            if asym_best is None:
                continue
            primary, mode = P32_ASYM_RUN, asym_best
            weights = {run: weight for run, weight in weights.items() if not run.startswith(P32_ASYM_PREFIX)}
        else:
            primary, mode = P32_TCN_RUN, "none"
        sides = tuple(sorted((run, weight) for run, weight in weights.items() if run != primary))
        out.append(Cell32(
            str(item["id"]), "3", primary, asym_mode=mode, sides=sides, regime=str(item.get("regime_scale_mode") or REGIME_OFF),
            resize_fraction=item.get("resize_fraction"), label=str(item["id"]),
        ))
    return out


def p32_find_cell(cells: Sequence[Cell32], cell_id: str) -> Cell32:
    for cell in cells:
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在 Phase 32 的格清单里")


def p32_params(root: Path, cell: Cell32) -> ai.AiParams:
    """评估用的解析参数（规则来源配置；只换运行名）。"""
    cfg = yaml.safe_load((root / P32_RULES_CONFIG).read_text(encoding="utf-8"))
    return ai.load_params({**cfg, "run": {**cfg["run"], "name": cell.id}}, run_id=cell.id)


def p32_rules(root: Path, cell: Cell32) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：规则来源配置 + 路径开关（多批 / Regime / 部分调仓 / 暴跌防线）+ 资金档 + 统一 P0 执行基线（含 execution_watch）。"""
    rules = p32_params(root, cell).rules
    rules = dataclasses.replace(rules, regime_scale_mode=cell.regime, regime_defillama_lag=1, resize_fraction=cell.resize_fraction)
    if cell.phase_budget is not None:
        rules = dataclasses.replace(rules, phase_budget=cell.phase_budget, phase_budget_allow_regime_resize=bool(cell.regime_resize))
    if cell.selloff is not None:
        rules = dataclasses.replace(rules, selloff_open_fraction=float(cell.selloff), selloff_btc_7d_thresh=bt.SELLOFF_DEFAULT_THRESH)
    rules = dataclasses.replace(rules, execution_watch=True)
    if cell.constrained:
        rules = dataclasses.replace(rules, initial_equity=float(cell.capital), min_notional=float(cell.min_notional), reduce_exempt=True, min_notional_strict=False)
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    return rules


class P32Worlds(P23Worlds):
    """Phase 32 全部格共用的样本世界与预测 / 挤空概率 / Regime / 暴跌序列缓存（各来源的 data / universe / folds / window 四段与规则来源配置一致）。"""

    def __init__(self, root: Path, *, out_root: Path | None = None) -> None:
        super().__init__(root, smoke=False, out_root=out_root)
        self.source_params: dict[str, ai.AiParams] = {}
        self.group_cache: dict[tuple[str, bool], dict[str, dict[str, Any]]] = {}
        self.source_sha: dict[str, dict[str, str]] = {}
        self.squeeze: dict[tuple[str, bool], dict[str, dict[str, np.ndarray]]] = {}
        self.selloff: dict[str, np.ndarray] = {}

    def params_for(self, run: str) -> ai.AiParams:
        """预测来源的解析参数（六段核对用来源自己的配置，只换运行名）。"""
        if run not in self.source_params:
            cfg = yaml.safe_load((self.root / p32_source_config(run)).read_text(encoding="utf-8"))
            self.source_params[run] = ai.load_params({**cfg, "run": {**cfg["run"], "name": f"p32_{run}"}}, run_id=f"p32_{run}")
        return self.source_params[run]

    def members_for(self, run: str, *, alt: bool, world: ai.World) -> dict[str, dict[str, Any]]:
        key = (run, alt)
        if key not in self.group_cache:
            source = self.root / LOCAL_ROOT / run
            self.group_cache[key] = dg.load_groups(world, self.params_for(run), source, alt=alt)
            prefix = "predictions_alt_" if alt else "predictions_"
            self.source_sha[f"{source.as_posix()}{'^alt' if alt else ''}"] = {group: ai.sha256_file(source / f"{prefix}{group}.parquet") for group in self.group_cache[key]}
        return self.group_cache[key]

    def squeeze_probs(self, run: str, *, alt: bool, world: ai.World) -> dict[str, dict[str, np.ndarray]]:
        """``p32_mlp_asym_ls`` 的组级挤空概率 ``squeeze_probs[_alt]_<组>.parquet`` 与组级预测逐行对齐后的 ``{组: {"p_sq": [...], "fold": [...]}}``。

        落盘文件按 (折号, 时点, 合约) 升序、与样本表的币池成员顺序不同：与 :func:`ai.load_reused_groups` 读组级预测同一套做法——按
        (时点, 合约, 折号) 键对齐回成员行序，断言无缺失、无重复、行数相同、概率全部有限。"""
        key = (run, alt)
        if key not in self.squeeze:
            source = self.root / LOCAL_ROOT / run
            table = world.table
            out: dict[str, dict[str, np.ndarray]] = {}
            for group, member in self.members_for(run, alt=alt, world=world).items():
                frame = pl.read_parquet(source / f"squeeze_probs{'_alt' if alt else ''}_{group}.parquet", columns=["timestamp", "symbol", "fold", "p_sq"])
                rows = np.asarray(member["rows"])
                folds = np.asarray(member["fold_ids"], dtype=np.int32)
                keys = pl.DataFrame({
                    "timestamp": pl.Series([table.start + int(hour) * dt.timedelta(hours=1) for hour in table.hour_idx[rows]], dtype=pl.Datetime("ms", "UTC")),
                    "symbol": [table.symbols[j] for j in table.symbol_idx[rows]], "fold": folds, "_order": np.arange(rows.size, dtype=np.int64),
                })
                aligned = keys.join(frame, on=["timestamp", "symbol", "fold"], how="left").sort("_order")
                p_sq = aligned["p_sq"].to_numpy().astype(np.float64)
                if frame.height != rows.size or aligned.height != rows.size or aligned["p_sq"].null_count() or not np.isfinite(p_sq).all():
                    raise ValueError(f"{run} 的挤空概率 squeeze_probs_{group}.parquet 与组级预测没有逐行对齐（缺失、重复或非有限）")
                out[group] = {"p_sq": p_sq, "fold": folds}
            self.squeeze[key] = out
        return self.squeeze[key]

    def regime_of(self, mode: str, world: ai.World) -> Any:
        """这一格消费的 Regime 序列（``off`` 返回 None）；与 Phase 23 的格同一份缓存。"""
        return self.regime(_P32RegimeCell(mode), world)

    def selloff_returns(self, world: ai.World, btc_symbol: str) -> np.ndarray:
        if "seq" not in self.selloff:
            self.selloff["seq"] = bt.causal_btc_168h_returns(world.dense, btc_symbol)
        return self.selloff["seq"]


def p32_asym_constants(root: Path, run: str, group: str, *, alt: bool = False) -> dict[int, dict[str, float]]:
    """Track 2 零重训门控的逐折常数：该组 3 个种子的 ``τ_fit`` / ``c_fit``（都只用拟合段估计）取算术平均；``alt`` 为真读并行检查点（R2）的那一份。"""
    summary = json.loads((root / "reports" / "indep_ai" / run / "summary.json").read_text(encoding="utf-8"))
    folds = summary["runs"][group]["training"]["members"]
    seeds = sorted(folds)
    out: dict[int, dict[str, float]] = {}
    for k in range(len(folds[seeds[0]])):
        parts = [folds[seed][k]["asym_ls"]["r2" if alt else "r1"] for seed in seeds]
        if any(part is None for part in parts):
            raise ValueError(f"{run} 组 {group} 折 {k} 的{'并行检查点' if alt else '主检查点'}没有拟合段常数")
        out[k] = {"tau_fit": math.fsum(part["tau_fit"] for part in parts) / len(parts), "c_fit": math.fsum(part["c_fit"] for part in parts) / len(parts)}
    return out


def p32_asym_transform(pred: np.ndarray, p_sq: np.ndarray, fold_ids: np.ndarray, mode: str, consts: Mapping[int, Mapping[str, float]]) -> np.ndarray:
    """``dir`` = 原样；``sqgate`` = 空头挤空门控（只削弱空头、绝不翻正）；``unif_short`` = 空头统一乘 ``c_fit``。常数逐折、只用拟合段。"""
    out = np.array(pred, dtype=np.float64, copy=True)
    if mode == "dir":
        return out
    for k, values in consts.items():
        mask = np.asarray(fold_ids) == int(k)
        if not mask.any():
            continue
        if mode == "sqgate":
            out[mask] = als.sqgate(out[mask], p_sq[mask], values["tau_fit"], als.GATE_KAPPA)
        elif mode == "unif_short":
            out[mask] = als.unif_short(out[mask], values["c_fit"])
        else:
            raise ValueError(f"未登记的多空解耦变换 {mode!r}")
    return out


def p32_blend_n(hour_idx: np.ndarray, scores: Sequence[np.ndarray], weights: Sequence[float]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """固定权重的 n 路截面 Z-score 融合（两路时就是 :func:`src.indep_ai.blend.blend_group` 的算式，直接调它；等权 0.5 / 0.5 之外的权重两路同样按
    ``blend_group`` 的 0.5 / 0.5 算——阶段三十二登记的两路融合全部是等权）：每个决策时点在全部侧的共同有效成员上（至少
    :data:`bt.CS_ZSCORE_MIN_MEMBERS` 个、每一侧截面样本标准差都 > :data:`bt.CS_ZSCORE_STD_FLOOR`，否则该时点不发新信号）
    ``s = mean_k(σ_k) × Σ_k w_k z_k``。零权重搜索。"""
    scores = [np.asarray(s, dtype=np.float64) for s in scores]
    if len(scores) != len(weights) or not math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"融合的权重必须与侧数相同且和为 1，得到 {weights!r}")
    if len(scores) == 2:
        if abs(weights[0] - 0.5) > 1e-12:
            raise ValueError(f"两路融合只登记了等权 0.5 / 0.5，得到 {weights!r}")
        return bld.blend_group(hour_idx, scores[0], scores[1])
    kept: list[np.ndarray] = []
    blended: list[float] = []
    n_small = n_flat = 0
    blocks = bld._blocks(hour_idx)
    for first, stop in blocks:
        parts = [s[first:stop] for s in scores]
        n = stop - first
        if n < bt.CS_ZSCORE_MIN_MEMBERS:
            n_small += 1
            continue
        means = [math.fsum(p.tolist()) / n for p in parts]
        sigmas = [math.sqrt(math.fsum((v - m) ** 2 for v in p.tolist()) / (n - 1)) for p, m in zip(parts, means, strict=True)]
        if not all(sigma > bt.CS_ZSCORE_STD_FLOOR for sigma in sigmas):
            n_flat += 1
            continue
        kept.append(np.arange(first, stop))
        sigma_mean = math.fsum(sigmas) / len(sigmas)
        blended.extend(
            sigma_mean * math.fsum(w * (v - m) / s for w, v, m, s in zip(weights, row, means, sigmas, strict=True))
            for row in zip(*parts, strict=True)
        )
    rows = np.concatenate(kept) if kept else np.zeros(0, dtype=np.int64)
    return rows, np.asarray(blended, dtype=np.float64), {
        "n_timestamps": len(blocks), "n_rows_in": int(hour_idx.size), "n_rows_out": int(rows.size), "n_timestamps_kept": len(kept),
        "n_skipped_few_members": n_small, "n_skipped_flat": n_flat, "weights": [float(w) for w in weights],
    }


def p32_members(root: Path, cell: Cell32, worlds: P32Worlds, world: ai.World) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """这一格每个集成组的预测：主侧（必要时先做多空解耦变换）+ 其余融合侧的固定权重 Z-score 融合。返回 ``(成员, 来源登记)``。"""
    primary = worlds.members_for(cell.prediction_run, alt=cell.alt, world=world)
    sides = [(run, weight, worlds.members_for(run, alt=False, world=world)) for run, weight in cell.sides]
    registry: dict[str, Any] = {"primary": cell.prediction_run, "alt": cell.alt, "asym_mode": None if cell.asym_mode == "none" else cell.asym_mode, "sides": {run: weight for run, weight in cell.sides}, "groups": {}}
    consts: dict[str, Mapping[int, Mapping[str, float]]] = {}
    if cell.asym_mode != "none":
        if cell.prediction_run != P32_ASYM_RUN:
            raise ValueError(f"{cell.id}：多空解耦变换只定义在 {P32_ASYM_RUN} 的预测上")
        consts = {group: p32_asym_constants(root, P32_ASYM_RUN, group, alt=cell.alt) for group in primary}
        registry["asym_constants"] = {group: {str(k): dict(v) for k, v in part.items()} for group, part in consts.items()}
    out: dict[str, dict[str, Any]] = {}
    for group, member in primary.items():
        rows = np.asarray(member["rows"])
        pred = np.asarray(member["pred"], dtype=np.float64)
        if cell.asym_mode != "none":
            pred = p32_asym_transform(pred, worlds.squeeze_probs(P32_ASYM_RUN, alt=cell.alt, world=world)[group]["p_sq"], np.asarray(member["fold_ids"]), cell.asym_mode, consts[group])
        entry = {**member, "pred": pred}
        if sides:
            weights = [1.0 - math.fsum(weight for _, weight, _ in sides)] + [weight for _, weight, _ in sides]
            for run, _, members in sides:
                other = members[group]
                if not (np.array_equal(np.asarray(other["rows"]), rows) and np.array_equal(np.asarray(other["fold_ids"]), np.asarray(member["fold_ids"]))):
                    raise ValueError(f"{cell.id}：融合侧 {run} 组 {group} 的样本行与主侧不一致")
            kept, blended, stats = p32_blend_n(world.table.hour_idx[rows], [pred] + [np.asarray(members[group]["pred"], dtype=np.float64) for _, _, members in sides], weights)
            entry = {**entry, "rows": rows[kept], "pred": blended, "fold_ids": np.asarray(member["fold_ids"])[kept], "blend": stats}
        registry["groups"][group] = {"n_rows": int(np.asarray(entry["rows"]).size), **({"blend": entry["blend"]} if "blend" in entry else {})}
        out[group] = entry
    labels = tuple(f"{(worlds.root / LOCAL_ROOT / run).as_posix()}{'^alt' if (run == cell.prediction_run and cell.alt) else ''}" for run in (cell.prediction_run, *(run for run, _, _ in sides)))
    registry["sha256"] = {label: worlds.source_sha[label] for label in labels}
    return out, registry


def p32_run_cell(root: Path, cell: Cell32, worlds: P32Worlds, *, log: Callable[[str], None] = print) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个 Phase 32 格（每格只跑一次）：5 档成本 + 6 相位（多批格改跑 A 等价的相位表）；返回 (入库汇总, 逐单明细)。"""
    started = time.perf_counter()
    params = p32_params(root, cell)
    world = worlds.world(params)
    rules = p32_rules(root, cell)
    members, registry = p32_members(root, cell, worlds, world)
    if cell.groups:  # 修订 01 Part B P2：只跑、只写格声明的集成组（缺省空 = 全部三组）
        missing = [group for group in cell.groups if group not in members]
        if missing:
            raise ValueError(f"{cell.id} 声明的集成组 {missing} 没有预测成员")
        members = {group: members[group] for group in cell.groups}
        registry["groups"] = {group: registry["groups"][group] for group in cell.groups}
    base_tag = params.cost.base_tag
    single = cell.constrained
    levels = {base_tag: params.cost.levels[base_tag]} if single else params.cost.levels
    phases = () if single or rules.phase_budget is not None else bt.PHASE_HOURS
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = None if cell.regime == REGIME_OFF else worlds.regime_of(cell.regime, world)
    selloff_returns = worlds.selloff_returns(world, params.btc_symbol) if cell.selloff is not None else None
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P32_STAGE, "track": cell.track, "label": cell.label or None, "prediction_run": cell.prediction_run, "alt": cell.alt,
        "asym_mode": None if cell.asym_mode == "none" else cell.asym_mode, "sources": registry,
        "rules_source": P32_RULES_CONFIG, "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": {"base_tag": base_tag, "fee_one_way": params.cost.levels[base_tag].fee_one_way, "levels": list(levels)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "n_rows": int(sum(int(np.asarray(member["rows"]).size) for member in members.values())),
        "rules": _rules_dict(rules), "groups": {}, "execution": {}, "execution_watch": {}, "selloff": {}, "identity": False, "capital": float(rules.initial_equity),
        "constrained": single, "min_notional": rules.min_notional, "min_notional_strict": rules.min_notional_strict, "qty_step": rules.qty_step,
        "margin_rate": rules.margin_rate, "reduce_exempt": rules.reduce_exempt, "groups_evaluated": list(members),
        "path_switch": {
            "phase_budget": None if rules.phase_budget is None else [int(h) for h in rules.phase_budget],
            "phase_budget_allow_regime_resize": bool(rules.phase_budget_allow_regime_resize), "resize_fraction": rules.resize_fraction,
            "regime_scale_mode": rules.regime_scale_mode, "regime_defillama_lag": int(rules.regime_defillama_lag),
            "selloff_open_fraction": rules.selloff_open_fraction, "selloff_btc_7d_thresh": rules.selloff_btc_7d_thresh if rules.selloff else None,
        },
    }
    details: dict[str, pl.DataFrame] = {}
    for group, member in members.items():
        replayed = bt.replay(
            world.dense, world.universe.pools, dg.predictions_of(world, member), rules, levels, base_tag=base_tag, start=world.oos_start,
            end=world.oos_end, btc_ret=world.btc_ret, phases=phases, shock_top_quantile=params.shock_top_quantile, aux=world.aux,
            folds=world.folds, regime_scale=regime_scale, selloff_returns=selloff_returns,
        )
        for level in replayed["levels"].values():  # 换手按初始权益归一化（G2 第 4 项口径）
            level["turnover_annual"] = 12.0 * level["turnover"]["monthly_one_way_turnover"] / float(rules.initial_equity)
            level["traded_multiple"] = level["turnover"]["one_way_traded_multiple"] / float(rules.initial_equity)
        summary["groups"][group] = {"levels": replayed["levels"], "phases": replayed["phases"]}
        if "regime" in replayed:
            summary["regime"] = {"mode": cell.regime, "code": bt.REGIME_CODE[cell.regime], "defillama_lag": 1, "rule": bt.REGIME_RULE, **replayed["regime"]}
        if "selloff" in replayed:
            summary["selloff"][group] = {**replayed["selloff"], "rule": bt.SELLOFF_RULE}
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if "selloff_events" in replayed:
            details[f"selloff_events_{group}"] = replayed["selloff_events"]
        if "execution_events" in replayed:
            details[f"execution_events_{group}"] = replayed["execution_events"]
            if replayed.get("execution_watch") is not None and replayed["execution_watch"].height:
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
            summary["execution"][group] = execution_stats(
                world.dense, replayed["ledger"], replayed["fills"], replayed["execution_events"], replayed["levels"][base_tag]["execution"],
                min_notional=float(rules.min_notional), margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=replayed.get("execution_watch"), coverage=replayed.get("execution_watch_coverage"),
            )
        elif "execution_watch" in replayed:
            summary["execution_watch"][group] = exposure_watch_stats(replayed.get("execution_watch"), replayed.get("execution_watch_coverage"))
            if replayed["execution_watch"].height:
                details[f"execution_watch_{group}"] = replayed["execution_watch"]
        log(f"  {group}: 净夏普 {replayed['levels'][base_tag]['metrics']['sharpe']:.4f}，成交 {replayed['fills'].height} 笔")
    if cell.id in P32_A_EQUIVALENT_CELLS and rules.phase_budget is not None and not single:  # 对照 / 主格的六时点表：A 等价规则（去掉多批、保留 Regime 与部分调仓）的六个单时点重放（只读参照，带日收益序列；成交 / 账本留明细供 Step 1A-0 的 6×6 相关 / 持仓重叠 / EW6 对账）
        rules_a = dataclasses.replace(rules, phase_budget=None, phase_budget_allow_regime_resize=False)
        summary["phases_a_equivalent"] = {}
        for hour in bt.PHASE_HOURS:
            per_group = {}
            for group, member in members.items():
                result = bt.run_backtest(
                    world.dense, world.universe.pools, dg.predictions_of(world, member), rules_a, levels[base_tag], start=world.oos_start, end=world.oos_end,
                    phase_hours=(hour,), aux=world.aux, folds=world.folds, regime_scale=regime_scale,
                )
                per_group[group] = bt.evaluate(result, btc_ret=world.btc_ret, shock_top_quantile=params.shock_top_quantile, with_series=True)
                details[f"a_equiv_fills_{hour}_{group}"], details[f"a_equiv_ledger_{hour}_{group}"] = result.fills, result.ledger
            summary["phases_a_equivalent"][str(hour)] = per_group
    for key in ("execution", "execution_watch", "selloff"):  # 没有内容的登记键不落盘（与阶段二十三的格同一口径）
        if not summary[key]:
            summary.pop(key)
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def _p32_num(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def p32_cell_markdown(summary: Mapping[str, Any]) -> str:
    base = P32_PRIMARY
    sides = summary["sources"].get("sides") or {}
    lines = [
        f"# 阶段三十二 · 格 `{summary['cell']}`", "",
        f"- 轨 {summary['track']}；主侧预测 `{summary['prediction_run']}`{'（R2 并行检查点）' if summary.get('alt') else ''}"
        + (f"；多空解耦变换 `{summary['asym_mode']}`" if summary.get("asym_mode") else "")
        + (f"；融合侧 {', '.join(f'`{run}` {weight:.4f}' for run, weight in sides.items())}" if sides else ""),
        f"- 路径开关：{summary['path_switch']}",
        f"- 规则来源 `{summary['rules_source']}`；执行档 {summary['tier']}；窗口 {summary['window']['start']} ~ {summary['window']['end']}（{summary['window']['n_days']} 天）",
        f"- 资金 {summary['capital']:g} U" + (f"，最小名义 {summary['min_notional']:g} U（离散过滤器）" if summary["constrained"] else "（连续数量）"), "",
        "| 组 | 净夏普 0.08% | 0.15% | 日线最大回撤 | 年化 | 年化单边换手 | 成交笔数 |", "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    tags = sorted(summary["groups"][next(iter(summary["groups"]))]["levels"])
    tag15 = next((tag for tag in tags if tag.startswith("0.1500%")), None)
    for group, block in summary["groups"].items():
        level = block["levels"][base]
        metrics = level["metrics"]
        s15 = block["levels"][tag15]["metrics"]["sharpe"] if tag15 else None
        lines.append(f"| {group} | {metrics['sharpe']:.4f} | {_p32_num(s15)} | {metrics['max_drawdown']:.2%} | {metrics['ann_return']:.2%} | {level['turnover_annual']:.1f}× | {int(level['counts']['n_fills'])} |")
    if "phases_a_equivalent" in summary:
        lines += ["", "六时点表（A 等价规则：去掉多批、保留 Regime 与部分调仓；跨组中位净夏普）：" + "、".join(
            f"{hour}: {np.median([block['metrics']['sharpe'] for block in per_group.values()]):.4f}" for hour, per_group in summary["phases_a_equivalent"].items()
        )]
    if summary.get("selloff"):
        lines += ["", "暴跌防线（基准档）：" + "；".join(
            f"{group} 触发小时 {block['n_active_hours']}，拦截 {block['counts'].get(bt.SELLOFF_BLOCKED_COUNT, 0)} 笔、乘比例 {block['counts'].get(bt.SELLOFF_SCALED_COUNT, 0)} 笔"
            for group, block in summary["selloff"].items()
        )]
    lines += ["", f"- 只读重放、零重训；耗时 {summary['elapsed_sec']:.1f} 秒。", ""]
    return "\n".join(lines)


def p32_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cfg = yaml.safe_load((root / P32_RULES_CONFIG).read_text(encoding="utf-8"))
    params = ai.load_params({**cfg, "run": {**cfg["run"], "name": summary["cell"]}}, run_id=str(summary["cell"]))
    resolved = yaml.safe_load(ai.snapshot(cfg, params))
    resolved["resolved"]["trading"].update({key: value for key, value in summary["rules"].items() if value is not None})
    cell = {key: summary[key] for key in ("cell", "track", "prediction_run", "alt", "asym_mode", "capital", "min_notional")}
    cell["path_switch"] = summary["path_switch"]
    cell["sources"] = {key: value for key, value in summary["sources"].items() if key != "asym_constants"}
    return yaml.safe_dump({"cell": cell, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p32_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """Phase 32 格落盘（修订 01 Part B P0-3：写格锁 + 同文件系统临时目录 + 原子切换 + 明细哈希进完成标记，见 :func:`write_cell_atomic`）；
    已落盘的格拒绝覆写。"""
    runs = root / P32_TRACK_DIRS[str(summary["track"])] / "runs" / str(summary["cell"])
    detail = root / LOCAL_ROOT / P32_TRACK_DETAILS[str(summary["track"])] / str(summary["cell"])
    return write_cell_atomic(root, runs, detail, summary, details, p32_cell_markdown(summary), snapshot)


def p32_land_cell(root: Path, cell: Cell32, worlds: P32Worlds, *, log: Callable[[str], None] = print) -> Path:
    """跑一个 Phase 32 格并落盘（已落盘的格拒绝覆盖）。"""
    log(f"[{cell.id}] Track {cell.track} 预测 {cell.prediction_run}{'^alt' if cell.alt else ''} 模式 {cell.asym_mode} 路径 {cell.phase_budget or 'A'} Regime {cell.regime} D {cell.resize_fraction} 暴跌防线 {cell.selloff}")
    summary, details = p32_run_cell(root, cell, worlds, log=log)
    return p32_write_cell(worlds.out_root, summary, details, p32_cell_snapshot(root, summary))


def p32_summary_path(root: Path, cell: Cell32) -> Path:
    return root / P32_TRACK_DIRS[cell.track] / "runs" / cell.id / "summary.json"


def p32_load_summary(root: Path, cell: Cell32) -> dict[str, Any]:
    return json.loads(p32_summary_path(root, cell).read_text(encoding="utf-8"))


# ======================================================================================
# 阶段三十二 Track 1 的只读审计（规格书 3.1 Step 1A-0 / 1A-2、3.2 Step 1B-0 与 363 日账单；全部只读已落盘的格与明细，不改任何交易）
# ======================================================================================
P32_BUCKETS: tuple[str, ...] = ("OPEN_LONG", "OPEN_SHORT", "FLIP_NEW", "CARRIED")  # 触发日决策行为的四组（规格书 3.2 Step 1B-0）
P32_V_BREADTH = 0.75  # V 日：当日 Top-20 上涨占比 ≥ 75%（矩阵 v_reversal_def；只用于事后分组描述，不进任何交易规则）
P32_BIG_UP_DAY = 0.025  # K_SELLOFF32 的「BTC > +2.5% 大涨日」
P32_REENTRY_HOURS = 168  # 365 触发日账单的「后续补仓」：事件后 7 天内同一合约的下一持仓段
P32_LEG_KEYS: tuple[str, ...] = ("price_pnl", "funding_pnl", "fees", "net_pnl", "notional")


def p32_read_detail(path: Path) -> pl.DataFrame:
    """读一格的逐单明细 CSV（时间列按 ``Datetime("ms", "UTC")`` 解析；其余列按写出时的类型）。"""
    names = pl.scan_csv(path).collect_schema().names()
    overrides = {name: pl.Datetime("ms", "UTC") for name in ("time", "timestamp") if name in names}
    return pl.read_csv(path, schema_overrides=overrides)


def _p32_close_index(dense: bt.DensePanel, j: int, cache: dict[int, np.ndarray]) -> np.ndarray:
    if j not in cache:  # 每个合约：不晚于各小时的最后一个有效收盘的下标（没有 → −1）
        close = np.asarray(dense.close[j], dtype=np.float64)
        idx = np.where(np.isfinite(close) & (close > 0.0), np.arange(close.size), -1)
        cache[j] = np.maximum.accumulate(idx)
    return cache[j]


def _p32_value(dense: bt.DensePanel, j: int, cache: dict[int, np.ndarray], hour: int) -> float:
    """合约 ``j`` 在小时边界 ``hour`` 的估值 = 不晚于 ``hour − 1`` 的最后一个有效收盘（与账本的盯市口径同一取法；之前没有有效收盘 → NaN）。"""
    if hour <= 0:
        return np.nan
    k = int(_p32_close_index(dense, j, cache)[hour - 1])
    return np.nan if k < 0 else float(dense.close[j, k])


def p32_leg_pnl(dense: bt.DensePanel, j: int, legs: Mapping[str, np.ndarray], first: int, last: int, a: int, b: int, cache: dict[int, np.ndarray]) -> dict[str, float]:
    """一段持仓（成交段 ``first .. last``，数量在相邻成交之间不变）在窗口 ``[a, b)`` 内的盯市损益：价格损益 = Σ 数量 ×（段末价 − 段初价），段在窗口内
    起于成交则取成交价、否则取窗口起点的估值，终于成交则取成交价、否则取窗口终点的估值（整段加总与账本平均成本口径的了结损益恒等）；资金费按账本
    规则（结算小时末仍持仓 ``−qty × close × rate``）；手续费 = 窗口内成交的手续费（建仓 / 调仓记在本段头上，纯平仓那一笔记在它了结的这一段头上，
    反手那一笔全额记在新腿头上）。``notional`` = 窗口内各成交段起点的最大持仓名义。"""
    if b <= a:  # 修订 01 修复 3：空窗口一律全零（杜绝跨日右端点把平仓费计到次日空窗口）
        return {"price_pnl": 0.0, "funding_pnl": 0.0, "fees": 0.0, "net_pnl": 0.0, "notional": 0.0}
    hours, qty, price, fee = legs["hour"], legs["qty"], legs["price"], legs["fee"]
    price_pnl, funding, fees, notional = 0.0, 0.0, 0.0, 0.0
    for k in range(first, last + 1):
        nxt = k + 1
        stop = int(hours[nxt]) if nxt < hours.size else None  # 这一段的数量保持到下一笔成交（末段 = 平仓 / 反手的那一笔；期末仍持仓 → None）
        s, e = max(a, int(hours[k])), min(b, stop if stop is not None else b)
        if e <= s:
            continue
        start_price = float(price[k]) if s == hours[k] else _p32_value(dense, j, cache, s)
        end_price = float(price[nxt]) if (stop is not None and stop <= b and nxt < hours.size) else _p32_value(dense, j, cache, e)
        if not (np.isfinite(start_price) and np.isfinite(end_price)):
            continue
        price_pnl += qty[k] * (end_price - start_price)
        funding += bt._settled_funding(dense, j, s, e, qty[k])
        notional = max(notional, abs(qty[k] * start_price))
        if a <= hours[k] < b:
            fees += float(fee[k])
    closing = last + 1
    if closing < hours.size and qty[closing] == 0.0 and a < hours[closing] <= b and b > a:  # 纯平仓那一笔的手续费（左闭右开归属：恰在 a 了结的归上一个窗口、不重复计）
        fees += float(fee[closing])
    return {"price_pnl": price_pnl, "funding_pnl": funding, "fees": fees, "net_pnl": price_pnl + funding - fees, "notional": notional}


def p32_leg_table(dense: bt.DensePanel, fills: pl.DataFrame) -> list[dict[str, Any]]:
    """一份成交明细的全部持仓段（与 :func:`bt.position_episodes` 同一切法：从一次开仓 / 反手新腿的成交开始，到回到空仓或再次反手的那笔成交为止，
    段内同向调仓算在同一段），每段带成交下标区间 ``[first, last]``、入场时点前的持仓方向 ``prior``（0 = 空仓新开，±1 = 反手新腿）与成交段数组。"""
    if fills.height == 0:
        return []
    _, after = bt.fill_quantities(fills)
    names = fills["symbol"].to_list()
    hours_all = np.asarray([dense.hour_index(t) for t in fills["time"]], dtype=np.int64)
    out: list[dict[str, Any]] = []
    for symbol in sorted(set(names)):
        pick = np.asarray([k for k, name in enumerate(names) if name == symbol], dtype=np.int64)
        pick = pick[np.argsort(hours_all[pick], kind="stable")]
        legs = {
            "hour": hours_all[pick], "qty": np.asarray(after[pick], dtype=np.float64),
            "price": fills["price"][pick].to_numpy().astype(np.float64), "fee": fills["fee"][pick].to_numpy().astype(np.float64),
        }
        k, n = 0, pick.size
        while k < n:
            if legs["qty"][k] == 0.0:
                k += 1
                continue
            direction = 1 if legs["qty"][k] > 0 else -1
            prior = 0 if k == 0 or legs["qty"][k - 1] == 0.0 else (1 if legs["qty"][k - 1] > 0 else -1)
            last = k
            while last + 1 < n and legs["qty"][last + 1] != 0.0 and (legs["qty"][last + 1] > 0) == (direction > 0):
                last += 1
            out.append({"symbol": symbol, "j": dense.index_of(symbol), "direction": direction, "prior": prior, "first": int(k), "last": int(last), "entry_hour": int(legs["hour"][k]),
                        "exit_hour": int(legs["hour"][last + 1]) if last + 1 < n else None, "legs": legs})
            k = last + 1
    return out


def p32_trigger_days(dense: bt.DensePanel, pools: Mapping[dt.datetime, Sequence[str]], selloff_returns: np.ndarray, start_hour: int, end_hour: int, btc_symbol: str,
                     thresh: float = bt.SELLOFF_DEFAULT_THRESH) -> dict[str, Any]:
    """评估窗内每个 UTC 决策日的因果暴跌触发状态（``btc_168h_ret < thresh``）、V 日标记（事后：当日 Top-20 上涨占比 ≥ ``P32_V_BREADTH``）与 BTC 当日收益。
    V 日与 BTC 当日收益只用于分组描述，不进任何交易规则。"""
    if dense.time_of(start_hour).hour != 0:
        raise ValueError("决策日向量要求评估窗起点是 UTC 00:00")
    cache: dict[int, np.ndarray] = {}
    btc = dense.index_of(btc_symbol)
    hours = list(range(start_hour, end_hour + 1, 24))
    trigger, v_day, breadth, btc_ret, seven = [], [], [], [], []
    for i in hours:
        r = float(selloff_returns[i]) if i < selloff_returns.size else np.nan
        on = bool(np.isfinite(r) and r < thresh)
        when = dense.time_of(i)
        month = when.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        members = [symbol for symbol in pools.get(month, ()) if symbol in dense.symbols]
        ups = 0
        for symbol in members:
            j = dense.index_of(symbol)
            base_s, tip_s = _p32_value(dense, j, cache, i), _p32_value(dense, j, cache, i + 24)
            ups += int(np.isfinite(base_s) and np.isfinite(tip_s) and tip_s > base_s)
        share = ups / len(members) if members else np.nan
        base, tip = _p32_value(dense, btc, cache, i), _p32_value(dense, btc, cache, i + 24)
        trigger.append(on)
        v_day.append(on and bool(np.isfinite(share) and share >= P32_V_BREADTH))
        breadth.append(share)
        btc_ret.append(tip / base - 1.0 if np.isfinite(base) and np.isfinite(tip) and base > 0 else np.nan)
        seven.append(r)
    return {"hours": hours, "dates": [dense.time_of(i).date().isoformat() for i in hours], "trigger": trigger, "v_day": v_day, "breadth": breadth,
            "btc_ret": btc_ret, "btc_168h_ret": seven, "n_days": len(hours), "n_trigger": int(sum(trigger)), "n_v": int(sum(v_day)),
            "n_non_v": int(sum(trigger) - sum(v_day)), "rule": {"thresh": thresh, "v_breadth_ge": P32_V_BREADTH}}


def p32_bucket_audit(dense: bt.DensePanel, days: Mapping[str, Any], fills_by_group: Mapping[str, pl.DataFrame], initial_equity: float) -> dict[str, Any]:
    """Step 1B-0 的只读拆向诊断：在全部因果触发日上把当日决策行为拆成四组（首次空仓开多 / 开空、反手新腿、决策前存量持仓），分别追踪当日 24H、
    次 24H 与完整持仓段的净贡献（初始净值 bp），分列 V 日 / 非 V 续跌日 / 全部；每组的段数与名义一并给出。"""
    cache: dict[int, np.ndarray] = {}
    scale = 1e4 / float(initial_equity)
    groups: dict[str, Any] = {}
    hours = days["hours"]
    for group, fills in fills_by_group.items():
        legs = p32_leg_table(dense, fills)
        acc: dict[str, dict[str, dict[str, float]]] = {split: {bucket: {f"{window}_{key}": 0.0 for window in ("same", "next", "full") for key in P32_LEG_KEYS} | {"n_legs": 0.0}
                                                         for bucket in P32_BUCKETS} for split in ("all", "v", "non_v")}
        for i, hour in enumerate(hours):
            if not days["trigger"][i]:
                continue
            splits = ("all", "v") if days["v_day"][i] else ("all", "non_v")
            for leg in legs:
                entry, exit_hour = leg["entry_hour"], leg["exit_hour"]
                if entry < hour and (exit_hour is None or exit_hour > hour):
                    bucket = "CARRIED"  # 决策前已有存量持仓
                elif hour <= entry < hour + 24:
                    bucket = ("OPEN_LONG" if leg["direction"] > 0 else "OPEN_SHORT") if leg["prior"] == 0 else "FLIP_NEW"
                else:
                    continue
                end = dense.n_hours if exit_hour is None else exit_hour
                same = p32_leg_pnl(dense, leg["j"], leg["legs"], leg["first"], leg["last"], hour, min(hour + 24, end), cache)
                nxt = p32_leg_pnl(dense, leg["j"], leg["legs"], leg["first"], leg["last"], max(hour + 24, entry), min(hour + 48, end), cache)
                full = p32_leg_pnl(dense, leg["j"], leg["legs"], leg["first"], leg["last"], entry, end, cache)
                for split in splits:
                    cell = acc[split][bucket]
                    for key in P32_LEG_KEYS:
                        cell[f"same_{key}"] += same[key]
                        cell[f"next_{key}"] += nxt[key]
                        cell[f"full_{key}"] += full[key]
                    cell["n_legs"] += 1
        groups[group] = {split: {bucket: {key: value * scale if key != "n_legs" else value for key, value in cell.items()} for bucket, cell in buckets.items()}
                         for split, buckets in acc.items()}
    return {"days": {key: days[key] for key in ("n_days", "n_trigger", "n_v", "n_non_v", "rule")}, "unit": "初始净值 bp（1e4 × 损益 / 初始净值）", "groups": groups,
            "note": "same = 决策日 [00:00, 24:00) 的盯市损益（存量持仓含当日浮动、当日了结按成交价）；next = 次 24H；full = 整个持仓段（存量持仓含触发日之前的部分）"}


def _p32_gross_on_days(ledger: pl.DataFrame, trigger_hours: set[int], dense: bt.DensePanel, *, strict: bool = False) -> float:
    """触发日（含当日 24 小时）上的平均持仓名义（修订 01 修复 2：逐小时布尔向量，不再用 .any(axis=0)）。``strict`` 时断言完整 365 天
    恰覆盖 8,760 小时。"""
    if ledger.height == 0:
        return 0.0
    hours = np.asarray([dense.hour_index(t) for t in ledger["timestamp"]], dtype=np.int64)
    trigger_hour_set = {h + k for h in trigger_hours for k in range(24)}
    mask = np.isin(hours, sorted(trigger_hour_set)) if trigger_hour_set else np.zeros(ledger.height, dtype=bool)
    if strict and trigger_hours and hours.size >= len(trigger_hour_set):
        if int(mask.sum()) != len(trigger_hour_set):
            raise ValueError(f"触发日小时掩码覆盖 {int(mask.sum())} 小时，预期 {len(trigger_hour_set)}（{len(trigger_hours)} 天 × 24）")
    gross = ledger["gross_notional"].to_numpy().astype(np.float64)
    return float(np.mean(gross[mask])) if mask.any() else 0.0


def _p32_gross_leverage_on_days(ledger: pl.DataFrame, trigger_hours: set[int], dense: bt.DensePanel, *, strict: bool = False) -> float:
    """触发日上的平均总敞口（``gross_notional / equity``，修订 01 修复 2 的另一半）。"""
    if ledger.height == 0:
        return 0.0
    hours = np.asarray([dense.hour_index(t) for t in ledger["timestamp"]], dtype=np.int64)
    trigger_hour_set = {h + k for h in trigger_hours for k in range(24)}
    mask = np.isin(hours, sorted(trigger_hour_set)) if trigger_hour_set else np.zeros(ledger.height, dtype=bool)
    if strict and trigger_hours and hours.size >= len(trigger_hour_set) and int(mask.sum()) != len(trigger_hour_set):
        raise ValueError(f"触发日小时掩码覆盖 {int(mask.sum())} 小时，预期 {len(trigger_hour_set)}")
    gross = ledger["gross_notional"].to_numpy().astype(np.float64)
    equity = ledger["equity"].to_numpy().astype(np.float64)
    ok = mask & (equity > 0.0)
    return float(np.mean(gross[ok] / equity[ok])) if ok.any() else 0.0


def p32_selloff_bill(dense: bt.DensePanel, days: Mapping[str, Any], events_by_group: Mapping[str, pl.DataFrame], fills_cell: Mapping[str, pl.DataFrame],
                     fills_ref: Mapping[str, pl.DataFrame], ledger_cell: Mapping[str, pl.DataFrame], ledger_ref: Mapping[str, pl.DataFrame], initial_equity: float) -> dict[str, Any]:
    """365 触发日（153 V 日 + 212 非 V 触发日）命中 / 误触账单：对每一条被拦截 / 乘比例的空仓新开事件，参照账本里同一合约同一时点开始的那一持仓段按被压缩的比例折算，就是「本该发生」
    的那部分——负 = 避开的亏损、正 = 放弃的盈利（当日、次 24H、完整持仓段三个口径）；「后续补仓代价」= 账本在事件后 ``P32_REENTRY_HOURS`` 内同一合约
    的下一持仓段到事件后 7 天为止的净贡献；「总敞口变化」= 触发日（含当日 24 小时）的平均持仓名义（账本对参照）。单位：初始净值 bp。"""
    cache: dict[int, np.ndarray] = {}
    scale = 1e4 / float(initial_equity)
    hours = days["hours"]
    groups: dict[str, Any] = {}
    for group in fills_cell:
        ref_by_entry = {(leg["symbol"], leg["entry_hour"]): leg for leg in p32_leg_table(dense, fills_ref[group])}
        cell_legs = p32_leg_table(dense, fills_cell[group])
        counters = ("n_events", "n_blocked", "n_scaled")
        acc: dict[str, dict[str, float]] = {split: {key: 0.0 for key in ("avoided_loss", "forgone_profit", "delta_same", "delta_next", "delta_full", "reentry_pnl", "notional_cut", *counters)}
                                            for split in ("all", "v", "non_v")}
        events = events_by_group.get(group)
        # 返工单 R3-3：账本逐小时净值只在循环外建一次；决策时刻净值 = 前一小时末净值（i 是账本首小时或 0 时取 initial_equity），与回测器决策时刻逐位一致
        equity_by_hour = {dense.hour_index(t): float(e) for t, e in zip(ledger_cell[group]["timestamp"].to_list(), ledger_cell[group]["equity"].to_list(), strict=True)}
        first_ledger_hour = min(equity_by_hour) if equity_by_hour else None
        for row in (events.iter_rows(named=True) if events is not None and events.height else ()):
            i = int(row["hour_idx"])
            if i not in hours:
                continue
            split0 = "v" if days["v_day"][hours.index(i)] else "non_v"
            before, after = float(row["weight_before"]), float(row["weight_after"])
            fraction = 1.0 if before == 0.0 else (before - after) / before  # 被压缩掉的比例（拦截 = 1）
            if fraction <= 0.0:
                continue
            ref = ref_by_entry.get((row["symbol"], i))
            deltas = {"same": 0.0, "next": 0.0, "full": 0.0}
            if ref is not None:
                end = dense.n_hours if ref["exit_hour"] is None else ref["exit_hour"]
                deltas = {
                    "same": p32_leg_pnl(dense, ref["j"], ref["legs"], ref["first"], ref["last"], i, min(i + 24, end), cache)["net_pnl"],
                    "next": p32_leg_pnl(dense, ref["j"], ref["legs"], ref["first"], ref["last"], i + 24, min(i + 48, end), cache)["net_pnl"],
                    "full": p32_leg_pnl(dense, ref["j"], ref["legs"], ref["first"], ref["last"], ref["entry_hour"], end, cache)["net_pnl"],
                }
            reentry = 0.0
            for leg in cell_legs:  # 事件后 7 天内同一合约的下一持仓段
                if leg["symbol"] == row["symbol"] and i < leg["entry_hour"] <= i + P32_REENTRY_HOURS:
                    end = dense.n_hours if leg["exit_hour"] is None else leg["exit_hour"]
                    reentry = p32_leg_pnl(dense, leg["j"], leg["legs"], leg["first"], leg["last"], leg["entry_hour"], min(i + P32_REENTRY_HOURS, end), cache)["net_pnl"]
                    break
            equity_dec = float(initial_equity) if (i == 0 or first_ledger_hour is None or i - 1 < first_ledger_hour) else equity_by_hour[i - 1]
            notional_cut = abs(before - after) * equity_dec  # 修订 01 修复 2：调整前后名义之差（订单复核前的计划缩减）
            for split in ("all", split0):
                cell = acc[split]
                cell["avoided_loss"] += max(0.0, -deltas["full"] * fraction)
                cell["forgone_profit"] += max(0.0, deltas["full"] * fraction)
                for window in ("same", "next", "full"):
                    cell[f"delta_{window}"] += deltas[window] * fraction
                cell["reentry_pnl"] += reentry
                cell["n_events"] += 1
                cell["n_blocked" if fraction >= 1.0 - 1e-12 else "n_scaled"] += 1
                cell["notional_cut"] += notional_cut
        trigger_hours = {hours[i] for i in range(len(hours)) if days["trigger"][i]}
        gross_cell, gross_ref = _p32_gross_on_days(ledger_cell[group], trigger_hours, dense), _p32_gross_on_days(ledger_ref[group], trigger_hours, dense)
        lev_cell = _p32_gross_leverage_on_days(ledger_cell[group], trigger_hours, dense)
        lev_ref = _p32_gross_leverage_on_days(ledger_ref[group], trigger_hours, dense)
        groups[group] = {split: {key: (value if key in counters else value * scale) for key, value in cell.items()} for split, cell in acc.items()}
        groups[group]["exposure"] = {"gross_mean_cell": gross_cell, "gross_mean_ref": gross_ref, "relative_change": (gross_cell - gross_ref) / gross_ref if gross_ref else None,
                                     "gross_leverage_mean_cell": lev_cell, "gross_leverage_mean_ref": lev_ref,
                                     "leverage_relative_change": (lev_cell - lev_ref) / lev_ref if lev_ref else None, "n_trigger_days": len(trigger_hours)}
    return {"days": {key: days[key] for key in ("n_days", "n_trigger", "n_v", "n_non_v", "rule")}, "unit": "初始净值 bp", "reentry_hours": P32_REENTRY_HOURS, "groups": groups,
            "note": "avoided_loss / forgone_profit 按参照账本同一持仓段的完整损益折算；delta_* = 被压缩掉的那一部分在三个口径下的损益（负 = 账本因此更好）；reentry_pnl = 事件后 7 天内同一合约下一持仓段的净贡献（负 = 补仓代价）"}


def p32_big_up_check(days: Mapping[str, Any], daily_cell: Mapping[str, tuple[list[str], list[float]]], daily_ref: Mapping[str, tuple[list[str], list[float]]]) -> dict[str, Any]:
    """K_SELLOFF32 的「大涨日零干预」：BTC 当日收益 > +2.5% 的日子里，账本与参照的累计净收益（各集成组与跨组中位，初始净值 bp）及损失占比（参照为正时才有定义）。"""
    flags = np.asarray([np.isfinite(r) and r > P32_BIG_UP_DAY for r in days["btc_ret"]], dtype=bool)
    out: dict[str, Any] = {"n_days": int(flags.sum()), "def": f"BTC 当日收益 > {P32_BIG_UP_DAY:.1%}", "groups": {}}
    losses = []
    for group, (dates, returns) in daily_cell.items():
        ref_dates, ref_returns = daily_ref[group]
        if dates != ref_dates or len(dates) != flags.size:
            raise ValueError(f"大涨日核对的日收益向量与决策日向量不一致（{group}）")
        cell_sum = math.fsum(np.asarray(returns)[flags].tolist()) * 1e4
        ref_sum = math.fsum(np.asarray(ref_returns)[flags].tolist()) * 1e4
        share = (ref_sum - cell_sum) / ref_sum if ref_sum > 0 else None
        out["groups"][group] = {"cum_bp_cell": cell_sum, "cum_bp_ref": ref_sum, "loss_share": share}
        if share is not None:
            losses.append(share)
    out["median_loss_share"] = float(np.median(losses)) if losses else None
    return out


# ---- Track 1A：Step 1A-0 的 6×6 相关 / 持仓重叠 / EW6 对账与 Step 1A-2 的大小资金成交质量 ----
def _p32_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


def _p32_ann(returns: np.ndarray) -> float:
    return float(np.prod(1.0 + np.asarray(returns, dtype=np.float64)) ** (365.0 / returns.size) - 1.0)


def _p32_mdd(returns: np.ndarray) -> float:
    nav = np.cumprod(1.0 + np.asarray(returns, dtype=np.float64))
    return float(np.min(nav / np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:] - 1.0))


def p32_phase_correlation(summary: Mapping[str, Any], base_tag: str = P32_PRIMARY) -> dict[str, Any]:
    """六个 A 等价单时点账本（同一 UTC 日界）的两两日收益 Pearson / Spearman 相关矩阵、平均相关与理论等权 6 相位合成（EW6 = 六个账本各 1/6 资金的日收益
    均值）的净夏普 / 年化 / 回撤 / 换手 / 手续费，按集成组与跨组中位。"""
    phases = bt.PHASE_HOURS
    equity = float(summary["capital"])
    budget_phases = tuple(int(h) for h in ((summary.get("path_switch") or {}).get("phase_budget") or phases))
    groups: dict[str, Any] = {}
    by_group: dict[str, dict[str, Any]] = {group: {} for group in next(iter(summary["phases_a_equivalent"].values()))}
    for hour, per_group in summary["phases_a_equivalent"].items():  # 汇总里是 {时点: {组: 账本}}，这里转成 {组: {时点: 账本}}
        for group, block in per_group.items():
            by_group[group][hour] = block
    for group, per_hour in by_group.items():
        series = {hour: np.asarray(per_hour[str(hour)]["daily_returns"], dtype=np.float64) for hour in phases}
        dates = per_hour[str(phases[0])]["daily_dates"]
        if any(per_hour[str(hour)]["daily_dates"] != dates for hour in phases):
            raise ValueError(f"{summary['cell']} 组 {group} 的六条相位日收益日期向量不一致")
        pearson, spearman = np.ones((6, 6)), np.ones((6, 6))
        for a in range(6):
            for b in range(a + 1, 6):
                pearson[a, b] = pearson[b, a] = float(np.corrcoef(series[phases[a]], series[phases[b]])[0, 1])
                spearman[a, b] = spearman[b, a] = float(np.corrcoef(_p32_rank(series[phases[a]]), _p32_rank(series[phases[b]]))[0, 1])
        ew6 = np.mean(np.vstack([series[hour] for hour in phases]), axis=0)
        budget = [hour for hour in phases if hour in budget_phases]
        ew_n = np.mean(np.vstack([series[hour] for hour in budget]), axis=0)
        groups[group] = {
            "ew_budget_phases": budget, "ew_budget_sharpe": bt.sharpe_of(ew_n), "ew_budget_mdd": _p32_mdd(ew_n), "ew_budget_ann": _p32_ann(ew_n),
            "pearson": pearson.tolist(), "spearman": spearman.tolist(), "mean_offdiag_pearson": float((pearson.sum() - 6.0) / 30.0), "mean_offdiag_spearman": float((spearman.sum() - 6.0) / 30.0),
            "single_sharpe": {str(hour): bt.sharpe_of(series[hour]) for hour in phases}, "single_ann": {str(hour): _p32_ann(series[hour]) for hour in phases},
            "single_mdd": {str(hour): _p32_mdd(series[hour]) for hour in phases},
            "ew6_sharpe": bt.sharpe_of(ew6), "ew6_ann": _p32_ann(ew6), "ew6_mdd": _p32_mdd(ew6), "ew6_total_return": float(np.prod(1.0 + ew6) - 1.0),
            "ew6_turnover_annual": float(np.mean([12.0 * per_hour[str(hour)]["turnover"]["monthly_one_way_turnover"] / equity for hour in phases])),
            "ew6_fees": float(np.mean([per_hour[str(hour)]["sum_fees"] for hour in phases])),
        }
    med = lambda key: float(np.median([groups[g][key] for g in groups]))  # noqa: E731
    return {"phases": list(phases), "groups": groups, "median": {
        "mean_offdiag_pearson": med("mean_offdiag_pearson"), "mean_offdiag_spearman": med("mean_offdiag_spearman"), "ew6_sharpe": med("ew6_sharpe"), "ew6_ann": med("ew6_ann"),
        "ew6_mdd": med("ew6_mdd"), "ew6_turnover_annual": med("ew6_turnover_annual"), "ew6_fees": med("ew6_fees"),
        "ew_budget_phases": list(budget_phases), "ew_budget_sharpe": med("ew_budget_sharpe"), "ew_budget_mdd": med("ew_budget_mdd"), "ew_budget_ann": med("ew_budget_ann"),
    }}


def _p32_ffill_closes(dense: bt.DensePanel, j: int, lo: int, hi: int, cache: dict[int, np.ndarray]) -> np.ndarray:
    closes = np.asarray(dense.close[j, lo:hi], dtype=np.float64)
    bad = ~np.isfinite(closes)
    if bad.any():
        idx = _p32_close_index(dense, j, cache)[lo:hi]
        closes = closes.copy()
        closes[bad] = np.where(idx[bad] >= 0, np.asarray(dense.close[j], dtype=np.float64)[np.maximum(idx[bad], 0)], 0.0)
    return closes


def p32_holding_overlap(dense: bt.DensePanel, fills_by_phase: Mapping[int, pl.DataFrame], start_hour: int, end_hour: int) -> dict[str, Any]:
    """六个单时点账本的逐合约逐小时持仓名义（|数量 × 最近有效收盘|）两两重叠率：``Σ min(|a|, |b|) / Σ max(|a|, |b|)``（0 ~ 1），按 15 对平均。"""
    cache: dict[int, np.ndarray] = {}
    names = sorted({symbol for fills in fills_by_phase.values() for symbol in set(fills["symbol"].to_list())})
    index = {symbol: k for k, symbol in enumerate(names)}
    n = end_hour - start_hour + 1
    gross: dict[int, np.ndarray] = {}
    for hour, fills in fills_by_phase.items():
        matrix = np.zeros((n, len(names)), dtype=np.float64)
        for leg in p32_leg_table(dense, fills):
            legs = leg["legs"]
            for k in range(leg["first"], leg["last"] + 1):
                stop = end_hour + 1 if k + 1 >= legs["hour"].size else int(legs["hour"][k + 1])
                lo, hi = max(start_hour, int(legs["hour"][k])), min(end_hour + 1, stop)
                if hi <= lo:
                    continue
                matrix[lo - start_hour:hi - start_hour, index[leg["symbol"]]] = abs(legs["qty"][k]) * _p32_ffill_closes(dense, leg["j"], lo, hi, cache)
        gross[hour] = matrix
    phases = sorted(fills_by_phase)
    pairs = []
    for a in range(len(phases)):
        for b in range(a + 1, len(phases)):
            left, right = gross[phases[a]], gross[phases[b]]
            denom = float(np.maximum(left, right).sum())
            pairs.append({"a": phases[a], "b": phases[b], "overlap": float(np.minimum(left, right).sum() / denom) if denom > 0 else None})
    values = [pair["overlap"] for pair in pairs if pair["overlap"] is not None]
    return {"pairs": pairs, "mean_overlap": float(np.mean(values)) if values else None, "min_overlap": float(np.min(values)) if values else None,
            "max_overlap": float(np.max(values)) if values else None, "mean_gross_by_phase": {str(hour): float(gross[hour].sum() / n) for hour in phases},
            "n_symbols": len(names)}


def p32_c0_vs_ew6(summary: Mapping[str, Any], correlation: Mapping[str, Any], fee_one_way: float, base_tag: str = P32_PRIMARY) -> dict[str, Any]:
    """共享账户 ``C0_6`` 对 ``EW6`` 的差额拆解（只描述）：净损益、手续费、资金费、内部轧差（次数与名义 × 基准费率 ≈ 节省的手续费）、统一风控压缩与缺线顺延的计数。"""
    groups: dict[str, Any] = {}
    for group, block in summary["groups"].items():
        level = block["levels"][base_tag]
        ew = correlation["groups"][group]
        budget = (level.get("phase22c") or {}).get("phase_budget") or {}
        net_c0 = level["metrics"]["total_return"] * 1e4
        net_ew = ew["ew6_total_return"] * 1e4
        groups[group] = {
            "net_bp_c0": net_c0, "net_bp_ew6": net_ew, "net_diff": net_c0 - net_ew,
            "fees_bp_c0": level["sum_fees"] * 1e4, "fees_bp_ew6": ew["ew6_fees"] * 1e4, "funding_bp_c0": level["sum_funding"] * 1e4,
            "internal_offset": {"n": budget.get("n_budget_internal_offset"), "notional_bp": (budget.get("internal_offset_notional") or 0.0) * 1e4,
                                "fee_saved_bp": (budget.get("internal_offset_notional") or 0.0) * fee_one_way * 1e4},
            "account_reduces": budget.get("n_budget_account_reduces"), "account_reduce_notional_bp": (budget.get("account_reduce_notional") or 0.0) * 1e4,
            "order_review": level.get("order_review"), "n_stale_closes": (level.get("counts") or {}).get("n_stale_closes"),
            "sharpe_c0": level["metrics"]["sharpe"], "sharpe_ew6": ew["ew6_sharpe"], "mdd_c0": level["metrics"]["max_drawdown"], "mdd_ew6": ew["ew6_mdd"],
            "turnover_c0": level["turnover_annual"], "turnover_ew6": ew["ew6_turnover_annual"],
        }
    return {"groups": groups, "note": "差额拆解只描述：净损益差 = 共享账户 − EW6（六本账各 1/6 资金之和）；内部轧差节省按轧差名义 × 基准档单边费率近似；统一风控压缩与缺线顺延只给计数。"}


P32_ADV_CAPITAL_USD = 100_000.0  # 大资金冲击口径的参考资金：成交名义按初始净值单位落盘，换算成 USDT = 单位 × 参考资金


def p32_adv_participation(dense: bt.DensePanel, fills: pl.DataFrame, *, capital_usd: float = P32_ADV_CAPITAL_USD, window_bars: int = bt.ADV_PARTICIPATION_WINDOW_BARS) -> dict[str, Any]:
    """大资金冲击口径：同一合约同一小时的成交先按带符号名义净额合并（拆行不虚降冲击），按参考资金 ``capital_usd`` 换算成 USDT，再除以该合约之前 30 天的
    日均成交额（720 个小时槽位成交额之和 / 30，窗口 ``[h − 720, h)``，缺线槽位按 0 计）；报参与率中位 / P95 / P99 / 最大与缺 ADV 覆盖。"""
    if fills.height == 0:
        return {"n_netted": 0, "n_symbol_hours": 0, "n_fills": 0, "n_with_adv": 0, "missing_adv": 0, "median": None, "p95": None, "p99": None, "max": None, "mean": None}
    qv = np.where(np.isfinite(dense.quote_volume), np.asarray(dense.quote_volume, dtype=np.float64), 0.0)
    hours = np.asarray([dense.hour_index(t) for t in fills["time"]], dtype=np.int64)
    js = np.asarray([dense.index_of(s) for s in fills["symbol"].to_list()], dtype=np.int64)
    signed = fills["qty_delta"].to_numpy().astype(np.float64) * fills["price"].to_numpy().astype(np.float64)
    keys: dict[tuple[int, int], list[int]] = {}
    for k in range(fills.height):
        keys.setdefault((int(js[k]), int(hours[k])), []).append(k)
    ratios, missing, netted = [], 0, 0
    for (j, h), members in keys.items():
        net = abs(math.fsum(float(signed[k]) for k in members))
        netted += len(members) - 1
        lo = max(0, h - window_bars)
        adv = float(qv[j, lo:h].sum() / 30.0) if h - lo == window_bars else np.nan
        if not (np.isfinite(adv) and adv > 0):
            missing += 1
            continue
        ratios.append(net * float(capital_usd) / adv)
    arr = np.asarray(ratios, dtype=np.float64)
    return {
        "capital_usd": float(capital_usd), "n_netted": int(netted), "n_symbol_hours": int(len(keys)), "n_fills": int(fills.height), "n_with_adv": int(arr.size), "missing_adv": int(missing),
        "median": float(np.median(arr)) if arr.size else None, "p95": float(np.percentile(arr, 95)) if arr.size else None,
        "p99": float(np.percentile(arr, 99)) if arr.size else None, "max": float(arr.max()) if arr.size else None, "mean": float(arr.mean()) if arr.size else None,
    }


# ======================================================================================
# 阶段三十三 Track 2：千 U AI 腿零重训格（Track 2A）与 Phase 32 遗留线索终局裁定（Track 2B）
# （docs/PHASE33_REGISTER.md 口径 K33-4 ~ K33-7；docs/phase33_matrix.yaml；每格只跑一次）
# ======================================================================================
P33_MATRIX_PATH = "docs/phase33_matrix.yaml"
P33_T2A_DIR = "reports/indep_ai/phase33_smallcap/runs"
P33_T2B_DIR = "reports/indep_ai/phase33_p32_closure/runs"
P33_T2A_DETAIL = f"{LOCAL_ROOT}/p33_smallcap_cells"
P33_T2B_DETAIL = f"{LOCAL_ROOT}/p33_p32_closure_cells"
P33_STAGE = ai.STAGE_P33
P33_PRIMARY = "0.0800%"
P33_TIERS: tuple[str, ...] = ("0.0800%", "0.1500%", "maker", "maker_002")  # 0.08 Taker / 0.15 Taker / 0.03% Maker / 0.02% VIP0 Maker
P33_P32_TIERS: tuple[str, ...] = ("0.0500%", "0.0800%", "0.1000%", "0.1500%", "maker", "maker_002")  # P32 原五档 + 0.02% VIP0 Maker
P33_ORTH_QUANTILE = 0.80  # 残差门控阈值分位（K33-6）
P33_ORTH_KAPPA = 0.75  # 与 Phase 32 M3 同一个门控强度（als.GATE_KAPPA）
P33_ORTH_MIN_TAIL = 500  # 更早各折有效残差样本少于它时该折门控不触发（冷启动）
P33_FILTER_PROFILE = "binance_usdm"
P33_GROUPS: tuple[str, ...] = ("g1", "g2", "g3")


def p33_levels(tiers: Sequence[str]) -> dict[str, bt.CostSpec]:
    """阶段三十三的费率档表（键即汇总 / 报告里的档名）：0.05 / 0.08 / 0.10 / 0.15 Taker、0.03% Maker（maker）、0.02% VIP0 Maker（maker_002）。"""
    table = {
        "0.0500%": bt.CostSpec(0.0005, 0.0005, "0.0500%"), "0.0800%": bt.CostSpec(0.0008, 0.0008, "0.0800%"),
        "0.1000%": bt.CostSpec(0.0010, 0.0010, "0.1000%"), "0.1500%": bt.CostSpec(0.0015, 0.0015, "0.1500%"),
        "maker": bt.CostSpec(0.0003, 0.0008, bt.MAKER), "maker_002": bt.CostSpec(0.0002, 0.0008, "maker_002"),
    }
    return {tag: table[tag] for tag in tiers}


@dataclass(frozen=True)
class Cell33:
    """阶段三十三的一个零重训格：全部开关默认关闭，只在规则来源配置上机械替换给定值（零调参）。"""

    id: str
    track: str  # "2a" | "2b"
    prediction_run: str
    rules_source: str = P32_RULES_CONFIG
    regime: str = REGIME_OFF
    resize_fraction: float | None = None
    exclude_top_adv_k: int = 0
    n_eff: float | None = None
    max_single_weight: float | None = None
    short_weight_scale: float = 1.0  # 对照格专用（由被对照格的实际日均空头敞口反解，逐组不同）
    signal_mode: str | None = None
    entry_thresh: float | None = None
    exit_thresh: float | None = None
    capitals: tuple[int, ...] = ()
    tiers: tuple[str, ...] = P33_TIERS
    phases: bool = True
    asym_gate: bool = False  # K33-6：去均值之后、只对空头目标权重做只减不增约束的正交化挤空门控
    blend: bool = False  # 50% LGBM + 50% 主侧（与 Phase 32 融合格同一算式）
    control_of: str | None = None  # 空头敞口匹配对照（short_weight_scale 逐组由被对照格的实际日均空头敞口反解）
    groups: tuple[str, ...] = ()  # 修订 01 Part B P2：只跑、只写这些集成组（缺省空 = 全部三组 g1 / g2 / g3）
    label: str = ""

    @property
    def directory(self) -> str:
        return P33_T2A_DIR if self.track == "2a" else P33_T2B_DIR

    @property
    def detail_dir(self) -> str:
        return P33_T2A_DETAIL if self.track == "2a" else P33_T2B_DETAIL


P33_BLEND_RUN = P32_BLEND_RUN  # p23_blend_base_v2_r1（REGIME_D 的预测来源）
P33_LGBM_RUN = P32_LGBM_RUN  # p23_lgbm_base_v2
P33_ASYM_RUN, P33_TCN_RUN = P32_ASYM_RUN, P32_TCN_RUN


def p33_cells() -> list[Cell33]:
    """Track 2A 五格 + Track 2B 四格（+ 空头敞口匹配对照格）。"""
    reg = dict(regime=REGIME_DEFENSIVE, resize_fraction=0.5)
    return [
        Cell33("p33_ai_base_sc", "2a", P33_BLEND_RUN, capitals=(1000, 2000, 3000), label="REGIME_D 对照（连续 + 三档千 U 币安过滤）", **reg),
        Cell33("p33_ai_ex_top5", "2a", P33_BLEND_RUN, exclude_top_adv_k=5, capitals=(1000, 2000, 3000), label="REGIME_D + exclude_top_adv_k=5", **reg),
        Cell33("p33_ai_conc_neff4", "2a", P33_BLEND_RUN, n_eff=4.0, max_single_weight=0.20, capitals=(1000, 2000, 3000), label="REGIME_D + n_eff=4.0 / max_single_weight=0.20", **reg),
        Cell33("p33_ai_ex_top5_conc", "2a", P33_BLEND_RUN, exclude_top_adv_k=5, n_eff=4.0, max_single_weight=0.20, capitals=(1000, 2000, 3000), label="REGIME_D + exclude_top_adv_k=5 + n_eff=4.0 / 0.20", **reg),
        Cell33("p33_ai_no_halfstep", "2a", P33_BLEND_RUN, capitals=(1000, 2000, 3000), label="REGIME_D + resize_fraction=null", regime=REGIME_DEFENSIVE, resize_fraction=None),
        Cell33("p33_ai_short80_regd", "2b", P33_BLEND_RUN, short_weight_scale=0.80, capitals=(2000,), label="REGIME_D + short_weight_scale=0.80（连续 + $2k）", **reg),
        Cell33("p33_asym_sqgate_orth", "2b", P33_ASYM_RUN, asym_gate=True, tiers=P33_P32_TIERS, label="正交化挤空门控（去均值后空头只减不增）"),
        Cell33("p33_blend_asym_orth_regd", "2b", P33_ASYM_RUN, asym_gate=True, blend=True, tiers=P33_P32_TIERS, label="50% LGBM + 50% 正交化挤空门控 + R0_DEF + D", **reg),
        Cell33("p33_asym_orth_ctrl", "2b", P33_ASYM_RUN, tiers=P33_P32_TIERS, control_of="p33_asym_sqgate_orth", label="空头敞口匹配对照（统一 short_weight_scale）"),
        Cell33("p33_tcn_zscore", "2b", P33_TCN_RUN, signal_mode=bt.CS_ZSCORE, entry_thresh=1.00, exit_thresh=0.25, tiers=P33_TIERS, label="p32_tcn_ca 仅切 cs_zscore（1.00 / 0.25）"),
    ]


def p33_find_cell(cell_id: str) -> Cell33:
    for cell in p33_cells():
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在阶段三十三 Track 2 的格清单里")


def p33_rules(root: Path, cell: Cell33, *, short_weight_scale: float | None = None) -> bt.TradingRules:
    """这一格实际使用的全部交易规则：规则来源配置 + Regime / D / 三组新开关（exclude_top_adv_k / short_weight_scale / cs_zscore）+ 统一 P0 基线。"""
    rules = ai.load_params(yaml.safe_load((root / cell.rules_source).read_text(encoding="utf-8")), run_id=cell.id).rules
    rules = dataclasses.replace(rules, regime_scale_mode=cell.regime, regime_defillama_lag=1, resize_fraction=cell.resize_fraction, execution_watch=True)
    if cell.exclude_top_adv_k:
        rules = dataclasses.replace(rules, exclude_top_adv_k=int(cell.exclude_top_adv_k))
    if cell.n_eff is not None:
        rules = dataclasses.replace(rules, n_eff=float(cell.n_eff))
    if cell.max_single_weight is not None:
        rules = dataclasses.replace(rules, max_single_weight=float(cell.max_single_weight))
    scale = cell.short_weight_scale if short_weight_scale is None else float(short_weight_scale)
    if scale != 1.0:
        rules = dataclasses.replace(rules, short_weight_scale=float(scale))
    if cell.signal_mode is not None:
        rules = dataclasses.replace(rules, signal_mode=str(cell.signal_mode))
    if cell.entry_thresh is not None:
        rules = dataclasses.replace(rules, entry_thresh=float(cell.entry_thresh))
    if cell.exit_thresh is not None:
        rules = dataclasses.replace(rules, exit_thresh=float(cell.exit_thresh))
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    return rules


# ---- K33-6：p_sq 的截面去波动率正交化（逐时点 OLS 残差；零跨时点、零前视）----
def p33_orth_residual(p_sq: np.ndarray, vol: np.ndarray, hour_idx: np.ndarray) -> np.ndarray:
    """逐决策时点截面 OLS 残差 ``p_orth = p_sq − (a_t + b_t · vol_168h)``：只在同一时点截面的有效成员（≥ 4 且 vol 有方差）上回归，
    其余记 NaN。回归含截距，残差在该时点的有效成员上与 ``vol_168h`` 的样本相关恰为 0。"""
    values, vols, hours = np.asarray(p_sq, dtype=np.float64), np.asarray(vol, dtype=np.float64), np.asarray(hour_idx, dtype=np.int64)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if hours.size == 0:
        return out
    if bool((np.diff(hours) < 0).any()):
        raise ValueError("p33_orth_residual：行没有按决策时点升序排列")
    edges = np.flatnonzero(np.diff(hours)) + 1
    bounds = np.concatenate(([0], edges, [hours.size]))
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        p, v = values[a:b], vols[a:b]
        ok = np.isfinite(p) & np.isfinite(v)
        if int(ok.sum()) < 4:
            continue
        pv, vv = p[ok], v[ok]
        vm, pm = float(vv.mean()), float(pv.mean())
        dv = vv - vm
        sxx = float(np.dot(dv, dv))
        if not (np.isfinite(sxx) and sxx > 1e-12):
            continue
        slope = float(np.dot(dv, pv - pm) / sxx)
        intercept = pm - slope * vm
        out[a:b] = np.where(ok, p - (intercept + slope * v), np.nan)
    return out


def p33_orth_thresholds(p_orth: np.ndarray, fold_ids: np.ndarray, *, quantile: float = P33_ORTH_QUANTILE, min_tail: int = P33_ORTH_MIN_TAIL) -> dict[int, float | None]:
    """每折的 80% 分位阈值 τ_k：只用**严格更早各折**（fold < k）的有效残差（扩张窗、零前视）。

    ``p32_mlp_asym_ls`` 只落盘了样本外的 ``p_sq`` 与拟合段常数（拟合段逐行 ``p_sq`` 未落盘，零重训不可得），这里以更早各折样本外残差的
    80% 分位作拟合段 80% 分位的因果估计；首折没有更早样本时记 ``None``（冷启动：该折门控不触发）。"""
    values, folds = np.asarray(p_orth, dtype=np.float64), np.asarray(fold_ids)
    valid = np.isfinite(values)
    out: dict[int, float | None] = {}
    for k in sorted(int(v) for v in np.unique(folds)):
        earlier = valid & (folds < k)
        out[k] = float(np.quantile(values[earlier], quantile)) if int(earlier.sum()) >= min_tail else None
    return out


def p33_orth_factors(p_orth: np.ndarray, fold_ids: np.ndarray, thresholds: Mapping[int, float | None], *, kappa: float = P33_ORTH_KAPPA) -> np.ndarray:
    """逐行空头门控因子 ``f = 1 − κ · clip((p_orth − τ_k) / max(1 − τ_k, 1e-6), 0, 1)``（残差 NaN 或该折无阈值 → 1.0）；恒落在 ``[1 − κ, 1]``，只减不增。"""
    values, folds = np.asarray(p_orth, dtype=np.float64), np.asarray(fold_ids)
    out = np.ones(values.shape, dtype=np.float64)
    for k, tau in thresholds.items():
        if tau is None:
            continue
        mask = (folds == int(k)) & np.isfinite(values)
        if mask.any():
            g = np.clip((values[mask] - float(tau)) / max(1.0 - float(tau), 1e-6), 0.0, 1.0)
            out[mask] = 1.0 - kappa * g
    return out


def p33_gate_map(hour_idx: np.ndarray, symbol_idx: np.ndarray, factors: np.ndarray) -> dict[int, dict[int, float]]:
    """把逐行因子压成 ``{小时下标: {合约下标: factor}}``（只收 factor < 1 的行；同一 (时点, 合约) 重复即报错）。"""
    out: dict[int, dict[int, float]] = {}
    for h, j, f in zip(np.asarray(hour_idx).tolist(), np.asarray(symbol_idx).tolist(), np.asarray(factors).tolist(), strict=True):
        if float(f) < 1.0:
            part = out.setdefault(int(h), {})
            if int(j) in part:
                raise ValueError(f"p33_gate_map：({h}, {j}) 出现重复行")
            part[int(j)] = float(f)
    return out


def p33_short_exposure(dense: bt.DensePanel, fills: pl.DataFrame, ledger: pl.DataFrame, start_hour: int, end_hour: int) -> dict[str, float]:
    """实际逐小时净持仓的空头 / 多头敞口（名义 ÷ 权益）的均值与分位（由成交明细还原逐小时持仓）。"""
    rows = position_rows(dense, fills, start_hour, end_hour)
    equity = ledger["equity"].to_numpy().astype(np.float64)
    short = np.zeros(equity.size, dtype=np.float64)
    long_ = np.zeros(equity.size, dtype=np.float64)
    for qty, close in rows.values():
        neg = np.where(qty < 0.0, -qty * close, 0.0)
        pos = np.where(qty > 0.0, qty * close, 0.0)
        short += np.where(np.isfinite(neg), neg, 0.0)
        long_ += np.where(np.isfinite(pos), pos, 0.0)
    ok = equity > 0.0
    se = np.where(ok, short / np.where(ok, equity, 1.0), 0.0)
    le = np.where(ok, long_ / np.where(ok, equity, 1.0), 0.0)
    return {"mean_short": float(se.mean()), "mean_long": float(le.mean()), "p95_short": float(np.percentile(se, 95)), "mean_gross": float(se.mean() + le.mean())}


def _p33_replay(
    dense: bt.DensePanel, pools: Mapping[Any, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, levels: Mapping[str, bt.CostSpec], *,
    base_tag: str, start: Any, end: Any, btc_ret: Mapping[Any, float], phases: tuple[int, ...], shock_top_quantile: float,
    aux: Any, folds: Sequence[Any], regime_scale: Any, short_gate: Mapping[int, Mapping[int, float]] | None,
    start_hour: int, end_hour: int, keep_by_symbol: bool = False,
) -> dict[str, Any]:
    """阶段三十三的只读重放：逐档 ``run_backtest`` → ``evaluate(with_series=True)``（都带日收益），基准档另跑六时点相位；离散成交另取
    ``execution_stats``（含被拒名义占比）。返回每档评估、成交统计与（基准档的）账本 / 成交明细。"""
    out: dict[str, Any] = {"levels": {}, "stats": {}, "phases": {}}
    for tag, cost in levels.items():
        res = bt.run_backtest(
            dense, pools, preds, rules, cost, start=start, end=end, aux=aux, folds=folds, regime_scale=regime_scale, short_gate=short_gate,
        )
        out["levels"][tag] = bt.evaluate(res, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile, with_series=True)
        if res.execution is not None:
            stats = execution_stats(
                dense, res.ledger, res.fills, res.execution["events"], res.execution["counts"],
                min_notional=0.0, margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=res.execution.get("watch") if res.execution.get("watch") is not None else None,
                coverage=res.watch_coverage,
            )
            stats["rejected_share"] = stats["rejected"]["share_of_requested"]
            out["stats"][tag] = stats
            if keep_by_symbol and res.execution.get("by_symbol") is not None:
                out["levels"][tag]["by_symbol"] = res.execution["by_symbol"]
        if tag == base_tag:
            out["fills"], out["ledger"] = res.fills, res.ledger
            watch_frame = res.execution["watch"] if (res.execution is not None and res.execution.get("watch") is not None) else (
                ex.watch_frame(res.watch_rows) if res.watch_rows is not None else None)
            out["watch"] = exposure_watch_stats(watch_frame, res.watch_coverage)
    for hour in phases:
        res = bt.run_backtest(
            dense, pools, preds, rules, levels[base_tag], start=start, end=end, phase_hours=(hour,), aux=aux, folds=folds,
            regime_scale=regime_scale, short_gate=short_gate,
        )
        out["phases"][str(hour)] = bt.evaluate(res, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile)
    return out


def p33_members(root: Path, cell: Cell33, worlds: P32Worlds, world: ai.World, *, group: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """这一格在这一集成组上的最终预测（必要时 50–50 融合）与正交化挤空门控（K33-6）；返回 ``(成员, 登记, 门控)``。"""
    primary = worlds.members_for(cell.prediction_run, alt=False, world=world)[group]
    rows = np.asarray(primary["rows"])
    folds = np.asarray(primary["fold_ids"], dtype=np.int32)
    pred = np.asarray(primary["pred"], dtype=np.float64)
    table = world.table
    hours, symbols = table.hour_idx[rows], table.symbol_idx[rows]
    registry: dict[str, Any] = {"primary": cell.prediction_run, "sides": {}, "blend": None, "gate": None}
    gate_info: dict[str, Any] | None = None
    factors = np.ones(rows.size, dtype=np.float64)
    if cell.asym_gate:
        if cell.prediction_run != P33_ASYM_RUN:
            raise ValueError(f"{cell.id}：正交化挤空门控只定义在 {P33_ASYM_RUN} 的预测上")
        from .dataset import TABLE_FEATURES

        p_sq = worlds.squeeze_probs(P33_ASYM_RUN, alt=False, world=world)[group]["p_sq"]
        vol = np.asarray(table.tab[rows][:, TABLE_FEATURES.index("vol_168h")], dtype=np.float64)
        p_orth = p33_orth_residual(p_sq, vol, hours)
        thresholds = p33_orth_thresholds(p_orth, folds)
        factors = p33_orth_factors(p_orth, folds, thresholds)
        gate_info = {
            "row_p_sq": p_sq, "row_p_orth": p_orth, "row_vol": vol, "row_factors": factors,
            "thresholds": {str(k): (None if v is None else float(v)) for k, v in thresholds.items()},
        }
    if cell.blend:
        other = worlds.members_for(P33_LGBM_RUN, alt=False, world=world)[group]
        if not (np.array_equal(np.asarray(other["rows"]), rows) and np.array_equal(np.asarray(other["fold_ids"]), folds)):
            raise ValueError(f"{cell.id}：融合侧 {P33_LGBM_RUN} 组 {group} 的样本行与主侧不一致")
        kept, blended, stats = p32_blend_n(hours, [pred, np.asarray(other["pred"], dtype=np.float64)], [0.5, 0.5])
        rows, folds, pred = rows[kept], folds[kept], blended
        hours, symbols = table.hour_idx[rows], table.symbol_idx[rows]
        factors = factors[kept]
        registry["blend"] = stats
        registry["sides"] = {P33_LGBM_RUN: 0.5}
    gate_map = p33_gate_map(hours, symbols, factors) if cell.asym_gate else None
    if gate_info is not None:
        short_pred = pred < 0.0
        info = {key: value for key, value in gate_info.items() if not key.startswith("row_")}
        info.update({
            "quantile": P33_ORTH_QUANTILE, "kappa": P33_ORTH_KAPPA, "min_tail": P33_ORTH_MIN_TAIL,
            "n_rows": int(factors.size), "n_rows_gated": int((factors < 1.0).sum()), "share_rows_gated": float((factors < 1.0).mean()),
            "mean_factor_all": float(factors.mean()),
            "mean_factor_short_pred": float(factors[short_pred].mean()) if short_pred.any() else None,
            "rule": "逐时点截面 OLS 残差（成员 ≥ 4）；每折 τ_k = 更早各折有效残差 80% 分位（扩张窗、严格因果），首折不触发；"
                    "f = 1 − 0.75 · clip((p_orth − τ_k)/(1 − τ_k), 0, 1) 乘在去均值后的空头初始权重上（只减不增）",
        })
        gate_info = info
        registry["gate"] = info
    member = {"rows": rows, "pred": pred, "fold_ids": folds, "gate": gate_map}
    return member, registry, gate_info


def p33_rank_ic(table: Any, rows: np.ndarray, pred: np.ndarray, fold_ids: np.ndarray) -> float | None:
    """该组最终预测对 24H 标签的样本外 RankIC（均值的均值；与流水线同一口径）。"""
    diag = ai._diagnostics(table, rows, pred, fold_ids)
    value = diag["global"]["rank_ic"]["mean_rank_ic"]
    return None if value is None or not np.isfinite(value) else float(value)


def p33_run_cell(root: Path, cell: Cell33, worlds: P32Worlds, *, log: Callable[[str], None] = print, control_scales: Mapping[str, float] | None = None) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个阶段三十三零重训格：连续数量（全部费率档 + 六时点相位）+ 逐资金档的币安逐币过滤器（全部费率档）。

    ``control_scales`` 只给空头敞口匹配对照格用：``{组: short_weight_scale}``。"""
    started = time.perf_counter()
    cfg = yaml.safe_load((root / cell.rules_source).read_text(encoding="utf-8"))
    params = ai.load_params({**cfg, "run": {**cfg["run"], "name": cell.id}}, run_id=cell.id)
    world = worlds.world(params)
    base_rules = p33_rules(root, cell)
    base_tag = P33_PRIMARY
    tiers = tuple(cell.tiers)
    levels = p33_levels(tiers)
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = None if cell.regime == REGIME_OFF else worlds.regime_of(cell.regime, world)
    groups = cell.groups or P33_GROUPS  # 修订 01 Part B P2：循环遍历格声明的 groups（缺省全部三组）
    unknown = [group for group in groups if group not in P33_GROUPS]
    if unknown:
        raise ValueError(f"{cell.id} 声明了未登记的集成组 {unknown}（登记的是 {P33_GROUPS}）")
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P33_STAGE, "track": cell.track, "label": cell.label or None, "prediction_run": cell.prediction_run,
        "rules_source": cell.rules_source, "primary_tag": base_tag,
        "tier": {"entry": base_rules.entry_thresh, "exit": base_rules.exit_thresh, "deadband": base_rules.rebalance_deadband},
        "switches": {key: getattr(base_rules, key) for key in SWITCH_KEYS},
        "cost": {"base_tag": base_tag, "fee_one_way": levels[base_tag].fee_one_way, "levels": list(tiers)},
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "rules": _rules_dict(base_rules), "groups": {}, "constrained": {}, "rank_ic": {}, "orth": {},
        "path_switch": {"resize_fraction": base_rules.resize_fraction, "regime_scale_mode": base_rules.regime_scale_mode, "regime_defillama_lag": int(base_rules.regime_defillama_lag),
                        "exclude_top_adv_k": base_rules.exclude_top_adv_k, "short_weight_scale": float(base_rules.short_weight_scale), "signal_mode": base_rules.signal_mode},
        "gate": None, "control_of": cell.control_of,
    }
    if cell.control_of is not None:
        summary["control_scales"] = {group: float((control_scales or {}).get(group, 1.0)) for group in groups}
    details: dict[str, pl.DataFrame] = {}
    n_rows = 0
    for group in groups:
        member, registry, gate_info = p33_members(root, cell, worlds, world, group=group)
        rows, pred, folds = member["rows"], member["pred"], member["fold_ids"]
        n_rows += int(rows.size)
        rules = base_rules
        if cell.control_of is not None:
            rules = dataclasses.replace(base_rules, short_weight_scale=float(summary["control_scales"][group]))
        preds = dg.predictions_of(world, member)
        replayed = _p33_replay(
            world.dense, world.universe.pools, preds, rules, levels, base_tag=base_tag, start=world.oos_start, end=world.oos_end,
            btc_ret=world.btc_ret, phases=bt.PHASE_HOURS if cell.phases else (), shock_top_quantile=params.shock_top_quantile,
            aux=world.aux, folds=world.folds, regime_scale=regime_scale, short_gate=member["gate"], start_hour=start_hour, end_hour=end_hour,
        )
        for level in replayed["levels"].values():
            level["turnover_annual"] = 12.0 * float(level["turnover"]["monthly_one_way_turnover"]) / float(rules.initial_equity)
            level["traded_multiple"] = float(level["turnover"]["one_way_traded_multiple"]) / float(rules.initial_equity)
            level.pop("execution", None)  # 逐档的 execution 块不重复进汇总：成交统计统一放 groups[组]["execution"][档]
        if "regime" in replayed:
            summary["regime"] = {"mode": cell.regime, "code": bt.REGIME_CODE[cell.regime], "defillama_lag": 1, "rule": bt.REGIME_RULE, **replayed["regime"]}
        exposure = p33_short_exposure(world.dense, replayed["fills"], replayed["ledger"], start_hour, end_hour)
        summary["groups"][group] = {
            "levels": replayed["levels"], "phases": replayed["phases"], "exposure": exposure, "watch": replayed["watch"],
            "execution": {tag: {k: v for k, v in stats.items() if k != "by_symbol"} for tag, stats in replayed["stats"].items()},
            "rank_ic": p33_rank_ic(world.table, rows, pred, folds),
            "blend": registry.get("blend"),
        }
        if gate_info is not None:
            summary["orth"][group] = gate_info
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        if cell.capitals:
            for capital in cell.capitals:
                rules_c = dataclasses.replace(rules, initial_equity=float(capital), exchange_filter_profile=P33_FILTER_PROFILE)
                rep_c = _p33_replay(
                    world.dense, world.universe.pools, preds, rules_c, levels, base_tag=base_tag, start=world.oos_start, end=world.oos_end,
                    btc_ret=world.btc_ret, phases=(), shock_top_quantile=params.shock_top_quantile, aux=world.aux, folds=world.folds,
                    regime_scale=regime_scale, short_gate=member["gate"], start_hour=start_hour, end_hour=end_hour,
                    keep_by_symbol=(capital == min(cell.capitals)),
                )
                for level in rep_c["levels"].values():
                    level["turnover_annual"] = 12.0 * float(level["turnover"]["monthly_one_way_turnover"]) / float(capital)
                    level["traded_multiple"] = float(level["turnover"]["one_way_traded_multiple"]) / float(capital)
                    level.pop("execution", None)
                cap_block = summary["constrained"].setdefault(str(capital), {"profile": P33_FILTER_PROFILE, "capital": float(capital), "groups": {}})
                cap_block["groups"][group] = {
                    "levels": rep_c["levels"],
                    "execution": {tag: {k: v for k, v in stats.items() if k != "by_symbol"} for tag, stats in rep_c["stats"].items()},
                    "exposure": p33_short_exposure(world.dense, rep_c["fills"], rep_c["ledger"], start_hour, end_hour),
                }
                if capital == min(cell.capitals):
                    details[f"fills_{group}_k{capital}"], details[f"ledger_{group}_k{capital}"] = rep_c["fills"], rep_c["ledger"]
        log(f"  {group}: 0.08% 净夏普 {replayed['levels'][base_tag]['metrics']['sharpe']:.4f}；Maker_002 {replayed['levels']['maker_002']['metrics']['sharpe']:.4f}；RankIC {summary['groups'][group]['rank_ic']}")
    summary["n_rows"] = int(n_rows)
    summary["sources"] = {"sha256": {k: dict(v) for k, v in worlds.source_sha.items()}}
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def p33_cell_markdown(summary: Mapping[str, Any]) -> str:
    base = P33_PRIMARY
    lines = [
        f"# 阶段三十三 Track {summary['track'].upper()} 格 `{summary['cell']}`", "",
        f"- {summary.get('label') or ''}；预测来源 `{summary['prediction_run']}`；规则来源 `{summary['rules_source']}`",
        f"- 窗口 {summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；"
        f"路径开关 {summary['path_switch']}", "",
        "| 集成组 | 0.08% | 0.15% | 0.03% Maker | 0.02% VIP0 Maker | MDD（0.08%） | 年化换手（0.08%） | RankIC |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, block in summary["groups"].items():
        lv = block["levels"]
        rank_ic = "—" if block.get("rank_ic") is None else f"{block['rank_ic']:.4f}"
        lines.append(
            f"| {group} | {lv[base]['metrics']['sharpe']:.4f} | {lv['0.1500%']['metrics']['sharpe']:.4f} | {lv['maker']['metrics']['sharpe']:.4f} | "
            f"{lv['maker_002']['metrics']['sharpe']:.4f} | {lv[base]['metrics']['max_drawdown']:.2%} | {lv[base]['turnover_annual']:.1f}× | {rank_ic} |"
        )
    for capital, block in summary.get("constrained", {}).items():
        lines += ["", f"资金档 {int(float(capital)):,} U · {block['profile']}（逐币最小名义 / 步长过滤）：", "",
                  "| 集成组 | 0.08% | 0.15% | 0.03% Maker | 0.02% VIP0 Maker | 被拒名义占比（0.08%） | 被拒名义占比（Maker_002） |",
                  "|:---|---:|---:|---:|---:|---:|---:|"]
        for group, gb in block["groups"].items():
            lv = gb["levels"]
            s0 = gb["execution"].get(base, {}).get("rejected_share")
            sm = gb["execution"].get("maker_002", {}).get("rejected_share")
            fmt = lambda v: "—" if v is None else f"{v:.2%}"  # noqa: E731
            lines.append(
                f"| {group} | {lv[base]['metrics']['sharpe']:.4f} | {lv['0.1500%']['metrics']['sharpe']:.4f} | {lv['maker']['metrics']['sharpe']:.4f} | "
                f"{lv['maker_002']['metrics']['sharpe']:.4f} | {fmt(s0)} | {fmt(sm)} |"
            )
    if summary.get("orth"):
        lines += ["", "正交化挤空门控（K33-6）逐组阈值与平均因子："]
        for group, info in summary["orth"].items():
            lines.append(f"- {group}: 门槛 {info['thresholds']}；被门控行 {info['n_rows_gated']}（{info['share_rows_gated']:.1%}）；空头预测行平均因子 {info.get('mean_factor_short_pred')}")
    lines += ["", f"- 只读重放、零重训；耗时 {summary['elapsed_sec']:.1f} 秒。", ""]
    return "\n".join(lines)


def p33_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cell = p33_find_cell(str(summary["cell"]))
    cfg = yaml.safe_load((root / cell.rules_source).read_text(encoding="utf-8"))
    cfg = {**cfg, "run": {**cfg["run"], "name": cell.id}}
    resolved = yaml.safe_load(ai.snapshot(cfg, ai.load_params(cfg, run_id=cell.id)))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "label", "prediction_run", "rules_source", "primary_tag", "path_switch")}
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p33_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """阶段三十三格落盘（修订 01 Part B P0-3：写格锁 + 同文件系统临时目录 + 原子切换 + 明细哈希进完成标记，见 :func:`write_cell_atomic`）；
    已落盘的格拒绝覆写。"""
    cell = p33_find_cell(str(summary["cell"]))
    runs = root / cell.directory / str(summary["cell"])
    detail = root / cell.detail_dir / str(summary["cell"])
    return write_cell_atomic(root, runs, detail, summary, details, p33_cell_markdown(summary), snapshot)


def p33_land_cell(root: Path, cell: Cell33, worlds: P32Worlds, *, log: Callable[[str], None] = print, control_scales: Mapping[str, float] | None = None) -> Path:
    log(f"[{cell.id}] Track {cell.track} 预测 {cell.prediction_run} 开关 exclude_top_adv_k={cell.exclude_top_adv_k} short={cell.short_weight_scale} n_eff={cell.n_eff} "
        f"gate={cell.asym_gate} blend={cell.blend} control_of={cell.control_of} signal={cell.signal_mode}")
    summary, details = p33_run_cell(root, cell, worlds, log=log, control_scales=control_scales)
    return p33_write_cell(worlds.out_root, summary, details, p33_cell_snapshot(root, summary))


def p33_summary_path(root: Path, cell: Cell33) -> Path:
    return root / cell.directory / cell.id / "summary.json"


def p33_load_summary(root: Path, cell: Cell33) -> dict[str, Any]:
    return json.loads(p33_summary_path(root, cell).read_text(encoding="utf-8"))


# ======================================================================================
# 阶段三十四（docs/PHASE34_REGISTER.md 口径 K34-2 / K34-5；docs/phase34_matrix.yaml）：
#   Track 1A 千 U 执行五格（因果可执行预算守卫）+ Track 2 四个零重训融合格；全部经 write_cell_atomic 落盘
# ======================================================================================
P34_EXEC_DIR = "reports/indep_ai/phase34_smallcap_exec/runs"
P34_EXEC_DETAIL = f"{LOCAL_ROOT}/p34_smallcap_exec_cells"
P34_ORTH_DIR = "reports/indep_ai/phase34_orth_ai/runs"
P34_ORTH_DETAIL = f"{LOCAL_ROOT}/p34_orth_ai_cells"
P34_STAGE = ai.STAGE_P34
P34_PRIMARY = "0.0800%"
P34_TIERS: tuple[str, ...] = ("0.0800%", "maker_002")  # 0.08% Taker / 0.02% VIP0 触价 Maker（矩阵 track1_smallcap_exec.tiers）
P34_PROFILE, P34_PROFILE_U10 = "binance_usdm", "binance_usdm_u10"
P34_GROUPS: tuple[str, ...] = P33_GROUPS
P34_EXEC_RUN = P33_BLEND_RUN  # p23_blend_base_v2_r1（REGIME_D 的预测来源）
P34_ORTH_CONT_TIERS: tuple[str, ...] = ("0.0800%", "0.1500%", "maker_002")  # Track 2 融合格连续数量费率档：矩阵登记的两档 + 分支 A ③ 的 0.15% 压力档（登记解释 5.3）


def p34_cont_tiers(cell: Cell34) -> tuple[str, ...]:
    """一个格**连续数量**回放的费率档：exec 格与受限档同一套（矩阵 ``tiers``）；orth 融合格另带 ``0.1500%`` 压力档（``K_ORTH34_BRANCH_A`` ③ 的判定读数，
    受限资金档仍是矩阵登记的两档——登记解释 5.3）。"""
    return P34_ORTH_CONT_TIERS if cell.track == "orth" else tuple(cell.tiers)


@dataclass(frozen=True)
class Cell34:
    """阶段三十四的一个零重训格：全部开关默认关闭，只在规则来源配置上机械替换给定值（零调参）。

    ``track == "exec"``：Track 1A 千 U 执行格（单一预测来源 + 可选 ``affordability_mode`` / ``exclude_top_adv_k`` / 慢入快出）；
    ``track == "orth"``：Track 2 融合格（``sources`` = [(运行名, 权重), ...]，每个决策时点各侧截面 Z-score 后加权；规则 = REGIME_D）。
    受限资金档 = ``capitals × binance_usdm`` ∪ ``u10_capitals × binance_usdm_u10``。"""

    id: str
    track: str  # "exec" | "orth"
    prediction_run: str = P34_EXEC_RUN
    sources: tuple[tuple[str, float], ...] = ()
    rules_source: str = P32_RULES_CONFIG
    regime: str = REGIME_DEFENSIVE
    resize_fraction: float | None = 0.5
    resize_reduce_fraction: float | None = None
    open_fraction: float | None = None
    affordability_mode: str | None = None
    exclude_top_adv_k: int = 0
    capitals: tuple[int, ...] = ()
    u10_capitals: tuple[int, ...] = ()
    tiers: tuple[str, ...] = P34_TIERS
    phases: bool = True
    label: str = ""
    gate_branch: str = ""

    @property
    def directory(self) -> str:
        return P34_EXEC_DIR if self.track == "exec" else P34_ORTH_DIR

    @property
    def detail_dir(self) -> str:
        return P34_EXEC_DETAIL if self.track == "exec" else P34_ORTH_DETAIL

    @property
    def constrained(self) -> tuple[tuple[int, str], ...]:
        """登记的资金档 × 过滤器档案 ``[(资金, 档案), ...]``（按 (资金, 档案名) 排序，确定性）。"""
        return tuple(sorted({(int(capital), P34_PROFILE) for capital in self.capitals} | {(int(capital), P34_PROFILE_U10) for capital in self.u10_capitals}))

    @staticmethod
    def key(capital: int, profile: str) -> str:
        return f"{int(capital)}_{profile}"


def p34_cells() -> list[Cell34]:
    """Track 1A 五格 + Track 2 四个融合格（docs/phase34_matrix.yaml 的 ai_cells / derived_blend_cells，逐项相同）。"""
    reg = dict(regime=REGIME_DEFENSIVE, resize_fraction=0.5)
    return [
        Cell34("p34_exec_base", "exec", capitals=(1000, 2000, 3000), u10_capitals=(1000,), label="REGIME_D 对照（连续 + 千 U 币安过滤，守卫关闭）", **reg),
        Cell34("p34_exec_ex_btc1", "exec", exclude_top_adv_k=1, capitals=(1000, 2000, 3000), u10_capitals=(1000,), label="REGIME_D + exclude_top_adv_k=1（静态只剔 BTC）", **reg),
        Cell34("p34_exec_skip_u", "exec", affordability_mode=bt.AFFORD_SKIP, capitals=(1000, 2000, 3000, 10000), u10_capitals=(1000,),
               label="REGIME_D + skip_unaffordable（含 $10k BTC 自动恢复档）", **reg),
        Cell34("p34_exec_realloc_u", "exec", affordability_mode=bt.AFFORD_REALLOC, capitals=(1000, 2000, 3000, 10000), u10_capitals=(1000,),
               label="REGIME_D + skip_and_reallocate（含 $10k BTC 自动恢复档）", **reg),
        Cell34("p34_exec_sifo_skip_u", "exec", affordability_mode=bt.AFFORD_SKIP, open_fraction=0.5, resize_reduce_fraction=0.5, capitals=(1000, 2000, 3000), u10_capitals=(1000,),
               label="慢入快出（open_fraction 0.5 / D 0.5 / 同向减仓 0.5）+ skip_unaffordable", **reg),
        Cell34("p34_blend_36d_res_regd", "orth", sources=(("p34_lgbm_36d_res", 0.50), ("p34_mlp_36d_res", 0.50)), capitals=(1000, 2000), gate_branch="A",
               label="50% LGBM 36d + 50% MLP 36d（cs_residual）+ R0_DEF + D 0.50", **reg),
        Cell34("p34_blend_36d_vorth_regd", "orth", sources=(("p34_lgbm_36d_vorth", 0.50), ("p34_mlp_36d_vorth", 0.50)), capitals=(1000, 2000), gate_branch="B_standalone",
               label="50% LGBM 36d + 50% MLP 36d（cs_vol_orth）+ R0_DEF + D 0.50", **reg),
        Cell34("p34_blend_regd_vorth_7030", "orth", sources=((P34_EXEC_RUN, 0.70), ("p34_lgbm_36d_vorth", 0.15), ("p34_mlp_36d_vorth", 0.15)), capitals=(1000, 2000), gate_branch="B_overlay",
               label="70% BL_28_R1 + 30% 36d vorth 融合 + R0_DEF + D 0.50", **reg),
        Cell34("p34_blend_36d_res_vorth_7030", "orth", sources=(("p34_lgbm_36d_res", 0.35), ("p34_mlp_36d_res", 0.35), ("p34_lgbm_36d_vorth", 0.15), ("p34_mlp_36d_vorth", 0.15)),
               capitals=(1000, 2000), gate_branch="diagnostic", label="70% 36d res 融合 + 30% 36d vorth 融合 + R0_DEF + D 0.50", **reg),
    ]


def p34_find_cell(cell_id: str) -> Cell34:
    for cell in p34_cells():
        if cell.id == cell_id:
            return cell
    raise KeyError(f"格 {cell_id!r} 不在阶段三十四的格清单里")


def p34_rules(root: Path, cell: Cell34) -> bt.TradingRules:
    """这一格**连续数量**回放实际使用的全部交易规则：规则来源配置 + Regime / D / 格声明的开关 + 统一 P0 基线。

    连续路径没有逐币过滤器、守卫无从判定最小可执行名义，所以这里的 ``affordability_mode`` 恒为 None；受限资金档的规则由
    :func:`p34_constrained_rules` 在它之上换 ``initial_equity`` / ``exchange_filter_profile`` / ``affordability_mode``。"""
    rules = ai.load_params(yaml.safe_load((root / cell.rules_source).read_text(encoding="utf-8")), run_id=cell.id).rules
    rules = dataclasses.replace(rules, regime_scale_mode=cell.regime, regime_defillama_lag=1, resize_fraction=cell.resize_fraction, execution_watch=True)
    if cell.exclude_top_adv_k:
        rules = dataclasses.replace(rules, exclude_top_adv_k=int(cell.exclude_top_adv_k))
    if cell.resize_reduce_fraction is not None:
        rules = dataclasses.replace(rules, resize_reduce_fraction=float(cell.resize_reduce_fraction))
    if cell.open_fraction is not None:
        rules = dataclasses.replace(rules, open_fraction=float(cell.open_fraction))
    if not (rules.deadband_post_scale and rules.order_risk_review and rules.order_review_conservative):
        raise ValueError(f"{cell.id}：统一 P0 执行基线没有全部打开（deadband_post_scale / order_risk_review / order_review_conservative）")
    return rules


def p34_constrained_rules(rules: bt.TradingRules, cell: Cell34, capital: int, profile: str) -> bt.TradingRules:
    """受限资金档的规则：连续规则 + ``initial_equity`` + 逐币档案 + 格声明的守卫模式（守卫关闭时 ``affordability_mode=None`` 逐字节同阶段三十三的受限格）。"""
    return dataclasses.replace(rules, initial_equity=float(capital), exchange_filter_profile=profile, affordability_mode=cell.affordability_mode)


def p34_members(root: Path, cell: Cell34, worlds: P32Worlds, world: ai.World, *, group: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """这一格在这一集成组上的最终预测与登记：exec 格是单一来源；orth 格按 ``sources`` 做固定权重的截面 Z-score 融合（:func:`p32_blend_n`，零搜索）。"""
    if cell.track == "exec":
        primary = worlds.members_for(cell.prediction_run, alt=False, world=world)[group]
        rows, folds = np.asarray(primary["rows"]), np.asarray(primary["fold_ids"], dtype=np.int32)
        registry: dict[str, Any] = {"primary": cell.prediction_run, "sides": {}, "blend": None}
        return {"rows": rows, "pred": np.asarray(primary["pred"], dtype=np.float64), "fold_ids": folds, "gate": None}, registry
    parts = [worlds.members_for(run, alt=False, world=world)[group] for run, _ in cell.sources]
    rows = np.asarray(parts[0]["rows"])
    folds = np.asarray(parts[0]["fold_ids"], dtype=np.int32)
    for (run, _), part in zip(cell.sources, parts, strict=True):
        if not (np.array_equal(np.asarray(part["rows"]), rows) and np.array_equal(np.asarray(part["fold_ids"]), folds)):
            raise ValueError(f"{cell.id}：融合来源 {run} 组 {group} 的样本行与 {cell.sources[0][0]} 不一致")
    kept, blended, stats = p32_blend_n(world.table.hour_idx[rows], [np.asarray(part["pred"], dtype=np.float64) for part in parts], [weight for _, weight in cell.sources])
    registry = {
        "primary": cell.sources[0][0], "sides": {run: weight for run, weight in cell.sources[1:]}, "blend": stats,
        "sources": [{"run": run, "weight": weight} for run, weight in cell.sources],
    }
    return {"rows": rows[kept], "pred": blended, "fold_ids": folds[kept], "gate": None}, registry


def _p34_replay(
    dense: bt.DensePanel, pools: Mapping[Any, Sequence[str]], preds: bt.Predictions, rules: bt.TradingRules, levels: Mapping[str, bt.CostSpec], *,
    base_tag: str, start: Any, end: Any, btc_ret: Mapping[Any, float], phases: tuple[int, ...], shock_top_quantile: float,
    aux: Any, folds: Sequence[Any], regime_scale: Any, start_hour: int, end_hour: int, keep_by_symbol: bool = False,
) -> dict[str, Any]:
    """阶段三十四的只读重放（与 :func:`_p33_replay` 同构，另带守卫登记）：逐档 ``run_backtest`` → ``evaluate(with_series=True)``，基准档另跑六时点相位；
    离散成交另取 ``execution_stats``（含被拒名义占比）；守卫开启时另取逐笔事件表（``afford[档]``）。"""
    out: dict[str, Any] = {"levels": {}, "stats": {}, "phases": {}, "afford": {}}
    for tag, cost in levels.items():
        res = bt.run_backtest(dense, pools, preds, rules, cost, start=start, end=end, aux=aux, folds=folds, regime_scale=regime_scale)
        out["levels"][tag] = bt.evaluate(res, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile, with_series=True)
        if res.execution is not None:
            stats = execution_stats(
                dense, res.ledger, res.fills, res.execution["events"], res.execution["counts"],
                min_notional=0.0, margin_simulated=rules.margin_rate is not None, start_hour=start_hour, end_hour=end_hour,
                watch=res.execution.get("watch") if res.execution.get("watch") is not None else None,
                coverage=res.watch_coverage,
            )
            stats["rejected_share"] = stats["rejected"]["share_of_requested"]
            out["stats"][tag] = stats
            if keep_by_symbol and res.execution.get("by_symbol") is not None:
                out["levels"][tag]["by_symbol"] = res.execution["by_symbol"]
        if res.affordability is not None:
            out["afford"][tag] = res.affordability["events"]
        if tag == base_tag:
            out["fills"], out["ledger"] = res.fills, res.ledger
            watch_frame = res.execution["watch"] if (res.execution is not None and res.execution.get("watch") is not None) else (
                ex.watch_frame(res.watch_rows) if res.watch_rows is not None else None)
            out["watch"] = exposure_watch_stats(watch_frame, res.watch_coverage)
    for hour in phases:
        res = bt.run_backtest(
            dense, pools, preds, rules, levels[base_tag], start=start, end=end, phase_hours=(hour,), aux=aux, folds=folds, regime_scale=regime_scale,
        )
        out["phases"][str(hour)] = bt.evaluate(res, btc_ret=btc_ret, shock_top_quantile=shock_top_quantile)
    return out


def _p34_turnover(level: dict[str, Any], capital: float) -> None:
    level["turnover_annual"] = 12.0 * float(level["turnover"]["monthly_one_way_turnover"]) / capital
    level["traded_multiple"] = float(level["turnover"]["one_way_traded_multiple"]) / capital
    level.pop("execution", None)


def p34_residual_hours(level: Mapping[str, Any]) -> int:
    """这一档逐币残仓小时之和（``by_symbol[*].residual_hours``；没有逐币统计时抛错，不默认填 0）。"""
    by_symbol = level.get("by_symbol")
    if not by_symbol:
        raise ValueError("这一档没有逐币统计 by_symbol（残仓小时无从核验）")
    return int(sum(int(item["residual_hours"]) for item in by_symbol.values()))


def _p34_detail_tag(tag: str) -> str:
    return tag.replace("%", "").replace(".", "")


def p34_run_cell(root: Path, cell: Cell34, worlds: P32Worlds, *, log: Callable[[str], None] = print) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """按登记重放一个阶段三十四零重训格：连续数量（登记费率档 + 六时点相位）+ 逐 (资金档, 档案) 的币安逐币过滤器（登记费率档；守卫按格声明开关）。"""
    started = time.perf_counter()
    cfg = yaml.safe_load((root / cell.rules_source).read_text(encoding="utf-8"))
    params = ai.load_params({**cfg, "run": {**cfg["run"], "name": cell.id}}, run_id=cell.id)
    world = worlds.world(params)
    rules = p34_rules(root, cell)
    base_tag = P34_PRIMARY
    tiers = tuple(cell.tiers)
    cont_tiers = p34_cont_tiers(cell)
    levels, cont_levels = p33_levels(tiers), p33_levels(cont_tiers)
    start_hour, end_hour = world.dense.hour_index(world.oos_start), world.dense.hour_index(world.oos_end)
    regime_scale = None if cell.regime == REGIME_OFF else worlds.regime_of(cell.regime, world)
    cost_block: dict[str, Any] = {"base_tag": base_tag, "fee_one_way": cont_levels[base_tag].fee_one_way, "levels": list(cont_tiers)}
    if cont_tiers != tiers:
        cost_block["constrained_levels"] = list(tiers)  # 只有连续与受限费率档不同的格（orth 融合格）才登记这一键；exec 格的汇总结构与已落盘的逐键相同
    summary: dict[str, Any] = {
        "cell": cell.id, "stage": P34_STAGE, "track": cell.track, "label": cell.label or None, "prediction_run": cell.prediction_run,
        "sources": [{"run": run, "weight": weight} for run, weight in cell.sources] or None, "rules_source": cell.rules_source, "primary_tag": base_tag,
        "tier": {"entry": rules.entry_thresh, "exit": rules.exit_thresh, "deadband": rules.rebalance_deadband},
        "switches": {key: getattr(rules, key) for key in SWITCH_KEYS},
        "cost": cost_block,
        "window": {"start": world.oos_start.isoformat(), "end": world.oos_end.isoformat(), "n_days": int((end_hour - start_hour + 1) // 24), "n_folds": len(world.folds)},
        "rules": _rules_dict(rules), "groups": {}, "constrained": {}, "rank_ic": {},
        "path_switch": {"resize_fraction": rules.resize_fraction, "resize_reduce_fraction": rules.resize_reduce_fraction, "open_fraction": rules.open_fraction,
                        "regime_scale_mode": rules.regime_scale_mode, "regime_defillama_lag": int(rules.regime_defillama_lag),
                        "exclude_top_adv_k": rules.exclude_top_adv_k, "affordability_mode": cell.affordability_mode},
        "constrained_plan": [{"capital": capital, "profile": profile, "affordability_mode": cell.affordability_mode} for capital, profile in cell.constrained],
        "gate_branch": cell.gate_branch or None,
    }
    details: dict[str, pl.DataFrame] = {}
    n_rows = 0
    for group in P34_GROUPS:
        member, registry = p34_members(root, cell, worlds, world, group=group)
        rows, pred, folds = member["rows"], member["pred"], member["fold_ids"]
        n_rows += int(rows.size)
        preds = dg.predictions_of(world, member)
        replayed = _p34_replay(
            world.dense, world.universe.pools, preds, rules, cont_levels, base_tag=base_tag, start=world.oos_start, end=world.oos_end,
            btc_ret=world.btc_ret, phases=bt.PHASE_HOURS if cell.phases else (), shock_top_quantile=params.shock_top_quantile,
            aux=world.aux, folds=world.folds, regime_scale=regime_scale, start_hour=start_hour, end_hour=end_hour,
        )
        for level in replayed["levels"].values():
            _p34_turnover(level, float(rules.initial_equity))
        summary["groups"][group] = {
            "levels": replayed["levels"], "phases": replayed["phases"], "exposure": p33_short_exposure(world.dense, replayed["fills"], replayed["ledger"], start_hour, end_hour),
            "watch": replayed["watch"], "execution": {tag: {k: v for k, v in stats.items() if k != "by_symbol"} for tag, stats in replayed["stats"].items()},
            "rank_ic": p33_rank_ic(world.table, rows, pred, folds), "blend": registry.get("blend"),
        }
        details[f"ledger_{group}"], details[f"fills_{group}"] = replayed["ledger"], replayed["fills"]
        for capital, profile in cell.constrained:
            rules_c = p34_constrained_rules(rules, cell, capital, profile)
            rep_c = _p34_replay(
                world.dense, world.universe.pools, preds, rules_c, levels, base_tag=base_tag, start=world.oos_start, end=world.oos_end,
                btc_ret=world.btc_ret, phases=(), shock_top_quantile=params.shock_top_quantile, aux=world.aux, folds=world.folds,
                regime_scale=regime_scale, start_hour=start_hour, end_hour=end_hour, keep_by_symbol=True,
            )
            for level in rep_c["levels"].values():
                _p34_turnover(level, float(capital))
            key = Cell34.key(capital, profile)
            cap_block = summary["constrained"].setdefault(key, {"profile": profile, "capital": float(capital), "affordability_mode": cell.affordability_mode, "groups": {}})
            cap_block["groups"][group] = {
                "levels": rep_c["levels"],
                "execution": {tag: {k: v for k, v in stats.items() if k != "by_symbol"} for tag, stats in rep_c["stats"].items()},
                "exposure": p33_short_exposure(world.dense, rep_c["fills"], rep_c["ledger"], start_hour, end_hour),
                "affordability_guard": {tag: rep_c["levels"][tag].get("affordability_guard") for tag in tiers},
                "residual_hours": {tag: p34_residual_hours(rep_c["levels"][tag]) for tag in tiers},
            }
            details[f"fills_{group}_k{key}"], details[f"ledger_{group}_k{key}"] = rep_c["fills"], rep_c["ledger"]
            for tag, frame in rep_c["afford"].items():
                details[f"afford_{group}_k{key}_{_p34_detail_tag(tag)}"] = frame
        log(f"  {group}: 0.08% 净夏普 {replayed['levels'][base_tag]['metrics']['sharpe']:.4f}；Maker_002 {replayed['levels']['maker_002']['metrics']['sharpe']:.4f}；RankIC {summary['groups'][group]['rank_ic']}")
    summary["n_rows"] = int(n_rows)
    summary["sources_sha256"] = {k: dict(v) for k, v in worlds.source_sha.items()}
    summary["elapsed_sec"] = time.perf_counter() - started
    return summary, details


def _p34_fmt(value: Any) -> str:
    return "—" if value is None else f"{value:.2%}"


def p34_cell_markdown(summary: Mapping[str, Any]) -> str:
    base = P34_PRIMARY
    stress = (next(iter(summary["groups"].values()), None) or {}).get("levels", {}).get("0.1500%")
    head = "| 集成组 | 0.08% |" + (" 0.15% 压力档 |" if stress is not None else "") + " 0.02% VIP0 Maker | MDD（0.08%） | 年化换手（0.08%） | RankIC |"
    lines = [
        f"# 阶段三十四 {summary['track']} 格 `{summary['cell']}`", "",
        f"- {summary.get('label') or ''}；预测来源 `{summary['prediction_run']}`" + (f"；融合 {[(s['run'], s['weight']) for s in summary['sources']]}" if summary.get('sources') else "")
        + f"；规则来源 `{summary['rules_source']}`",
        f"- 窗口 {summary['window']['start'][:10]} ~ {summary['window']['end'][:10]}（{summary['window']['n_days']} 天，{summary['window']['n_folds']} 折）；路径开关 {summary['path_switch']}", "",
        head,
        "|:---|" + "|".join(["---:"] * (head.count("|") - 2)) + "|",
    ]
    for group, block in summary["groups"].items():
        lv = block["levels"]
        rank_ic = "—" if block.get("rank_ic") is None else f"{block['rank_ic']:.4f}"
        stress_cell = f" {lv['0.1500%']['metrics']['sharpe']:.4f} |" if "0.1500%" in lv else ""
        lines.append(
            f"| {group} | {lv[base]['metrics']['sharpe']:.4f} |{stress_cell} {lv['maker_002']['metrics']['sharpe']:.4f} | {lv[base]['metrics']['max_drawdown']:.2%} | {lv[base]['turnover_annual']:.1f}× | {rank_ic} |"
        )
    for key, block in summary.get("constrained", {}).items():
        lines += ["", f"资金档 `{key}` · {int(block['capital']):,} U · {block['profile']} · 守卫 `{block['affordability_mode']}`：", "",
                  "| 集成组 | 0.08% | 0.02% VIP0 Maker | 被拒名义占比（0.08%） | 残仓小时（0.08%） | 跳过新开 / 降级反手 / 抑制调仓 / 二遍抑制 | 再分配名义 |",
                  "|:---|---:|---:|---:|---:|---:|---:|"]
        for group, gb in block["groups"].items():
            lv = gb["levels"]
            guard = gb["affordability_guard"].get(base) or {}
            counts = guard.get("counts") or {}
            lines.append(
                f"| {group} | {lv[base]['metrics']['sharpe']:.4f} | {lv['maker_002']['metrics']['sharpe']:.4f} | {_p34_fmt(gb['execution'].get(base, {}).get('rejected_share'))} | "
                f"{gb['residual_hours'][base]} | {counts.get('n_skip_open', 0)} / {counts.get('n_degrade_reverse', 0)} / {counts.get('n_skip_resize', 0)} / {counts.get('n_late_suppress', 0)} | "
                f"{guard.get('reallocated_notional', 0.0):.2f} |"
            )
    lines += ["", f"- 只读重放、零重训；耗时 {summary['elapsed_sec']:.1f} 秒。", ""]
    return "\n".join(lines)


def p34_cell_snapshot(root: Path, summary: Mapping[str, Any]) -> str:
    cell = p34_find_cell(str(summary["cell"]))
    cfg = yaml.safe_load((root / cell.rules_source).read_text(encoding="utf-8"))
    cfg = {**cfg, "run": {**cfg["run"], "name": cell.id}}
    resolved = yaml.safe_load(ai.snapshot(cfg, ai.load_params(cfg, run_id=cell.id)))
    resolved["resolved"]["trading"] = {**resolved["resolved"]["trading"], **summary["rules"]}
    head = {key: summary[key] for key in ("cell", "track", "label", "prediction_run", "sources", "rules_source", "primary_tag", "path_switch", "constrained_plan")}
    return yaml.safe_dump({"cell": head, **resolved}, allow_unicode=True, sort_keys=False, default_flow_style=None)


def p34_write_cell(root: Path, summary: Mapping[str, Any], details: Mapping[str, pl.DataFrame], snapshot: str) -> Path:
    """阶段三十四格落盘（经 :func:`write_cell_atomic`：写格锁 + 临时目录 + 原子切换 + 明细哈希进完成标记）；已落盘的格拒绝覆写。"""
    cell = p34_find_cell(str(summary["cell"]))
    runs = root / cell.directory / str(summary["cell"])
    detail = root / cell.detail_dir / str(summary["cell"])
    return write_cell_atomic(root, runs, detail, summary, details, p34_cell_markdown(summary), snapshot)


def p34_land_cell(root: Path, cell: Cell34, worlds: P32Worlds, *, log: Callable[[str], None] = print) -> Path:
    log(f"[{cell.id}] Track {cell.track} 预测 {cell.prediction_run} 融合 {cell.sources or '—'} 守卫 {cell.affordability_mode} exclude_top_adv_k={cell.exclude_top_adv_k} "
        f"open_fraction={cell.open_fraction} resize_reduce_fraction={cell.resize_reduce_fraction}")
    summary, details = p34_run_cell(root, cell, worlds, log=log)
    return p34_write_cell(worlds.out_root, summary, details, p34_cell_snapshot(root, summary))


def p34_summary_path(root: Path, cell: Cell34) -> Path:
    return root / cell.directory / cell.id / "summary.json"


def p34_load_summary(root: Path, cell: Cell34) -> dict[str, Any]:
    return json.loads(p34_summary_path(root, cell).read_text(encoding="utf-8"))
