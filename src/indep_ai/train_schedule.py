"""【独立 AI 线 · 阶段十八 P1】训练安排的三个开关（全部默认关闭；docs/PHASE18_REGISTER.md 第 3 节；任务书第 4 节）。

* ``model.params.label_horizon_hours``：主标签的预测跨度 H（登记 24 / 48 / 72）。标签 = ``open[t + H] / open[t] - 1 - Σ funding[t .. t + H)``，
  再在每个决策时点内横截面去均值（与 ``cs_residual`` 同一口径、同一个最小成员数），最后乘 ``24 / H``（在截断 / 标准化之前，让不同跨度的
  标签量纲可比）。只换拟合与早停用的训练目标：拟合 / 验证段只收 H 标签有效的入窗样本，测试段照旧对**全部**入窗样本出预测（缺未来标签
  只影响预测质量统计，不筛币、不删月份）；辅助头仍是 4H / 12H / 24H（``window.hold_hours`` 不变）；要求
  ``folds.purge_hours >= max(H, 24)``（登记的三场都用 76 = 72h + 一个 4H 决策槽，同隔离窗）。
* ``model.params.sample_order: time``：标准小批量训练（:func:`src.indep_ai.models_mlp.fit_predict_mlp`）每轮按时间顺序取批；缺省 ``shuffle``。
* ``model.params.cost_aware.shuffle_chunks: true``：时间块逐块一步的训练（:func:`src.indep_ai.cost_aware.fit_predict_cost_aware`）每轮打乱
  块序；只配纯监督路径（λ_f = λ_g = 0）——交易项的可导账本要按时间接力，块序不能乱。

三个键解析进 :class:`TrainSchedule`（挂在 ``AiParams.train_schedule``，全关时是 None），**不进** ``MlpParams`` / ``CostAwareParams``：
这两个数据类的事前锁定常数、由它们派生的横向对比锁（`P14_MLP_PARAMS_LOCKED`、`COST_LOCKED`）与已入库汇总的 ``model`` 段逐字节不变。
本模块只有纯函数，不读面板、不读时钟；``dataset.py`` 一行不改（第二批暂缓的按折完成标记依赖它的源码指纹）。

阶段二十二-FIX P0-1（docs/PHASE22FIX_TASK_SPEC.md）：第四个开关 ``model.params.boundary_version``（缺省 ``legacy`` = 历史口径，逐位不变；
``strict_v2`` 见 :func:`split_rows`）。键同样解析进 :class:`TrainSchedule`、经 :func:`declared` 进快照 / 汇总 / 折缓存指纹 / 复用签名。
"""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping

import numpy as np

from . import dataset as ds

SAMPLE_SHUFFLE, SAMPLE_TIME = "shuffle", "time"
SAMPLE_ORDERS: tuple[str, ...] = (SAMPLE_SHUFFLE, SAMPLE_TIME)
HORIZONS: tuple[int, ...] = (24, 48, 72)  # 事前登记的三个跨度
SCALE_BASE_HOURS = 24  # ×24 / H 的基准
BOUNDARY_LEGACY, BOUNDARY_STRICT_V2 = "legacy", "strict_v2"
BOUNDARY_VERSIONS: tuple[str, ...] = (BOUNDARY_LEGACY, BOUNDARY_STRICT_V2)
BOUNDARY_KEY = "boundary_version"
MODEL_KEYS: tuple[str, ...] = ("sample_order", "label_horizon_hours", BOUNDARY_KEY)  # model.params 这一级的三个键
COST_AWARE_KEY = "shuffle_chunks"  # model.params.cost_aware 块里的键
RULE_TEXT = (
    "训练安排（阶段十八 P1）：主标签跨度 H 小时（开盘到开盘、含资金费，×24 / H，同一决策时点内去均值；拟合 / 验证段只收 H 标签有效的样本，"
    "测试段对全部入窗样本出预测；辅助头仍是 4H / 12H / 24H；隔离带 ≥ max(H, 24)）；标准小批量训练每轮的样本次序 shuffle / time；时间块"
    "逐块一步的训练每轮的块序（时间顺序 / 打乱，打乱只配纯监督路径）。每轮更新步数 = 时间块路径的块数、小批量路径的 ⌈样本数 / 批大小⌉；"
    "累计步数 = 最佳轮 × 每轮更新步数。"
)


@dataclasses.dataclass(frozen=True)
class TrainSchedule:
    """三个开关的有效取值；取值与组合的校验在 :func:`validate`（配置装载时）。"""

    sample_order: str = SAMPLE_SHUFFLE
    label_horizon_hours: int | None = None
    shuffle_chunks: bool = False
    boundary_version: str = BOUNDARY_LEGACY

    def __post_init__(self) -> None:
        if self.sample_order not in SAMPLE_ORDERS:
            raise ValueError(f"model.params.sample_order 只能是 {SAMPLE_ORDERS}，得到 {self.sample_order!r}")
        horizon = self.label_horizon_hours
        if horizon is not None and (isinstance(horizon, bool) or not isinstance(horizon, int) or horizon not in HORIZONS):
            raise ValueError(f"model.params.label_horizon_hours 只能是 {HORIZONS} 之一或 null，得到 {horizon!r}")
        if not isinstance(self.shuffle_chunks, bool):
            raise ValueError(f"model.params.cost_aware.shuffle_chunks 只能是 true / false，得到 {self.shuffle_chunks!r}")
        if self.boundary_version not in BOUNDARY_VERSIONS:
            raise ValueError(f"model.params.boundary_version 只能是 {BOUNDARY_VERSIONS}，得到 {self.boundary_version!r}")

    @property
    def is_default(self) -> bool:
        return self == TrainSchedule()


def parse(raw: Mapping[str, Any]) -> TrainSchedule | None:
    """从 ``model.params`` 的原始映射里读四个开关；全缺省（或根本没写）返回 None（= 关闭，走阶段十七及以前的原代码路径）。"""
    if not isinstance(raw, Mapping):
        raise ValueError(f"model.params 必须是映射，得到 {raw!r}")
    block = raw.get("cost_aware")
    schedule = TrainSchedule(
        sample_order=raw.get("sample_order", SAMPLE_SHUFFLE), label_horizon_hours=raw.get("label_horizon_hours"),
        shuffle_chunks=bool(block.get(COST_AWARE_KEY, False)) if isinstance(block, Mapping) else False,
        boundary_version=str(raw.get(BOUNDARY_KEY, BOUNDARY_LEGACY)),
    )
    return None if schedule.is_default else schedule


def strip(raw: Mapping[str, Any]) -> dict[str, Any]:
    """去掉四个开关的键之后的 ``model.params``（交给 ``_model_params`` / ``_cost_aware`` 按原来的字段集合校验）。"""
    out = {key: value for key, value in raw.items() if key not in MODEL_KEYS}
    if isinstance(out.get("cost_aware"), Mapping):
        out["cost_aware"] = {key: value for key, value in out["cost_aware"].items() if key != COST_AWARE_KEY}
    return out


def declared(schedule: Any) -> dict[str, Any]:
    """``model.params`` 这一级取非缺省值的键（快照 / 汇总 / 指纹 / 复用签名只在打开时多出这些键；全关是空字典）。"""
    if schedule is None:
        return {}
    out: dict[str, Any] = {}
    if schedule.sample_order != SAMPLE_SHUFFLE:
        out["sample_order"] = schedule.sample_order
    if schedule.label_horizon_hours is not None:
        out["label_horizon_hours"] = int(schedule.label_horizon_hours)
    if schedule.boundary_version != BOUNDARY_LEGACY:
        out[BOUNDARY_KEY] = schedule.boundary_version
    return out


def declared_cost_aware(schedule: Any) -> dict[str, Any]:
    """``model.params.cost_aware`` 块里取非缺省值的键（只有 ``shuffle_chunks``）。"""
    return {COST_AWARE_KEY: True} if schedule is not None and schedule.shuffle_chunks else {}


def check_purge(purge_hours: int, horizon: int | None) -> None:
    """隔离带必须盖住标签跨度：``purge_hours >= max(H, 24)``（辅助标签的最晚右端仍是 24h）。恰好等于跨度时，旧口径分界时点上的样本
    其标签正落在下一段的首根 K 线上——``legacy`` 保持历史口径不动，``strict_v2`` 由 :func:`split_rows` 把它丢掉（返工 06 的两组对照：
    恰好相等 / 留余量）。"""
    if horizon is not None and int(purge_hours) < max(int(horizon), ds.LABEL_WINDOW_HOURS):
        raise ValueError(
            f"folds.purge_hours = {purge_hours} 盖不住 {horizon}h 的主标签：隔离带须 >= max(H, 24) = {max(int(horizon), ds.LABEL_WINDOW_HOURS)}（登记用 76）"
        )


def horizon_table(dense: Any, table: Any, horizon: int) -> Any:
    """换上 H 小时主标签的样本表（其余字段共用原数组的引用；``H == 24`` 时与原表逐位相同）。

    ``y`` = H 小时含资金费收益 × 24 / H；``y_residual`` = 同一决策时点内去均值后的残差 × 24 / H（原表是 ``cs_residual`` 模式时才算，
    ``absolute`` 模式保持 None）；``y_rank_gauss`` 不支持（登记的标签口径是 cs_residual）。
    """
    hours = int(horizon)
    if hours not in (*HORIZONS, ds.LABEL_WINDOW_HOURS):
        raise ValueError(f"label_horizon_hours 只能是登记的 {HORIZONS}，得到 {horizon!r}")
    if hours == ds.LABEL_WINDOW_HOURS:
        return table
    if table.y_rank_gauss is not None:
        raise ValueError("label_horizon_hours 只配 absolute / cs_residual 标签（排序高斯标签没有登记多日跨度）")
    scale = SCALE_BASE_HOURS / hours
    raw = ds.forward_labels(dense, table.symbol_idx, table.hour_idx, hours)
    residual = None if table.y_residual is None else ds.residual_labels(table.hour_idx, raw)
    # ×24 / H：在训练函数的截断与折内标准化之前；残差标签同样乘（去均值与乘常数可交换）
    return dataclasses.replace(
        table, y=raw * scale, y_residual=None if residual is None else residual * scale,
    )


def label_reach(schedule: Any, hold_hours: int) -> int:
    """一份样本的标签与有效性判定所依赖的最晚 K 线距决策时点的小时数（阶段二十二-FIX 返工 06）：主标签的实际跨度
    （``label_horizon_hours``，没配就是 ``hold_hours``）、全部辅助头的最晚右端（``AUX_LABEL_HORIZONS``，≤ 24h）与 24h 主标签窗口取大。
    ``strict_v2`` 的两处分界与决策线 D1 校准的因果截止都按它算——标签 ``open[t + H] / open[t] - 1 - Σ f`` 的数值与是否有效都取决于
    ``t + H`` 那一根 K 线（无效 K 线的开盘价是 NaN），辅助头最晚到 ``t + 24h``。"""
    horizon = 0 if schedule is None else int(schedule.label_horizon_hours or 0)
    return max(horizon, int(hold_hours), ds.LABEL_WINDOW_HOURS, *ds.AUX_LABEL_HORIZONS.values())


def _strict_rows(table: Any, rows: np.ndarray, next_start: Any, horizon: int) -> np.ndarray:
    """严格边界：只留 ``hour_idx + horizon < next_start`` 的样本——标签（含辅助头）所依赖的最后一根 K 线 ``t + H`` 严格早于下一段首根 K 线。"""
    limit = int((next_start - table.start) / ds.HOUR) - int(horizon) - 1
    return rows[table.hour_idx[rows] <= limit]


def split_rows(
    table: Any, codes: np.ndarray, fold: Any, schedule: Any, hold_hours: int, reach_hours: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一折的 ``(fit, val, test)`` 行下标——阶段二十二-FIX P0-1 的带版本边界切分（不动锁定的 ``dataset.py``）。

    ``legacy``（缺省，或根本没有训练安排）：就是 :func:`src.indep_ai.dataset.split_indices`，逐位不变。``strict_v2``：拟合 / 验证段另丢掉
    标签所依赖的最后一根 K 线 ``t + H`` 不严格早于下一段首根 K 线的样本——跨度 ``H`` 是 :func:`label_reach`：主标签的**实际**跨度
    （``label_horizon_hours`` 打开时是 H 而不是 ``hold_hours``；返工 06 之前按 ``max(hold_hours, 24)`` 算，H = 72 的配置仍留着 72h 标签落到
    下一段里的样本）与全部辅助头的最晚右端 24h 取大——
    旧口径把验证末时点定在测试起点前 24h 且包含末时点，这一时点的标签恰好用到测试首小时的开盘价，而该 K 线是否有效又取决于它整小时的
    成交额；拟合末端对验证起点是同一结构。测试段照旧收全部入窗样本（预测只看 ``t`` 之前的 K 线）。全部训练入口（标准小批量、树模型与
    时间块的成本感知路径）都经这里取行，标准化统计量、折内标签缩放与早停验证段随之只依赖本段。

    阶段二十八 Track 3：``reach_hours`` 给出时（``mlp_multiscale`` 的 168H 辅助头，口径 K28-10）跨度取 ``max(label_reach, reach_hours)``；
    它只在 ``strict_v2`` 下有定义——``legacy`` 边界下声明即报错（配置装载时已拦，这里再拦一次）。缺省 ``None`` 时与此前逐位相同。
    """
    fit, val, test = ds.split_indices(table, codes, int(fold.index))
    if schedule is None or schedule.boundary_version == BOUNDARY_LEGACY:
        if reach_hours is not None:
            raise ValueError("split_rows 的跨度覆盖（reach_hours）只在 model.params.boundary_version: strict_v2 下有定义")
        return fit, val, test
    reach = label_reach(schedule, hold_hours)
    if reach_hours is not None:
        reach = max(reach, int(reach_hours))
    return _strict_rows(table, fit, fold.val_start, reach), _strict_rows(table, val, fold.test_start, reach), test


def label_coverage(table: Any, fit: np.ndarray, val: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    """一段拟合里 H 标签的可用情况（只描述）：拟合 / 验证 / 测试三段里标签有效的样本数，测试段缺标签的样本照常出预测。"""
    finite = np.isfinite(np.asarray(table.y_fit))

    def part(rows: np.ndarray) -> dict[str, int]:
        return {"n": int(rows.size), "n_labeled": int(finite[rows].sum()) if rows.size else 0}

    return {"fit": part(fit), "val": part(val), "test": part(test)}


def batch_order(rng: np.random.Generator, n_fit: int, *, sample_order: str = SAMPLE_SHUFFLE) -> np.ndarray:
    """一轮训练的样本次序：``shuffle`` = 打乱（缺省）；``time`` = 按时间升序（拟合段行下标本来就按时间、合约升序）。"""
    if sample_order == SAMPLE_TIME:
        return np.arange(int(n_fit), dtype=np.int64)
    if sample_order != SAMPLE_SHUFFLE:
        raise ValueError(f"model.params.sample_order 只能是 {SAMPLE_ORDERS}，得到 {sample_order!r}")
    return rng.permutation(int(n_fit))


def chunk_order(rng: np.random.Generator | None, n_chunks: int, *, shuffle: bool = False) -> np.ndarray:
    """一轮训练的时间块次序：缺省按时间升序；``shuffle`` 时用给定的生成器打乱（``rng`` 必须给出）。"""
    if not shuffle:
        return np.arange(int(n_chunks), dtype=np.int64)
    if rng is None:
        raise ValueError("shuffle_chunks 需要随机数生成器")
    return rng.permutation(int(n_chunks))


def validate(
    schedule: Any, *, model_kind: str, mlp_kinds: tuple[str, ...], hold_hours: int, purge_hours: int, label_mode: str, cost_aware: Any,
) -> None:
    """三个开关的组合校验（配置装载时）：只配 MLP 两类模型；跨度不小于 ``window.hold_hours`` 且被隔离带盖住；按时间取批只配标准小批量
    路径；打乱块序只配纯监督的时间块路径。``schedule`` 为 None（全关）时什么都不要求。"""
    if schedule is None:
        return
    horizon = schedule.label_horizon_hours
    if (horizon is not None or schedule.sample_order != SAMPLE_SHUFFLE or schedule.shuffle_chunks) and model_kind not in mlp_kinds:
        raise ValueError(f"训练安排的三个开关只配 {' / '.join(mlp_kinds)}，得到 model.kind = {model_kind!r}")
    if horizon is not None:
        check_purge(purge_hours, horizon)
        if int(horizon) < int(hold_hours):
            raise ValueError(f"label_horizon_hours（{horizon}）不能小于 window.hold_hours（{hold_hours}）：辅助标签的最晚右端不能超过主标签")
        if label_mode not in (ds.LABEL_ABSOLUTE, ds.LABEL_RESIDUAL):
            raise ValueError(f"label_horizon_hours 只配 absolute / cs_residual 标签，得到 {label_mode!r}")
    if schedule.sample_order == SAMPLE_TIME and cost_aware is not None:
        raise ValueError("model.params.sample_order: time 只配标准小批量训练（没有 model.params.cost_aware 块）；时间块路径请用 cost_aware.shuffle_chunks")
    if schedule.shuffle_chunks and (cost_aware is None or cost_aware.enabled):
        raise ValueError("cost_aware.shuffle_chunks 只配纯监督的时间块路径（lambda_fee = lambda_gross = 0）：交易项的可导账本按时间接力，块序不能乱")


__all__ = [
    "COST_AWARE_KEY", "HORIZONS", "MODEL_KEYS", "RULE_TEXT", "SAMPLE_ORDERS", "SAMPLE_SHUFFLE", "SAMPLE_TIME", "SCALE_BASE_HOURS", "TrainSchedule",
    "batch_order", "check_purge", "chunk_order", "declared", "declared_cost_aware", "horizon_table", "label_coverage", "label_reach", "parse", "strip",
    "validate",
]
