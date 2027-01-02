"""【模拟盘 v2 · freeze_v2】模型族无关的冻结契约（``schema_version: 2``；docs/PHASE34_REGISTER.md 口径 K34-6）。

冻结目录布局（同目录已有清单即拒绝覆写——重冻必须换目录）::

    <frozen_dir>/manifest_v2.json          # 契约本体：成员清单、特征列、输入宽度、训练窗右端、逐文件 SHA-256、清单哈希
    <frozen_dir>/members/<name>.txt|.pt     # 模型本体（LightGBM 文本模型 / torch state_dict）
    <frozen_dir>/members/<name>.scaler.npz  # 表格特征缩放器（TableScaler 的数组）与 MLP 的目标 (mu, std)

支持三种 ``model_kind``：``lgbm``（一个 LightGBM 成员）、``mlp_multitask``（一个 M0 多任务 MLP 成员，推理只读主头）、``blend``
（恰一个 ``lgbm`` + 一个 ``mlp_multitask`` 成员，50 / 50 截面 Z-score 融合）。每个成员登记：模型哈希、缩放器哈希、特征列清单、输入宽度、
``train_max_ts``（训练样本最晚决策时刻）与来源运行名；:func:`save_frozen_v2` 与 :func:`load_frozen_v2` 都硬断言
``max(train_ts) < sealed_from``、``in_features == len(feature_names)``、全部成员同一份特征列；任何一项不符即 ``ValueError`` / ``RuntimeError``
（fail-closed）。``torch`` / ``lightgbm`` 只在真正推理的函数里惰性导入。零网络、零 ``src/paper`` 依赖。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.indep_ai import blend as bld
from src.indep_ai import models_mlp as mlp
from src.indep_ai.dataset import TableScaler

SCHEMA_VERSION = 2
MANIFEST_NAME = "manifest_v2.json"
MEMBER_DIR = "members"
KINDS: tuple[str, ...] = ("lgbm", "mlp_multitask")
MODEL_KINDS: tuple[str, ...] = ("lgbm", "mlp_multitask", "blend")
BLEND_WEIGHTS: tuple[float, float] = (0.5, 0.5)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_default)


def _default(value: Any) -> Any:
    if isinstance(value, (datetime, np.datetime64)):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def manifest_hash(body: Mapping[str, Any]) -> str:
    """清单哈希 = SHA-256(去掉 ``manifest_sha256`` 键的规范化 JSON)。"""
    return hashlib.sha256(canonical({k: v for k, v in body.items() if k != "manifest_sha256"}).encode("utf-8")).hexdigest()


def _parse_ts(value: Any) -> datetime:
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


@dataclasses.dataclass(frozen=True)
class MemberV2:
    kind: str
    name: str
    model_file: str
    model_sha256: str
    scaler_file: str
    scaler_sha256: str
    feature_names: tuple[str, ...]
    in_features: int
    train_max_ts: str  # ISO-8601 UTC
    source_run: str
    params: dict[str, Any]  # MLP 的 MlpParams 字段（lgbm 为空字典）

    def as_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "feature_names": list(self.feature_names)}


@dataclasses.dataclass(frozen=True)
class FrozenV2:
    folder: Path
    sealed_from: datetime
    model_kind: str
    members: tuple[MemberV2, ...]
    weights: tuple[float, ...]
    feature_names: tuple[str, ...]
    in_features: int
    manifest_sha256: str
    body: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class ScalerV2:
    """与 :class:`src.indep_ai.dataset.TableScaler` 同式的表格缩放器（中位数填补 → 标准化 → 截断；整列缺失的列固定填 0）。"""

    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    clip: float
    all_nan: np.ndarray | None
    target_mu: float = 0.0
    target_std: float = 1.0

    @classmethod
    def from_table_scaler(cls, scaler: TableScaler, *, target_mu: float = 0.0, target_std: float = 1.0) -> ScalerV2:
        return cls(median=np.asarray(scaler.median, dtype=np.float64), mean=np.asarray(scaler.mean, dtype=np.float64), std=np.asarray(scaler.std, dtype=np.float64),
                   clip=float(scaler.clip), all_nan=None if scaler.all_nan is None else np.asarray(scaler.all_nan, dtype=bool), target_mu=float(target_mu), target_std=float(target_std))

    def table_scaler(self) -> TableScaler:
        return TableScaler(median=self.median, mean=self.mean, std=self.std, clip=self.clip, all_nan=self.all_nan)

    def transform(self, tab: np.ndarray) -> np.ndarray:
        x = np.asarray(tab, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.mean.size:
            raise ValueError(f"表格特征必须是 [n, {self.mean.size}]，得到 {x.shape}")
        return self.table_scaler().transform(x)


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{key: np.asarray(value) for key, value in arrays.items()})


def write_scaler(path: Path, scaler: ScalerV2) -> str:
    save_npz(path, median=scaler.median, mean=scaler.mean, std=scaler.std, clip=np.array(scaler.clip), all_nan=np.array([] if scaler.all_nan is None else scaler.all_nan, dtype=bool),
             target_mu=np.array(scaler.target_mu), target_std=np.array(scaler.target_std))
    return _sha256(path)


def read_scaler(path: Path) -> ScalerV2:
    with np.load(path) as data:
        all_nan = data["all_nan"]
        return ScalerV2(median=data["median"].astype(np.float64), mean=data["mean"].astype(np.float64), std=data["std"].astype(np.float64), clip=float(data["clip"]),
                        all_nan=None if all_nan.size == 0 else all_nan.astype(bool), target_mu=float(data["target_mu"]), target_std=float(data["target_std"]))


def freeze_member(
    folder: Path, *, kind: str, name: str, model: Any, scaler: ScalerV2, feature_names: tuple[str, ...], train_max_ts: datetime, source_run: str,
    params: Mapping[str, Any] | None = None,
) -> MemberV2:
    """把一个训练好的成员写进 ``<folder>/members/``（模型本体 + 缩放器），返回登记（含两个文件的 SHA-256）。不写清单。"""
    if kind not in KINDS:
        raise ValueError(f"成员类别只能是 {KINDS}，得到 {kind!r}")
    if kind == "mlp_multitask" and model is not None and not hasattr(model, "state_dict"):
        raise ValueError("mlp_multitask 成员必须是带 state_dict 的网络")
    members = folder / MEMBER_DIR
    members.mkdir(parents=True, exist_ok=True)
    if kind == "lgbm":
        model_file = members / f"{name}.txt"
        booster = getattr(model, "booster_", model)  # sklearn 包装 → 只保存早停选中的那些树（与训练器的预测逐位相同）
        booster.save_model(str(model_file), num_iteration=int(model.best_iteration_) if getattr(model, "best_iteration_", None) else None)
    else:
        import torch  # 惰性导入：只在这里碰 torch

        model_file = members / f"{name}.pt"
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, model_file)
    scaler_file = members / f"{name}.scaler.npz"
    scaler_sha = write_scaler(scaler_file, scaler)
    if scaler.mean.size != len(feature_names):
        raise ValueError(f"成员 {name} 的缩放器宽度 {scaler.mean.size} ≠ 特征列数 {len(feature_names)}")
    return MemberV2(
        kind=kind, name=name, model_file=model_file.relative_to(folder).as_posix(), model_sha256=_sha256(model_file), scaler_file=scaler_file.relative_to(folder).as_posix(),
        scaler_sha256=scaler_sha, feature_names=tuple(feature_names), in_features=len(feature_names), train_max_ts=_parse_ts(train_max_ts).isoformat(),
        source_run=source_run, params=dict(params or {}),
    )


def member_problems(member: Mapping[str, Any], folder: Path, *, sealed_from: datetime | None, expect_features: tuple[str, ...] | None) -> list[str]:
    """一个成员登记相对落盘文件与契约的缺证清单（文件存在且哈希相同、宽度 = 列数、训练窗右端早于封存起点、特征列与期望一致）。"""
    what = f"成员 {member.get('name')!r}"
    problems: list[str] = []
    if member.get("kind") not in KINDS:
        problems.append(f"{what} 的类别 {member.get('kind')!r} 不在 {KINDS}")
    names = member.get("feature_names")
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        problems.append(f"{what} 的特征列清单为空或有重复")
    elif int(member.get("in_features") or -1) != len(names):
        problems.append(f"{what} 的输入宽度 {member.get('in_features')} ≠ 特征列数 {len(names)}")
    if expect_features is not None and tuple(names or ()) != tuple(expect_features):
        problems.append(f"{what} 的特征列清单与期望不一致")
    try:
        train_max = _parse_ts(member["train_max_ts"])
    except (KeyError, TypeError, ValueError) as error:
        return problems + [f"{what} 的 train_max_ts 缺失或无法解析（{error}）"]
    if sealed_from is not None and not train_max < sealed_from:
        problems.append(f"{what} 的训练窗右端 {train_max.isoformat()} 不早于封存起点 {sealed_from.isoformat()}")
    for key, sha_key in (("model_file", "model_sha256"), ("scaler_file", "scaler_sha256")):
        path = folder / str(member.get(key) or "")
        if not member.get(key) or not path.is_file():
            problems.append(f"{what} 的 {key} 不存在")
        elif _sha256(path) != member.get(sha_key):
            problems.append(f"{what} 的 {key} 与登记的 SHA-256 不符")
    return problems


def save_frozen_v2(
    folder: Path, *, sealed_from: datetime, model_kind: str, members: tuple[MemberV2, ...], weights: tuple[float, ...] | None = None, created_at: str | None = None,
) -> FrozenV2:
    """写 ``manifest_v2.json``：目录里已有清单即拒绝（重冻必须换目录）；全部契约硬断言通过才落盘。"""
    if model_kind not in MODEL_KINDS:
        raise ValueError(f"model_kind 只能是 {MODEL_KINDS}，得到 {model_kind!r}")
    if (folder / MANIFEST_NAME).exists():
        raise RuntimeError(f"{folder / MANIFEST_NAME} 已存在：冻结目录拒绝覆写（重冻必须换目录）")
    seal = _parse_ts(sealed_from)
    problems = [p for member in members for p in member_problems(member.as_dict(), folder, sealed_from=seal, expect_features=None)]
    if problems:
        raise ValueError("冻结契约不成立：" + "；".join(problems[:6]))
    kinds = tuple(member.kind for member in members)
    if model_kind == "blend":
        if sorted(kinds) != sorted(KINDS) or tuple(weights or ()) != BLEND_WEIGHTS:
            raise ValueError("blend 必须恰是一个 lgbm + 一个 mlp_multitask 成员、权重 50 / 50")
    elif kinds != (model_kind,) or weights not in (None, (1.0,)):
        raise ValueError(f"{model_kind} 必须恰是一个同类别成员、不带权重，得到 {kinds}")
    names = {member.feature_names for member in members}
    if len(names) != 1:
        raise ValueError("全部成员必须同一份特征列清单")
    feature_names = members[0].feature_names
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "sealed_from": seal.isoformat(), "model_kind": model_kind,
        "weights": list(BLEND_WEIGHTS if model_kind == "blend" else (1.0,)), "feature_names": list(feature_names), "in_features": len(feature_names),
        "members": [member.as_dict() for member in members], "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "rule": "train_max_ts < sealed_from 为硬断言；任一文件 SHA-256 / 特征列 / 输入宽度不符即拒绝",
    }
    body["manifest_sha256"] = manifest_hash(body)
    path = folder / MANIFEST_NAME
    tmp = path.with_name(path.name + f".{os.getpid()}.writing")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1, default=_default) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return FrozenV2(folder=folder, sealed_from=seal, model_kind=model_kind, members=members, weights=tuple(body["weights"]), feature_names=feature_names,
                    in_features=len(feature_names), manifest_sha256=body["manifest_sha256"], body=body)


def load_frozen_v2(folder: Path, *, sealed_from: datetime | None = None, expect_features: tuple[str, ...] | None = None) -> FrozenV2:
    """读回并核验冻结契约（fail-closed）：清单哈希、schema、每个成员的两个文件哈希、特征列与输入宽度、``max(train_ts) < sealed_from``。"""
    path = folder / MANIFEST_NAME
    if not path.is_file():
        raise RuntimeError(f"{folder} 没有冻结清单 {MANIFEST_NAME}")
    body = json.loads(path.read_text(encoding="utf-8"))
    stored = body.get("manifest_sha256")
    if not isinstance(stored, str) or manifest_hash(body) != stored:
        raise RuntimeError(f"{path} 的清单哈希不符：清单被改写，拒绝")
    if body.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"{path} 的 schema_version {body.get('schema_version')!r} ≠ {SCHEMA_VERSION}")
    seal = _parse_ts(body["sealed_from"])
    if sealed_from is not None and _parse_ts(sealed_from) != seal:
        raise RuntimeError(f"{path} 的封存起点 {seal.isoformat()} 与配置 {sealed_from.isoformat()} 不符")
    problems: list[str] = []
    kind = body.get("model_kind")
    if kind not in MODEL_KINDS:
        problems.append(f"model_kind {kind!r} 不在 {MODEL_KINDS}")
    members = tuple(MemberV2(kind=str(m["kind"]), name=str(m["name"]), model_file=str(m["model_file"]), model_sha256=str(m["model_sha256"]), scaler_file=str(m["scaler_file"]),
                             scaler_sha256=str(m["scaler_sha256"]), feature_names=tuple(str(n) for n in m["feature_names"]), in_features=int(m["in_features"]),
                             train_max_ts=str(m["train_max_ts"]), source_run=str(m["source_run"]), params=dict(m.get("params") or {})) for m in body.get("members") or ())
    expect = tuple(body.get("feature_names") or ())
    if expect_features is not None and expect != tuple(expect_features):
        problems.append("清单的特征列清单与期望不一致")
    if int(body.get("in_features") or -1) != len(expect):
        problems.append("清单的输入宽度 ≠ 特征列数")
    weights = tuple(float(w) for w in body.get("weights") or ())
    if kind == "blend":
        if sorted(m.kind for m in members) != sorted(KINDS) or weights != BLEND_WEIGHTS:
            problems.append("blend 的成员类别 / 权重与契约不符")
    elif tuple(m.kind for m in members) != (kind,) or weights != (1.0,):
        problems.append(f"{kind} 的成员类别 / 权重与契约不符")
    for member in members:
        problems += member_problems(member.as_dict(), folder, sealed_from=seal, expect_features=expect)
    if problems:
        raise RuntimeError(f"{path} 冻结契约不成立：" + "；".join(problems[:6]))
    return FrozenV2(folder=folder, sealed_from=seal, model_kind=str(kind), members=members, weights=weights, feature_names=expect, in_features=len(expect),
                    manifest_sha256=stored, body=body)


class MemberModelV2:
    """一个成员的推理器：缩放器 + 模型本体（LightGBM 文本模型或 torch state_dict）；``predict`` 返回原始尺度的分数。"""

    def __init__(self, frozen: FrozenV2, member: MemberV2) -> None:
        self.member, self.scaler = member, read_scaler(frozen.folder / member.scaler_file)
        path = frozen.folder / member.model_file
        if member.kind == "lgbm":
            import lightgbm  # 惰性导入

            self._booster = lightgbm.Booster(model_file=str(path))
            self._net = None
        else:
            import torch  # 惰性导入

            spec = mlp.MlpParams(**{key: value for key, value in member.params.items() if key in mlp.MlpParams.__dataclass_fields__})
            self._net = mlp.build_mlp(mlp.MLP_MULTITASK, spec, in_features=member.in_features)
            self._net.load_state_dict({key: value.to(next(self._net.parameters()).device) for key, value in torch.load(path, map_location="cpu").items()})
            self._net.eval()
            self._booster = None

    def predict(self, tab: np.ndarray) -> np.ndarray:
        x = self.scaler.transform(tab)
        if self._booster is not None:
            return np.asarray(self._booster.predict(x), dtype=np.float64)
        import torch  # 惰性导入

        with torch.no_grad():
            out = self._net(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()  # type: ignore[union-attr]
        return np.asarray(out[:, 0], dtype=np.float64) * self.scaler.target_std + self.scaler.target_mu


def predict_frozen(frozen: FrozenV2, tab: np.ndarray, hour_idx: np.ndarray, *, models: dict[str, MemberModelV2] | None = None) -> np.ndarray:
    """冻结模型对 ``tab``（``[n, in_features]``）出分数：单成员直接是它的预测；``blend`` 是两成员各自预测在每个决策时点截面 Z-score 后 50 / 50
    （:func:`src.indep_ai.blend.blend_group`；成员不足 / 截面标准差近零的时点整段 NaN）。"""
    if tab.shape[1] != frozen.in_features:
        raise ValueError(f"表格特征宽度 {tab.shape[1]} ≠ 冻结契约的输入宽度 {frozen.in_features}")
    loaded = models or {member.name: MemberModelV2(frozen, member) for member in frozen.members}
    if frozen.model_kind != "blend":
        member = frozen.members[0]
        return loaded[member.name].predict(tab)
    lgbm_member = next(m for m in frozen.members if m.kind == "lgbm")
    mlp_member = next(m for m in frozen.members if m.kind == "mlp_multitask")
    rows, blended, _ = bld.blend_group(np.asarray(hour_idx, dtype=np.int64), loaded[lgbm_member.name].predict(tab), loaded[mlp_member.name].predict(tab))
    out = np.full(tab.shape[0], np.nan)
    out[rows] = blended
    return out


def train_max_ts_of(hour_idx: np.ndarray, start: datetime, rows: np.ndarray) -> datetime:
    """训练样本（``rows``）里最晚的决策时刻。"""
    if rows.size == 0:
        raise ValueError("训练样本为空，无法登记训练窗右端")
    from src.indep_ai.universe import HOUR

    return start + int(np.max(np.asarray(hour_idx)[rows])) * HOUR


__all__ = [
    "SCHEMA_VERSION", "MANIFEST_NAME", "MEMBER_DIR", "KINDS", "MODEL_KINDS", "BLEND_WEIGHTS", "MemberV2", "FrozenV2", "ScalerV2", "MemberModelV2", "canonical",
    "manifest_hash", "freeze_member", "member_problems", "save_frozen_v2", "load_frozen_v2", "read_scaler", "write_scaler", "predict_frozen", "train_max_ts_of",
]
