"""【模拟盘 v2 · config_v2】严格白名单配置解析与不可变 ``config_snapshot.yaml``（docs/PHASE34_REGISTER.md 口径 K34-6）。

配置只认登记过的键（任何未约定的键直接 ``ValueError``）；``legs_enabled`` 由 ``strategy.carry_enabled`` 推导——纯永续 3 支柱
``("cta", "oi", "ai")`` 或 4 支柱 ``("cta", "carry", "oi", "ai")``；``exchange_filter_profile``（``binance_usdm`` / ``binance_usdm_u10``）、
``maker_tier``（``vip0_002`` / ``maker_003``）与 ``affordability_mode``（``None`` / ``skip_unaffordable`` / ``skip_and_reallocate``）同样在这里校验。
``config_snapshot.yaml`` 是解析后配置的规范化 YAML 加 ``snapshot_sha256``：同一路径已有内容不同的快照时拒绝覆写（不可变）。

安全边界：本模块不含任何网络代码；:data:`READ_ONLY_PATH_WHITELIST` 只是文档性的只读公共行情路径白名单（本包不发请求，默认走离线静态表）。
工作区路径硬性拒绝落在 ``outputs/paper*`` 与 ``reports/paper`` 下（零读写既有模拟盘的任何文件）。只有纯函数与数据类。
"""
from __future__ import annotations

import dataclasses
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.config import REPO_ROOT
from src.indep_ai import backtester as bt
from src.indep_ai import exchange_filters as xf

SCHEMA_VERSION = 2
LEG_CTA, LEG_CARRY, LEG_OI, LEG_AI = "cta", "carry", "oi", "ai"
LEGS_PERP = (LEG_CTA, LEG_OI, LEG_AI)
LEGS_QUAD = (LEG_CTA, LEG_CARRY, LEG_OI, LEG_AI)
MAKER_TIERS: dict[str, float] = {"vip0_002": 0.0002, "maker_003": 0.0003}  # 账本 B 的 Maker 费率（单边）
TAKER_ONE_WAY = 0.0008  # 账本 A 的 Taker 费率（单边，联合层基准档）
READ_ONLY_PATH_WHITELIST: tuple[str, ...] = (
    "/fapi/v1/klines", "/fapi/v1/premiumIndex", "/fapi/v1/fundingRate", "/fapi/v1/exchangeInfo", "/fapi/v1/ticker/bookTicker",
)
FORBIDDEN_WORKSPACE_PREFIXES: tuple[str, ...] = ("outputs/paper", "outputs/paper_", "reports/paper")  # 既有模拟盘的任何目录（outputs/paper* / reports/paper*）
DEFAULT_WORKSPACE = "outputs/_paper_v2"  # v2 自己的工作区根（与既有 outputs/paper* 明确区分）
SNAPSHOT_NAME = "config_snapshot.yaml"
RUN_KEYS: tuple[str, ...] = ("name", "workspace", "smoke")
SMOKE_KEYS: tuple[str, ...] = ("n_symbols", "n_hours", "start", "seed", "n_train_hours")
STRATEGY_KEYS: tuple[str, ...] = (
    "source_config", "capital", "carry_enabled", "exchange_filter_profile", "maker_tier", "affordability_mode", "sealed_from",
    "cta_top_n", "cta_weight", "oi_weight", "carry_weight", "ai_max_weight", "decision_hours",
)
MODEL_KEYS: tuple[str, ...] = ("kind", "members", "weights")
MEMBER_KEYS: tuple[str, ...] = ("name", "kind", "config")


@dataclasses.dataclass(frozen=True)
class SmokeParamsV2:
    n_symbols: int = 30
    n_hours: int = 24 * 263  # 与独立 AI 线的冒烟面板同长（2024-01-01 起 263 天，覆盖到冒烟样本外窗口末端）
    start: datetime = datetime(2024, 1, 1, tzinfo=timezone.utc)
    seed: int = 7
    n_train_hours: int = 24 * 70  # 冻结模型的训练窗右端（< 样本外起点；都远早于 sealed_from）


@dataclasses.dataclass(frozen=True)
class ModelMemberV2:
    """冻结成员的来源：运行名、模型类别与训练配置（独立 AI 线的 ``configs/indep_ai/*.yaml``，只读）。"""

    name: str
    kind: str
    config: str


@dataclasses.dataclass(frozen=True)
class PaperConfigV2:
    name: str
    workspace: Path
    smoke: SmokeParamsV2
    source_config: str
    capital: float
    carry_enabled: bool
    exchange_filter_profile: str
    maker_tier: str
    affordability_mode: str | None
    sealed_from: datetime
    members: tuple[ModelMemberV2, ...]
    model_kind: str
    weights: tuple[float, ...]
    cta_top_n: int
    cta_weight: float
    oi_weight: float
    carry_weight: float
    ai_max_weight: float
    decision_hours: int

    @property
    def legs_enabled(self) -> tuple[str, ...]:
        """纯永续 3 支柱或 4 支柱（由 ``carry_enabled`` 推导）。"""
        return LEGS_QUAD if self.carry_enabled else LEGS_PERP

    @property
    def maker_one_way(self) -> float:
        return MAKER_TIERS[self.maker_tier]

    def as_dict(self) -> dict[str, Any]:
        """JSON / YAML 可表达的规范化字典（路径与时刻转字符串，成员转字典）。快照、状态看板与账本绑定都用它。"""
        out = {**dataclasses.asdict(self), "workspace": self.workspace.as_posix(), "sealed_from": self.sealed_from.isoformat(), "smoke": {**dataclasses.asdict(self.smoke), "start": self.smoke.start.isoformat()},
               "members": [dataclasses.asdict(member) for member in self.members]}
        out["legs_enabled"] = list(self.legs_enabled)
        out["taker_one_way"], out["maker_one_way"] = TAKER_ONE_WAY, self.maker_one_way
        out["schema_version"] = SCHEMA_VERSION
        return out


def _section(cfg: Mapping[str, Any], name: str, keys: tuple[str, ...]) -> dict[str, Any]:
    if name not in cfg:
        raise ValueError(f"配置缺 {name} 段")
    block = dict(cfg[name])
    unknown = sorted(set(block) - set(keys))
    if unknown:
        raise ValueError(f"{name} 段有未约定的键 {unknown}（只认 {list(keys)}）")
    return block


def _datetime(value: Any, what: str) -> datetime:
    if isinstance(value, datetime):
        stamp = value
    else:
        stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def safe_workspace(path: Path, *, root: Path = REPO_ROOT) -> Path:
    """工作区必须落在仓库内且不在 ``outputs/paper*`` / ``reports/paper`` 下（零读写既有模拟盘文件）。
    相对路径先拼 ``root`` 再 ``resolve()``（返工 P0-2d：不依赖 ``os.getcwd()``），绝对路径照常 ``resolve()``。"""
    root = root.resolve()
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"workspace 必须落在仓库内（{root}），得到 {resolved}")
    rel = resolved.relative_to(root).as_posix()
    for prefix in FORBIDDEN_WORKSPACE_PREFIXES:
        if rel == prefix or rel.startswith(prefix + "/") or (prefix.endswith("_") and rel.startswith(prefix)):
            raise ValueError(f"workspace {rel} 落在既有模拟盘目录 {prefix}* 下：零读写，拒绝")
    return resolved


def _member(item: Any) -> ModelMemberV2:
    if not isinstance(item, Mapping) or set(item) != set(MEMBER_KEYS):
        raise ValueError(f"model.members 的每一项只能是 {list(MEMBER_KEYS)}，得到 {dict(item) if isinstance(item, Mapping) else item!r}")
    kind = str(item["kind"])
    if kind not in ("lgbm", "mlp_multitask"):
        raise ValueError(f"成员类别只能是 lgbm / mlp_multitask，得到 {kind!r}")
    return ModelMemberV2(name=str(item["name"]), kind=kind, config=str(item["config"]))


def load_paper_config_v2(cfg: Mapping[str, Any], *, root: Path = REPO_ROOT) -> PaperConfigV2:
    run = _section(cfg, "run", RUN_KEYS)
    strategy = _section(cfg, "strategy", STRATEGY_KEYS)
    model = _section(cfg, "model", MODEL_KEYS)
    smoke_raw = run.get("smoke") or {}
    unknown = sorted(set(smoke_raw) - set(SMOKE_KEYS))
    if unknown:
        raise ValueError(f"run.smoke 有未约定的键 {unknown}")
    smoke = SmokeParamsV2(
        n_symbols=int(smoke_raw.get("n_symbols", SmokeParamsV2.n_symbols)), n_hours=int(smoke_raw.get("n_hours", SmokeParamsV2.n_hours)),
        start=_datetime(smoke_raw.get("start", SmokeParamsV2.start), "run.smoke.start"), seed=int(smoke_raw.get("seed", SmokeParamsV2.seed)),
        n_train_hours=int(smoke_raw.get("n_train_hours", SmokeParamsV2.n_train_hours)),
    )
    if smoke.n_symbols < 8 or smoke.n_hours < 24 * 30 or not 24 * 7 <= smoke.n_train_hours < smoke.n_hours:
        raise ValueError("run.smoke：n_symbols >= 8、n_hours >= 720、24×7 <= n_train_hours < n_hours")
    profile = strategy.get("exchange_filter_profile")
    xf.check_profile(profile)  # 档案名不在登记表里即 ValueError
    maker_tier = str(strategy.get("maker_tier", "vip0_002"))
    if maker_tier not in MAKER_TIERS:
        raise ValueError(f"strategy.maker_tier 只能是 {sorted(MAKER_TIERS)} 之一，得到 {maker_tier!r}")
    afford = strategy.get("affordability_mode")
    if afford is not None and afford not in bt.AFFORDABILITY_MODES:
        raise ValueError(f"strategy.affordability_mode 只能是 None 或 {bt.AFFORDABILITY_MODES} 之一，得到 {afford!r}")
    kind = str(model.get("kind"))
    members = tuple(_member(item) for item in model.get("members") or ())
    weights = tuple(float(w) for w in model.get("weights") or ())
    if kind == "blend":
        if len(members) != 2 or weights != (0.5, 0.5):
            raise ValueError("model.kind: blend 只配两个成员与 50 / 50 权重（lgbm + mlp_multitask）")
    elif kind in ("lgbm", "mlp_multitask"):
        if len(members) != 1 or weights not in ((), (1.0,)):
            raise ValueError(f"model.kind: {kind} 只配一个成员、不带权重")
    else:
        raise ValueError(f"model.kind 只能是 lgbm / mlp_multitask / blend，得到 {kind!r}")
    if int(strategy.get("decision_hours", 24)) != 24:
        raise ValueError("strategy.decision_hours 固定为 24（每日 UTC 00 决策一次，与 24H 标签对齐）")
    capital = float(strategy["capital"])
    if not capital > 0:
        raise ValueError("strategy.capital 必须 > 0")
    name = str(run["name"])
    workspace = safe_workspace(Path(str(run.get("workspace") or f"{DEFAULT_WORKSPACE}/{name}")), root=root)
    return PaperConfigV2(
        name=name, workspace=workspace, smoke=smoke, source_config=str(strategy["source_config"]), capital=capital,
        carry_enabled=bool(strategy["carry_enabled"]), exchange_filter_profile=str(profile), maker_tier=maker_tier, affordability_mode=afford,
        sealed_from=_datetime(strategy["sealed_from"], "strategy.sealed_from"), members=members,
        model_kind=kind, weights=weights or (1.0,), cta_top_n=int(strategy.get("cta_top_n", 5)), cta_weight=float(strategy.get("cta_weight", 0.10)),
        oi_weight=float(strategy.get("oi_weight", 0.05)), carry_weight=float(strategy.get("carry_weight", 0.05)), ai_max_weight=float(strategy.get("ai_max_weight", 0.15)),
        decision_hours=24,
    )


def load_yaml_v2(path: Path, *, root: Path = REPO_ROOT) -> PaperConfigV2:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{path} 不是一份映射")
    return load_paper_config_v2(cfg, root=root)


def snapshot_text(cfg: PaperConfigV2) -> tuple[str, str]:
    """规范化快照文本与它的 SHA-256（文本里不含哈希本身；哈希 = SHA-256(规范化配置段)）。"""
    body = yaml.safe_dump(cfg.as_dict(), allow_unicode=True, sort_keys=False, default_flow_style=False)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return body, digest


def write_snapshot(cfg: PaperConfigV2, folder: Path) -> tuple[Path, str]:
    """写不可变 ``config_snapshot.yaml``（配置段 + ``snapshot_sha256``）：已有且内容不同即拒绝覆写；相同则原样返回。"""
    body, digest = snapshot_text(cfg)
    text = f"# 模拟盘 v2 配置快照（不可变；同路径内容不同即拒绝覆写）\nsnapshot_sha256: {digest}\n{body}"
    path = folder / SNAPSHOT_NAME
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{path} 已存在且与当前配置不同：快照不可变，拒绝覆写")
        return path, digest
    path.write_text(text, encoding="utf-8", newline="\n")
    return path, digest


def config_from_dict(d: Mapping[str, Any]) -> PaperConfigV2:
    """由规范化字典（快照 / 状态看板里的解析后形态）重建配置对象（取值校验与来源配置相同）。"""
    smoke = SmokeParamsV2(n_symbols=int(d["smoke"]["n_symbols"]), n_hours=int(d["smoke"]["n_hours"]), start=_datetime(d["smoke"]["start"], "smoke.start"),
                          seed=int(d["smoke"]["seed"]), n_train_hours=int(d["smoke"]["n_train_hours"]))
    return PaperConfigV2(
        name=str(d["name"]), workspace=Path(str(d["workspace"])), smoke=smoke, source_config=str(d["source_config"]), capital=float(d["capital"]),
        carry_enabled=bool(d["carry_enabled"]), exchange_filter_profile=str(d["exchange_filter_profile"]), maker_tier=str(d["maker_tier"]),
        affordability_mode=None if d.get("affordability_mode") is None else str(d["affordability_mode"]), sealed_from=_datetime(d["sealed_from"], "sealed_from"),
        members=tuple(ModelMemberV2(name=str(m["name"]), kind=str(m["kind"]), config=str(m["config"])) for m in d["members"]), model_kind=str(d["model_kind"]),
        weights=tuple(float(w) for w in d["weights"]), cta_top_n=int(d["cta_top_n"]), cta_weight=float(d["cta_weight"]), oi_weight=float(d["oi_weight"]),
        carry_weight=float(d["carry_weight"]), ai_max_weight=float(d["ai_max_weight"]), decision_hours=int(d["decision_hours"]),
    )


def load_snapshot(path: Path) -> tuple[PaperConfigV2, str]:
    """读回快照（fail-closed）：重算规范化配置段的哈希并与 ``snapshot_sha256`` 比对；重建配置对象后再规范化一次，文本必须逐字相同（回读无损）。"""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    if len(lines) < 3 or not lines[0].startswith("#") or not lines[1].startswith("snapshot_sha256:"):
        raise RuntimeError(f"{path} 不是一份 v2 配置快照（缺注释行或 snapshot_sha256 行）")
    digest = lines[1].split(":", 1)[1].strip()
    body = "\n".join(lines[2:])
    if hashlib.sha256(body.encode("utf-8")).hexdigest() != digest:
        raise RuntimeError(f"{path} 的配置段与 snapshot_sha256 不符：快照被改写，拒绝")
    cfg = config_from_dict(yaml.safe_load(body))
    if snapshot_text(cfg) != (body, digest):
        raise RuntimeError(f"{path} 回读后规范化文本与哈希不符：快照被改写，拒绝")
    return cfg, digest


__all__ = [
    "SCHEMA_VERSION", "LEG_AI", "LEG_CARRY", "LEG_CTA", "LEG_OI", "LEGS_PERP", "LEGS_QUAD", "MAKER_TIERS", "TAKER_ONE_WAY", "READ_ONLY_PATH_WHITELIST",
    "FORBIDDEN_WORKSPACE_PREFIXES", "DEFAULT_WORKSPACE", "SNAPSHOT_NAME", "RUN_KEYS", "SMOKE_KEYS", "STRATEGY_KEYS", "MODEL_KEYS", "MEMBER_KEYS", "SmokeParamsV2", "ModelMemberV2", "PaperConfigV2",
    "load_paper_config_v2", "load_yaml_v2", "config_from_dict", "safe_workspace", "snapshot_text", "write_snapshot", "load_snapshot",
]
