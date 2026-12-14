"""data_ext 配置（``configs/data_ext.yaml``）：只有数据接入、资源上限、时间范围与落盘路径，不含任何策略参数。

出现不认识的键一律报错（沿用共享底座配置的防口径改写约定）。命令行 / 环境变量可以覆盖 ``root``（数据落盘根目录）、
``proxy`` 与 ``workers``；``workers`` 有硬上限 :data:`WORKER_CAP`（资源红线：同一数据源并发下载不超过 4 路）。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any

import yaml

UTC = timezone.utc
WORKER_CAP = 4  # 同一数据源并发下载上限
CPU_THREADS = 4  # 解压与 Parquet 转换的线程上限
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "data_ext.yaml"
ENV_ROOT = "DATA_EXT_ROOT"
ENV_MAIN_REPO = "DATA_EXT_MAIN_REPO_ROOT"
CHECKSUM_POLICIES: tuple[str, ...] = ("always", "sample", "never")
SECTIONS: dict[str, frozenset[str]] = {
    "run": frozenset({"reports_dir"}),
    "window": frozenset({"start", "end", "core_start"}),
    "network": frozenset({"proxy", "timeout_sec", "max_attempts", "rate_per_sec", "rest_rate_per_sec", "funding_rate_per_sec", "backoff_base_sec", "backoff_cap_sec"}),
    "resources": frozenset({"workers", "cpu_threads", "min_free_gb", "min_free_frac"}),
    "checksum": frozenset({"monthly", "daily", "sample_frac"}),
    "storage": frozenset({"root"}),
    "reference": frozenset({"main_repo_root"}),
}


@dataclass(frozen=True)
class DataExtConfig:
    root: Path  # data_ext/：原始归档 + 清洗后 Parquet + 清单 + 状态
    reports_dir: Path  # reports/data_ext/：随代码入库的汇总
    main_repo_root: Path  # 只读参照（现有 data/ 面板与原始归档，审计用）
    proxy: str | None
    timeout_sec: int
    max_attempts: int
    rate_per_sec: float
    rest_rate_per_sec: float
    funding_rate_per_sec: float
    backoff_base_sec: float
    backoff_cap_sec: float
    workers: int
    cpu_threads: int
    min_free_gb: float
    min_free_frac: float
    start: date  # 历史覆盖起点（含）
    end: date  # 历史覆盖终点（含）：null = 上一个完整自然月的最后一天
    core_start: date  # 核心完整窗起点：下载时优先于更早的扩展窗
    checksum_monthly: str
    checksum_daily: str
    checksum_sample_frac: float

    # -- 路径 ---------------------------------------------------------------------------
    @property
    def manifest_dir(self) -> Path:
        return self.root / "binance" / "_manifest"

    @property
    def state_path(self) -> Path:
        return self.root / "binance" / "_state.sqlite"

    @property
    def lock_dir(self) -> Path:
        return self.root / "binance" / "_locks"

    def dataset_dir(self, dataset: str) -> Path:
        return self.root / "binance" / dataset

    def raw_dir(self, dataset: str) -> Path:
        return self.dataset_dir(dataset) / "raw"

    def checksum_policy(self, dataset: str, freq: str) -> str:
        return self.checksum_monthly if freq == "monthly" else self.checksum_daily

    def reference_data(self, *parts: str) -> Path:
        """主仓库现有数据的只读路径，如 ``reference_data("metrics_panel")``。"""
        return self.main_repo_root.joinpath("data", *parts)


def previous_month_end(now: datetime) -> date:
    """上一个完整自然月的最后一天（与共享底座 ``previous_month_end`` 同一约定）。"""
    return now.date().replace(day=1) - timedelta(days=1)


def _reject_unknown(section: Any, name: str, allowed: frozenset[str]) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"{name} 必须是映射")
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ValueError(f"{name} 含不认识的键: {unknown}（只允许 {sorted(allowed)}；数据底座配置不得出现 macro 段或改写口径的键）")


def _to_date(value: Any, name: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        return datetime.fromisoformat(value.strip()).date()
    raise ValueError(f"{name} 无法解析为日期: {value!r}")


def _resolve(value: Any, name: str) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()
def load_data_ext_config(
    path: str | Path | None = None, *, root: str | Path | None = None, proxy: str | None = None, workers: int | None = None,
    main_repo_root: str | Path | None = None, now: datetime | None = None,
) -> DataExtConfig:
    """读取并校验配置。``root`` / ``main_repo_root`` 的优先级：命令行 > 环境变量 > 配置文件；``now`` 供测试注入。"""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    _reject_unknown(cfg, "配置顶层", frozenset(SECTIONS))
    sections = {name: (cfg.get(name) or {}) for name in SECTIONS}
    for name, body in sections.items():
        _reject_unknown(body, name, SECTIONS[name])
    run, window, network, resources = sections["run"], sections["window"], sections["network"], sections["resources"]
    checksum, storage, reference = sections["checksum"], sections["storage"], sections["reference"]
    start = _to_date(window.get("start"), "window.start")
    if start is None:
        raise ValueError("配置缺少 window.start")
    now = now or datetime.now(UTC)
    end = _to_date(window.get("end"), "window.end") or previous_month_end(now)
    core_start = _to_date(window.get("core_start"), "window.core_start") or start
    if end < start or not start <= core_start <= end:
        raise ValueError("window 必须满足 start <= core_start <= end")
    n_workers = int(WORKER_CAP if workers is None else workers)
    if not 1 <= n_workers <= WORKER_CAP:
        raise ValueError(f"workers 必须在 1 ~ {WORKER_CAP} 之间（同一数据源并发下载上限），得到 {n_workers}")
    cpu_threads = int(resources.get("cpu_threads", CPU_THREADS))
    if not 1 <= cpu_threads <= CPU_THREADS:
        raise ValueError(f"resources.cpu_threads 必须在 1 ~ {CPU_THREADS} 之间，得到 {cpu_threads}")
    policies = {"monthly": checksum.get("monthly", "sample"), "daily": checksum.get("daily", "sample")}
    if any(str(policy) not in CHECKSUM_POLICIES for policy in policies.values()):
        raise ValueError(f"checksum.monthly / daily 只能是 {CHECKSUM_POLICIES}，得到 {policies}")
    sample_frac = float(checksum.get("sample_frac", 0.02))
    if not 0.0 <= sample_frac <= 1.0:
        raise ValueError("checksum.sample_frac 必须在 0 ~ 1 之间")
    resolved_root = root or os.environ.get(ENV_ROOT) or storage.get("root", "data_ext")
    resolved_repo = main_repo_root or os.environ.get(ENV_MAIN_REPO) or reference.get("main_repo_root", ".")
    resolved_proxy = proxy if proxy is not None else network.get("proxy")
    max_attempts = int(network.get("max_attempts", 6))
    if max_attempts < 1:
        raise ValueError("network.max_attempts 必须 >= 1")
    return DataExtConfig(
        # 汇总报告固定落在 <run.reports_dir>/data_ext/：不与各策略分支的 reports/ 子目录混放（AGENTS.md 第 4 节）
        root=_resolve(resolved_root, "storage.root"), reports_dir=_resolve(run.get("reports_dir", "reports"), "run.reports_dir") / "data_ext",
        main_repo_root=_resolve(resolved_repo, "reference.main_repo_root"),
        proxy=(str(resolved_proxy) if resolved_proxy else None), timeout_sec=int(network.get("timeout_sec", 60)),
        max_attempts=max_attempts, rate_per_sec=float(network.get("rate_per_sec", 30.0)),
        rest_rate_per_sec=float(network.get("rest_rate_per_sec", 10.0)),
        funding_rate_per_sec=float(network.get("funding_rate_per_sec", 1.5)),
        backoff_base_sec=float(network.get("backoff_base_sec", 1.0)), backoff_cap_sec=float(network.get("backoff_cap_sec", 60.0)),
        workers=n_workers, cpu_threads=cpu_threads, min_free_gb=float(resources.get("min_free_gb", 100.0)),
        min_free_frac=float(resources.get("min_free_frac", 0.20)), start=start, end=end, core_start=core_start,
        checksum_monthly=str(policies["monthly"]), checksum_daily=str(policies["daily"]), checksum_sample_frac=sample_frac,
    )
