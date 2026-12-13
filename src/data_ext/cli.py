"""命令行公共部分：参数解析、配置加载、HTTP 客户端与日志。脚本入口在 ``scripts/data_ext/``。"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import DataExtConfig, load_data_ext_config
from .http import HttpClient
from .vision import DATASETS


class Log:
    """带 UTC 时间戳的行日志，同时写 ``log_path``（给了的话）。"""

    def __init__(self, log_path: Path | None = None) -> None:
        self.path = log_path
        self.t0 = time.perf_counter()
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        from datetime import datetime, timezone

        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"{stamp} [{time.perf_counter() - self.t0:9.1f}s] {message}"
        print(line, flush=True)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def base_parser(description: str, datasets: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/data_ext.yaml", help="数据扩展配置（默认 configs/data_ext.yaml）")
    parser.add_argument("--root", default=None, help="数据落盘根目录（覆盖配置 storage.root 与环境变量 DATA_EXT_ROOT）")
    parser.add_argument("--proxy", default=None, help="HTTP 代理，如 http://127.0.0.1:7897（覆盖配置 network.proxy）")
    parser.add_argument("--workers", type=int, default=None, help="同一数据源并发下载路数（上限 4，覆盖配置）")
    parser.add_argument("--main-repo-root", default=None, help="主仓库根目录（只读参照现有 data/，审计用）")
    parser.add_argument(
        "--through-yesterday", action="store_true",
        help="把下载窗口终点从「上一个完整自然月」延长到昨天（只影响日度归档，例如 metrics 的当月已完成日期）",
    )
    if datasets:
        parser.add_argument(
            "--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS),
            help="要处理的数据集（默认全部；按给定顺序处理）",
        )
    return parser


def make_config(args: argparse.Namespace) -> DataExtConfig:
    cfg = load_data_ext_config(args.config, root=args.root, proxy=args.proxy, workers=args.workers, main_repo_root=args.main_repo_root)
    if getattr(args, "through_yesterday", False):
        cfg = replace(cfg, end=datetime.now(timezone.utc).date() - timedelta(days=1))
    return cfg


def make_client(cfg: DataExtConfig) -> HttpClient:
    """归档源与 REST 各用一个闸门：并发都不超过 ``cfg.workers``，REST 另有更低的每秒请求上限。"""
    client = HttpClient(
        proxy=cfg.proxy, timeout_sec=cfg.timeout_sec, workers=cfg.workers, rate_per_sec=cfg.rate_per_sec,
        max_attempts=cfg.max_attempts, backoff_base=cfg.backoff_base_sec, backoff_cap=cfg.backoff_cap_sec,
    )
    client.gate("fapi", workers=cfg.workers, rate_per_sec=cfg.rest_rate_per_sec)
    return client


def describe(cfg: DataExtConfig, log: Any = print) -> None:
    log(f"[cfg] root={cfg.root} proxy={cfg.proxy or '直连'} workers={cfg.workers} cpu_threads={cfg.cpu_threads} "
        f"window={cfg.start} ~ {cfg.end} core_start={cfg.core_start} main_repo_root={cfg.main_repo_root}")


def fail(message: str, code: int = 1) -> int:
    print(message, file=sys.stderr, flush=True)
    return code
