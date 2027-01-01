"""【模拟盘 v2 · safety】安全边界的唯一登记处：对 ``src/paper_v2/*.py`` 与 ``scripts/run_paper_v2.py`` 做 AST + 正则全文件扫描（docs/PHASE34_REGISTER.md
口径 K34-6 / K34-9 ①）。测试硬锁 ``tests/test_phase34_paper_v2.py`` 与交付门禁 ``src/joint/compare_p34.py`` 的 ``K_PAPER_V2_34`` ① 都只调用这里，
不各留一份禁令清单。

三项检查：① 禁令记号（私钥 / 鉴权头 / 下单路径 / 环境变量密钥 / 内建 ``eval`` / ``exec`` / 以写模式打开文件）；② AST 导入（``requests`` /
``ccxt`` / ``websocket`` / ``subprocess`` / ``urllib`` / ``http`` / ``socket`` 等网络与进程模块，以及旧模拟盘 ``src.paper``）；③ URL 路径只能落在
: data:`config_v2.READ_ONLY_PATH_WHITELIST` 的只读公共行情白名单里（且只许出现在 ``config_v2.py`` 的白名单常量行），不得出现任何主机名。

本模块是禁令记号的**定义处**（记号以数据形式出现在源码里），所以不对自己做①③两项文本扫描；②导入扫描照扫。只有纯函数。
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterable

from . import config_v2 as cf

SCANNER_MODULE = "safety.py"
PACKAGE_DIR = "src/paper_v2"
CLI_SCRIPT = "scripts/run_paper_v2.py"
FORBIDDEN_IMPORTS: tuple[str, ...] = ("requests", "ccxt", "websocket", "websockets", "subprocess", "urllib", "http", "socket", "aiohttp", "ftplib", "smtplib", "ssl")
FORBIDDEN_TOKENS: tuple[str, ...] = (
    r"api[_-]?key", r"secret", r"private[_-]?key", r"x-mbx", r"signature", r"newClientOrder", r"listenKey", r"hmac", r"/fapi/v1/order", r"/fapi/v1/leverage",
    r"/fapi/v1/positionMargin", r"\bPOST\b", r"\bDELETE\b", r"os\.environ", r"getenv", r"(?<![\w.])eval\(", r"(?<![\w.])exec\(", r"__import__",
    r"(?<![\w.])open\([^)]*[\"']w",  # 内建 eval / exec / 以写模式打开文件都不许（方法调用 .eval() 不算；落盘走 Path.write_text）
)
URL_PATTERN = r"/fapi/v1/[A-Za-z]+(?:/[A-Za-z]+)?"
HOST_PATTERN = r"fapi" + r"\." + r"binance" + r"\." + r"com"  # 主机名拆开写：本模块自己的源码不含完整主机名


def package_sources(root: Path) -> list[Path]:
    """登记的受检文件：包内全部 ``*.py`` + 入口脚本（缺任何一个即抛 :class:`FileNotFoundError`，不静默少扫）。"""
    package = sorted((root / PACKAGE_DIR).glob("*.py"))
    cli = root / CLI_SCRIPT
    if not package or not cli.is_file():
        raise FileNotFoundError(f"受检文件不全：{root / PACKAGE_DIR} 下 {len(package)} 个模块，入口 {cli.as_posix()} 在 = {cli.is_file()}")
    return [*package, cli]


def scan_sources(sources: Iterable[Path], *, allowed_paths: tuple[str, ...] = cf.READ_ONLY_PATH_WHITELIST) -> list[str]:
    """逐文件三项扫描，返回违规清单（空 = 0 违规）。任何一项失败都只登记、不抛，由调用方决定是否 fail-closed。"""
    problems: list[str] = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        name = path.name
        scanner = name == SCANNER_MODULE
        if not scanner:
            for token in FORBIDDEN_TOKENS:
                if re.search(token, text, flags=re.IGNORECASE):
                    problems.append(f"{name} 出现了禁止的记号 {token!r}")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                        problems.append(f"{name} 导入了 {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_name = node.module.split(".")[0]
                if root_name in FORBIDDEN_IMPORTS:
                    problems.append(f"{name} 导入了 {node.module}")
                if node.module == "src.paper" or node.module.startswith("src.paper."):
                    problems.append(f"{name} 导入了旧模拟盘 {node.module}")
        if not scanner:
            found = set(re.findall(URL_PATTERN, text))
            if found - set(allowed_paths):
                problems.append(f"{name} 出现了白名单之外的路径 {sorted(found - set(allowed_paths))}")
            if found and not (name == "config_v2.py" and all(line.strip().startswith('"/fapi/') for line in text.splitlines() if "/fapi/" in line)):
                problems.append(f"{name} 的行情路径不在 config_v2.py 的白名单常量行里")
            if re.search(HOST_PATTERN, text):
                problems.append(f"{name} 出现了主机名（零网络）")
    return problems


__all__ = ["SCANNER_MODULE", "PACKAGE_DIR", "CLI_SCRIPT", "FORBIDDEN_IMPORTS", "FORBIDDEN_TOKENS", "URL_PATTERN", "HOST_PATTERN", "package_sources", "scan_sources"]
