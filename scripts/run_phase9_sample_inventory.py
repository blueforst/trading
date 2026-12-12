#!/usr/bin/env python
"""阶段九独立 AI 线：12 折真实样本盘点（docs/PHASE9_INDEP_AI_AND_CTRL_SPEC.md 2.5；任务书一.3）。

只读本地 `data/panel/`（零新下载），按月度成熟 Top-20 币池、4H 决策时钟、168h 输入窗口与 24H 标签口径，逐折盘点
拟合 / 验证 / 测试的独立 4H 截面数与币种窗口数，以及因「历史不足 180 天 / 缺线超标 / 标签缺失 / 24h 跨界隔离」
分别剔除的样本数（每条漏斗恒等式闭合）。盘点只依赖数据口径，与用哪一份模型配置无关，所以缺省读 B1 的配置。

产物：
* `reports/indep_ai/phase9_sample_inventory/sample_inventory.md` / `.json` / `config_snapshot.yaml`（随代码入库）；
* `--smoke-test`：合成面板跑通同一条流程，只写 `outputs/smoke_phase9_sample_inventory/`，不写 `reports/`。

用法：
    uv run python scripts/run_phase9_sample_inventory.py
    uv run python scripts/run_phase9_sample_inventory.py --smoke-test

退出码：盘点写完即为 0（不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config  # noqa: E402
from src.indep_ai.pipeline import run_sample_inventory  # noqa: E402
from src.indep_ai.report import make_console  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段九独立 AI 线：12 折真实样本盘点（只读本地 data/panel/，零新下载）")
    parser.add_argument(
        "--config", default="configs/indep_ai/p9_ai_b1_ridge.yaml",
        help="数据口径所在的配置（盘点与模型无关，六份 AI 配置的数据段逐键相同）",
    )
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通流程（不读取本地面板，只写 outputs/）")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入任何文件")
    args = parser.parse_args(argv)
    run_sample_inventory(load_config(args.config), smoke=args.smoke_test, save=not args.no_save, console=make_console())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
