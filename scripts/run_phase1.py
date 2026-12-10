#!/usr/bin/env python
"""一键运行阶段一滚动基线：面板 → 18 因子 → 裁判层 → Purged Walk-Forward → 多空组合 → 扣费账本 → 报告。

产物分两处：
* `outputs/<run_id>/`（不入库）：全部明细——配置快照、样本外预测、逐期账本、四档成本净值、持仓、分层、压力测试、逐折信息等；
* `reports/<run_id>/`（随代码入库）：运行汇总 `summary.md` / `summary.json` / `config_snapshot.yaml`。
模型超参只来自配置文件，本脚本不提供任何调参入口。

用法：
    uv run python scripts/run_phase1.py --config configs/phase1_baseline.yaml --offset-hours 0 4   # 两个调仓相位
    uv run python scripts/run_phase1.py --offset-hours 4                                          # 鲁棒性复测相位
    uv run python scripts/run_phase1.py --smoke-test                                              # 合成面板冒烟（无需本地数据）

退出码：流程跑完即为 0（验收门槛是否达标见终端汇总与 summary.json，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config  # noqa: E402
from src.pipeline import make_console, run_phase1  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段一 LightGBM 滚动基线（Purged Walk-Forward，含资金费率与成本的账本）")
    parser.add_argument("--config", default="configs/phase1_baseline.yaml", help="项目配置文件")
    parser.add_argument(
        "--offset-hours", type=int, nargs="+", default=None,
        help="调仓相位（小时），覆盖配置；可给多个，如 `--offset-hours 0 4`",
    )
    parser.add_argument("--smoke-test", action="store_true", help="用合成面板跑通全流程（不读取本地面板）")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--no-save", action="store_true", help="只打印汇总，不写入 outputs/")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_phase1(
        cfg,
        offsets=args.offset_hours,
        run_id=args.run_id,
        smoke=args.smoke_test,
        save=not args.no_save,
        console=make_console(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
