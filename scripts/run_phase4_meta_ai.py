#!/usr/bin/env python
"""一键运行阶段四 Stage 2 分支二（AI Meta-Labeling + 因果前向 HMM，docs/PHASE4_STAGE2_SPEC.md 第 3 节）：

候选池（分支一经文件接口导出的 `trades.csv`）→ 16 个因果特征（4H 柱 + 22:00 UTC 宏观日线 + 逐折 HMM 前向过滤）
→ 12 折季度 Purged Expanding Walk-Forward（锁定的 LightGBM）→ 盈利概率 → `meta_multipliers.parquet` → 诊断报告
→ 经 `scripts/run_phase4_cta.py --entry-multipliers` 回放统一账本。

分支隔离：本脚本与 `src/meta_ai/` 都不导入 `src/cta/`，两个分支只经文件衔接——
* 读：`outputs/p4_cta_ls_fguard_fulltrain/trades.csv`（分支一 CLI 导出的候选池）；
* 写：`outputs/<run_id>/meta_multipliers.parquet`，由分支一的命令行读入回放（默认在本脚本末尾以子进程调用完成，
  `--no-replay` 可跳过后手动回放）。

产物分两处：
* `outputs/<run_id>/`（不入库）：`meta_multipliers.parquet`、`oos_predictions.parquet`、诊断副本，以及回放的全部明细；
* `reports/meta_ai/<run_id>/`（随代码入库）：`ai_diagnostics.json` / `ai_diagnostics.md` 与回放的运行汇总
  `summary.md` / `summary.json` / `config_snapshot.yaml`。

全部规则常数只来自配置文件（`configs/meta_ai/*.yaml` 与共享的 `configs/base.yaml`），本脚本不提供任何调参入口。

用法：
    # 正式实验：先导出候选池，再训练 + 回放（A1 / A2 各一次）
    uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_ls_fguard_fulltrain.yaml --no-reports --run-id p4_cta_ls_fguard_fulltrain
    uv run python scripts/run_phase4_meta_ai.py --config configs/meta_ai/p4s2_ai_a1_filter.yaml --run-id p4s2_ai_a1_filter
    uv run python scripts/run_phase4_meta_ai.py --config configs/meta_ai/p4s2_ai_a2_sizing.yaml --run-id p4s2_ai_a2_sizing
    # 冒烟：合成面板上把“导出候选池 → 训练 → 回放”整条文件接口链路跑通（产物只进临时目录，不写 outputs/ 与 reports/）
    uv run python scripts/run_phase4_meta_ai.py --smoke-test

退出码：流程跑完即为 0（是否有预测能力见诊断报告，不与程序错误混淆）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import load_config  # noqa: E402
from src.meta_ai.pipeline import make_console, run_phase4_meta_ai  # noqa: E402

CTA_CLI = _ROOT / "scripts" / "run_phase4_cta.py"  # 分支一的命令行：只以子进程调用，不导入
DEFAULT_CONFIG = "configs/meta_ai/p4s2_ai_a1_filter.yaml"
SMOKE_CANDIDATES_RUN_ID = "p4s2_smoke_candidates"
SMOKE_REPLAY_RUN_ID = "p4s2_smoke_replay"


def _resolve(path: str) -> Path:
    """相对路径按“当前工作目录 → 仓库根目录”解析。"""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return _ROOT / candidate


def _run_cta_cli(config: Path, *extra: str, stream: bool = False) -> subprocess.CompletedProcess[str] | int:
    """以子进程运行分支一的命令行（文件接口）。``stream`` 时输出直接透传到终端，否则捕获后返回。"""
    command = [sys.executable, str(CTA_CLI), "--config", str(config), *extra]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # 子进程的输出按 UTF-8 解码，不依赖本机代码页
    if stream:
        return subprocess.run(command, cwd=str(_ROOT), env=env, check=False).returncode
    return subprocess.run(command, cwd=str(_ROOT), env=env, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _smoke_config(cfg: dict, folder: Path) -> Path:
    """把配置复制一份并把产物目录指到临时目录（冒烟不污染 outputs/ 与 reports/）。"""
    smoke_cfg = dict(cfg)
    smoke_cfg["run"] = {**(cfg.get("run") or {}), "output_dir": str(folder)}
    path = folder / "smoke_config.yaml"
    path.write_text(yaml.safe_dump(smoke_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def smoke_test(config: Path, *, run_id: str | None = None, console=None) -> dict:
    """合成面板冒烟：分支一 CLI 导出候选池 → 训练产出乘数表 → 分支一 CLI 带乘数回放，全程只写临时目录。返回诊断字典。"""
    con = console or make_console()
    cfg = load_config(config)
    with tempfile.TemporaryDirectory(prefix="p4s2_ai_smoke_") as tmp:
        folder = Path(tmp)
        smoke_cfg = _smoke_config(cfg, folder)
        con.print("[smoke 1/3] 分支一命令行在合成面板上导出候选交易表 ...")
        proc = _run_cta_cli(smoke_cfg, "--smoke-test", "--no-reports", "--run-id", SMOKE_CANDIDATES_RUN_ID)
        if proc.returncode != 0:
            raise RuntimeError(f"导出候选池的子进程失败（退出码 {proc.returncode}）：\n{proc.stderr[-2000:]}")
        diagnostics = run_phase4_meta_ai(
            cfg, candidates=folder / SMOKE_CANDIDATES_RUN_ID / "trades.csv", smoke=True, save=True, run_id=run_id,
            console=con, write_report=False, smoke_dir=folder,
        )
        multipliers = Path(diagnostics["output_dir"]) / "meta_multipliers.parquet"
        con.print("[smoke 3/3] 分支一命令行带乘数表回放统一账本 ...")
        proc = _run_cta_cli(
            smoke_cfg, "--smoke-test", "--no-reports", "--run-id", SMOKE_REPLAY_RUN_ID, "--entry-multipliers", str(multipliers)
        )
        if proc.returncode != 0:
            raise RuntimeError(f"回放的子进程失败（退出码 {proc.returncode}）：\n{proc.stderr[-2000:]}")
        replay = json.loads((folder / SMOKE_REPLAY_RUN_ID / "summary.json").read_text(encoding="utf-8"))
        used = replay.get("stage2", {}).get("entry_multipliers", {}).get("n_rows")
        if used != diagnostics["mapping_stats"]["n_rows"]:
            raise RuntimeError(f"回放读入的乘数表有 {used} 行，与产出的 {diagnostics['mapping_stats']['n_rows']} 行不一致")
        diagnostics["smoke_replay"] = {
            "n_candidates": replay["stage2"]["entries"].get("n_candidates", 0),
            "n_open_end": replay["trades"]["n_open_end"],
            "n_trades": replay["trades"]["n_trades"],
            "entry_multipliers": replay["stage2"]["entry_multipliers"],
        }
    con.print(
        "[green]冒烟通过：候选池 → 乘数表 → 回放的文件接口链路跑通（合成数据只用于验证流程，指标没有实际意义；"
        "产物只写临时目录，已清理）。[/green]"
    )
    return diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段四 Stage 2 分支二：AI Meta-Labeling + 因果前向 HMM（候选池 → 16 特征 → Purged Walk-Forward → 乘数表 → 回放）"
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="分支二配置文件（configs/meta_ai/*.yaml）")
    parser.add_argument("--smoke-test", action="store_true", help="合成面板冒烟：导出候选池 → 训练 → 回放，只写临时目录")
    parser.add_argument("--run-id", default=None, help="输出子目录名；缺省为 <run_name>_<UTC 时间>")
    parser.add_argument("--no-save", action="store_true", help="只打印诊断，不写入任何文件（不回放）")
    parser.add_argument("--no-report", action="store_true", help="不把诊断汇总写进 reports/")
    parser.add_argument("--no-replay", action="store_true", help="只训练并产出乘数表，不调用分支一命令行回放")
    args = parser.parse_args(argv)

    config = _resolve(args.config)
    console = make_console()
    if args.smoke_test:
        smoke_test(config, run_id=args.run_id, console=console)
        return 0
    diagnostics = run_phase4_meta_ai(
        load_config(config), run_id=args.run_id, save=not args.no_save, console=console, write_report=not args.no_report
    )
    run_id = diagnostics["run_id"]
    if args.no_save or args.no_replay:
        if not args.no_save:
            console.print("未回放。手动回放统一账本：")
            console.print(
                f"  uv run python scripts/run_phase4_cta.py --config {config.as_posix()} "
                f"--entry-multipliers outputs/{run_id}/meta_multipliers.parquet --run-id {run_id}"
            )
        return 0
    console.print("经分支一命令行回放统一账本（外部入场权重乘数）...")
    code = _run_cta_cli(
        config, "--entry-multipliers", str(Path(diagnostics["output_dir"]) / "meta_multipliers.parquet"), "--run-id", run_id, stream=True
    )
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
