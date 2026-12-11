# crypto_xs_quant

Binance U 本位永续合约量化系统：横截面多空（路线 A，已归档）与 Top 10 主流币多周期趋势跟随 CTA（路线 B2，阶段四）。

- 工程铁律与提交规范：[`AGENTS.md`](AGENTS.md)
- 阶段一数学口径与架构规格：[`docs/PHASE1_SPEC.md`](docs/PHASE1_SPEC.md)
- 阶段一启动任务书：[`docs/TASK_BRIEF.md`](docs/TASK_BRIEF.md)
- 阶段一 v2 增量规格（裁判层扩展 + 5 组受控消融）：[`docs/PHASE1_V2_SPEC.md`](docs/PHASE1_V2_SPEC.md) / [`docs/TASK_BRIEF_V2.md`](docs/TASK_BRIEF_V2.md)
- 阶段三 Crypto-STF 规格与任务书（时空多任务模型 + 宏观状态）：[`docs/PHASE3_STF_SPEC.md`](docs/PHASE3_STF_SPEC.md) / [`docs/TASK_BRIEF_PHASE3.md`](docs/TASK_BRIEF_PHASE3.md)
- 阶段三 v2 规格与任务书（非对称目标 + 组合 PnL 损失 + 空头风控）：[`docs/PHASE3_V2_SPEC.md`](docs/PHASE3_V2_SPEC.md) / [`docs/TASK_BRIEF_PHASE3_V2.md`](docs/TASK_BRIEF_PHASE3_V2.md)
- 阶段四规格与任务书（路线 B2：Top 10 主流币多周期趋势跟随 CTA 纯规则基线）：[`docs/PHASE4_CTA_SPEC.md`](docs/PHASE4_CTA_SPEC.md) / [`docs/TASK_BRIEF_PHASE4.md`](docs/TASK_BRIEF_PHASE4.md)
- 研发进度日志：[`PROGRESS.md`](PROGRESS.md)

## 快速开始（uv）

```bash
uv sync --extra ingest                 # 安装依赖（含 kline_data 下载依赖）
uv run pytest -q                       # 全量测试（含防泄露闸门）
uv run --extra ingest python scripts/build_panel.py --ingest   # 拉取数据并构建全市场面板
uv run python scripts/run_phase1.py --config configs/phase1_baseline.yaml --offset-hours 0 4   # 滚动基线（两个调仓相位）
uv run python scripts/run_phase1.py --config configs/p1v2_expE_net_24h_ema.yaml --offset-hours 0 12 --run-id p1v2_expE_net_24h_ema   # v2 消融实验之一
uv run python scripts/compare_runs.py --gate1 passed --gate1-note "uv run pytest -q → 253 passed"   # 基线 + Exp A~E 的横向对比
uv run python scripts/run_phase1.py --smoke-test                                               # 合成面板冒烟（无需本地数据）
uv sync --extra ingest --extra dl      # 阶段三另需 PyTorch（CUDA）与 yfinance
uv run python scripts/build_macro.py --proxy http://127.0.0.1:7897   # 拉取宏观日线（QQQ / DXY / VIX）；Yahoo 直连不通时走本机代理
uv run python scripts/run_phase3.py --config configs/p3_stf_s2_only.yaml --run-id p3_stf_s2_only   # 阶段三 Run 1（纯 Stage 2，本地 3060 约 45 分钟）
uv run python scripts/run_phase3.py --config configs/p3_stf_pretrain_s1s2.yaml --run-id p3_stf_pretrain_s1s2   # 阶段三 Run 2（每折 Stage 1 + Stage 2，约 100 分钟）；中断后加 --resume
uv run python scripts/compare_runs.py --matrix phase3 --gate1 passed --gate1-note "uv run pytest -q → 413 passed"   # 基线 + Exp E + P3-Run1 + P3-Run2 的横向对比
uv run python scripts/run_phase3.py --smoke-test   # 阶段三冒烟（合成面板，本地 3060 约 20 秒）
uv run python scripts/run_phase3.py --config configs/p35_stf_volscaled.yaml --run-id p35_stf_volscaled   # 阶段三 v2 P3.5-Run1（非对称目标 + 修训练动力学，约 28 分钟）
uv run python scripts/run_phase3.py --config configs/p35_stf_pnl_loss.yaml --run-id p35_stf_pnl_loss   # 阶段三 v2 P3.5-Run2（组合 PnL 损失，约 21 分钟）
uv run python scripts/run_phase3.py --config configs/p35_stf_pnl_guarded.yaml --run-id p35_stf_pnl_guarded --reuse-predictions outputs/p35_stf_pnl_loss   # 阶段三 v2 P3.5-Run3（复用 Run 2 的预测 + 双空头保护，约 1 分钟）
uv run python scripts/compare_runs.py --matrix phase3_v2 --gate1 passed --gate1-note "uv run pytest -q → 487 passed"   # Exp E + P3-Run1 / Run2 + P3.5-Run1 / Run2 / Run3 的横向对比 + 空头毒区诊断
uv run python scripts/run_phase4_cta.py --smoke-test   # 阶段四冒烟（合成面板，无需本地数据，约 3 秒）
uv run python scripts/run_phase4_cta.py --config configs/p4_cta_long_short.yaml --run-id p4_cta_long_short   # 阶段四 P4-Run1（多空双向趋势 CTA，纯规则、无需 GPU，本地 CPU 约 50 秒）
uv run python scripts/run_phase4_cta.py --config configs/p4_cta_long_only.yaml --run-id p4_cta_long_only   # 阶段四 P4-Run2（纯多头）
uv run python scripts/run_phase4_cta.py --config configs/p4_cta_ls_fguard.yaml --run-id p4_cta_ls_fguard   # 阶段四 P4-Run3（多空 + 资金费率防拥挤）
uv run python scripts/compare_cta.py --gate1 passed --gate1-note "uv run pytest -q → 559 passed"   # 三场 CTA + BTC 买入持有 + Exp E 的横向对比
```

## 仓库结构

```
src/data/      数据接入（kline_data 对接）、全市场面板构建、宏观日线（macro.py）
src/judge/     【锁定裁判层】币池、标签、切分、组合、回测账本、指标
src/factors/   【实验层】因子注册表与一期 18 个种子因子
src/models/    【实验层】统一模型接口与 LightGBM 基线
src/pipeline.py  【实验层】端到端编排（因子 → 裁判层 → 滚动训练 → 组合 → 账本 → outputs/<run_id>/ 报告）
src/dl/        【实验层】阶段三 Crypto-STF：序列数据集、模型、损失、Stage 1 预训练、训练循环
src/phase3.py  【实验层】阶段三端到端编排（面板 + 宏观 → 季度扩展滚动训练 → 裁判层 → 报告）
src/compare.py   【实验层】多次运行的横向对比汇总（读取已落盘的 summary.json；阶段三 v2 另在已有的样本外预测上重放空头保护诊断）
src/cta/        【实验层】阶段四 CTA：月度 Top 10 币池、4H 趋势信号、逐小时事件驱动账本、端到端编排与横向对比（纯规则，不含模型）
scripts/       脚本入口（build_panel.py / run_phase1.py / compare_runs.py / build_macro.py / run_phase3.py / run_phase4_cta.py / compare_cta.py）
configs/       YAML 配置（phase1_baseline.yaml、v2 消融 p1v2_exp*.yaml、阶段三 p3_stf_*.yaml 与 p35_stf_*.yaml、阶段四 p4_cta_*.yaml）
tests/         防泄露、账务、端到端冒烟测试
reports/       运行汇总（随代码入库）：reports/<run_id>/ 下的 summary.md / summary.json / config_snapshot.yaml；reports/phase1_v2_ablation/、reports/phase3_stf_ablation/、reports/phase3_v2_ablation/ 与 reports/phase4_cta_baseline/ 为横向对比
data/ outputs/ 本地数据与实验明细（不入库）
```
