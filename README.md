# crypto_xs_quant

Binance U 本位永续合约横截面多空量化系统。

- 工程铁律与提交规范：[`AGENTS.md`](AGENTS.md)
- 阶段一数学口径与架构规格：[`docs/PHASE1_SPEC.md`](docs/PHASE1_SPEC.md)
- 阶段一启动任务书：[`docs/TASK_BRIEF.md`](docs/TASK_BRIEF.md)
- 研发进度日志：[`PROGRESS.md`](PROGRESS.md)

## 快速开始（uv）

```bash
uv sync --extra ingest                 # 安装依赖（含 kline_data 下载依赖）
uv run pytest -q                       # 全量测试（含防泄露闸门）
uv run --extra ingest python scripts/build_panel.py --ingest   # 拉取数据并构建全市场面板
uv run python scripts/run_phase1.py --config configs/phase1_baseline.yaml --offset-hours 0 4   # 滚动基线（两个调仓相位）
uv run python scripts/run_phase1.py --smoke-test                                               # 合成面板冒烟（无需本地数据）
```

## 仓库结构

```
src/data/      数据接入（kline_data 对接）与全市场面板构建
src/judge/     【锁定裁判层】币池、标签、切分、组合、回测账本、指标
src/factors/   【实验层】因子注册表与一期 18 个种子因子
src/models/    【实验层】统一模型接口与 LightGBM 基线
src/pipeline.py  【实验层】端到端编排（因子 → 裁判层 → 滚动训练 → 组合 → 账本 → outputs/<run_id>/ 报告）
scripts/       脚本入口（build_panel.py / run_phase1.py）
configs/       YAML 配置
tests/         防泄露、账务、端到端冒烟测试
reports/       运行汇总（随代码入库）：reports/<run_id>/ 下的 summary.md / summary.json / config_snapshot.yaml
data/ outputs/ 本地数据与实验明细（不入库）
```
