# crypto_xs_quant

Binance U 本位永续合约主流币 CTA 与双分支量化系统：**纯规则 CTA**（分支一，已跑通 Stage 1 基线）与 **AI Meta-Labeling / 体制识别**（分支二，预留），两者共用同一份数据面板与同一套锁定的裁判口径。

- 工程铁律与提交规范：[`AGENTS.md`](AGENTS.md)
- 阶段四规格与任务书（Top 10 主流币多周期趋势跟随 CTA）：[`docs/PHASE4_CTA_SPEC.md`](docs/PHASE4_CTA_SPEC.md) / [`docs/TASK_BRIEF_PHASE4.md`](docs/TASK_BRIEF_PHASE4.md)
- 仓库整理任务书：[`docs/TASK_BRIEF_REPO_CLEANUP.md`](docs/TASK_BRIEF_REPO_CLEANUP.md)
- 研发进度日志：[`PROGRESS.md`](PROGRESS.md)
- 路线 A（24H 山寨币横截面多空，已归档）：日志与旧规格书在 [`archive/route_a_xs/`](archive/route_a_xs/)，完整代码在 Git Tag `archive/route-a-final`

## 仓库结构

```
AGENTS.md / README.md / PROGRESS.md
configs/
  base.yaml            共享数据底座配置（面板 + 宏观日线），两个分支共用
  cta/                 分支一：纯规则 CTA 的锁定配置（p4_cta_long_short / long_only / ls_fguard）
  meta_ai/             分支二：AI 分支配置（预留）
src/
  config.py            共享配置加载
  data/                共享数据底座：数据接入（ingest）、面板构建（panel_builder）、宏观日线（macro）、合成数据（synthetic）
  judge/               锁定裁判层：币池、标签、Purged 切分、组合、回测账本、指标（逻辑不得修改）
  cta/                 分支一：月度币池、4H 信号、逐小时账本、端到端编排、横向对比
  meta_ai/             分支二：预留骨架
scripts/
  build_panel.py       构建全市场 1H 面板（可选 --ingest 先拉取 / 增量更新）
  build_macro.py       拉取宏观日线（QQQ / DXY / VIX）并计算防前视对齐的状态
  run_phase4_cta.py    纯规则 CTA 入口（支持 --smoke-test）
  compare_cta.py       三场 CTA 横向对比
tests/                 防泄露闸门、裁判层账务、数据层、CTA 信号与撮合、对比报告
reports/               运行汇总（随代码入库）：cta/<run_id>/ 与 cta/phase4_cta_baseline/；health/ 下是面板与宏观数据体检
archive/route_a_xs/    路线 A 只读归档：完整日志、旧规格书与任务书、两份最终对比矩阵
docs/                  现行规格书与任务书
data/ outputs/         本地数据与实验明细（不入库）
```

## 环境初始化

```bash
uv sync --extra ingest --extra macro   # 安装依赖（含 kline_data 下载依赖与 yfinance；只跑回测用 uv sync 即可）
uv run pytest -q                       # 全量测试（含数据层 / 裁判层防泄露闸门与 CTA 全套）
```

## 数据构建

```bash
uv run --extra ingest python scripts/build_panel.py --ingest   # 拉取 Binance UM 1H 数据并构建按月分区面板（断点续传）
uv run python scripts/build_panel.py                           # 只用本地已有数据重建面板
uv run --extra macro python scripts/build_macro.py --proxy http://127.0.0.1:7897   # 拉取宏观日线；Yahoo 直连不通时走本机代理
uv run --extra macro python scripts/build_macro.py --rebuild-only                   # 不联网：只用已落盘的日线重算状态与体检
```

数据配方（下载起始日、合约类型、宏观对齐口径）只在 `configs/base.yaml` 声明。体检汇总入库在 `reports/health/`，明细在 `outputs/`（不入库）。

## Phase 4 CTA：运行与对比

```bash
uv run python scripts/run_phase4_cta.py --smoke-test                                                    # 合成面板冒烟（无需本地数据，约 3 秒）
uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_long_short.yaml --run-id p4_cta_long_short   # P4-Run1 多空双向（本地 CPU 约 50 秒）
uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_long_only.yaml --run-id p4_cta_long_only     # P4-Run2 纯多头
uv run python scripts/run_phase4_cta.py --config configs/cta/p4_cta_ls_fguard.yaml --run-id p4_cta_ls_fguard     # P4-Run3 多空 + 资金费率防拥挤
uv run python scripts/compare_cta.py --gate1 passed --gate1-note "uv run pytest -q → <测试数> passed"             # 三场 CTA + BTC 买入持有 + 路线 A 最优 Exp E
```

- 明细（逐小时账本、逐笔交易、币池、信号表）写入 `outputs/<run_id>/`，不入库；运行汇总写入 `reports/cta/<run_id>/`，随代码入库。
- 横向对比写入 `reports/cta/phase4_cta_baseline/`；历史参照 Exp E 照录路线 A 的归档快照 `archive/route_a_xs/reports/phase3_v2_ablation/comparison.json`，快照不存在时自动跳过（`--no-exp-e` 可主动不带）。
