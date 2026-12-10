# AGENTS.md — 量化工程开发规范与铁律

本仓库用于研发 **Binance U 本位永续合约横截面多空量化系统（`crypto_xs_quant`）**。
**角色边界**：项目研发团队负责金融假说、因子设计、风控标准与验收拍板；**你（Coding Agent）严格承担工程开发、测试编写与代码重构职责**，严禁私自篡改回测口径、修改标签定义或为了“让回测曲线更好看”而在测试集上偷偷调参。

---

## 1. 硬件与环境约定

- **本地主力环境**：AMD 6800H + 64GB RAM + RTX 3060 6GB（Phase 1 与 Phase 2 全部在本地零成本运行）。
- **云端算力保留**：Colab Ultra（1,000 算力点/月）仅留给 Phase 3 的重型深度学习与大模型推理；任何未来涉及 PyTorch 的脚本都必须支持 `--smoke-test` 参数，先在本地 3060 6G 上跑通小 Batch 冒烟测试。
- **包管理与核心栈**：优先使用 `uv` 管理虚拟环境与依赖；数据处理强制优先 **Polars + DuckDB + Parquet**，避免用纯 Pandas 对全市场多年 1H 宽表做低效循环。

---

## 2. 仓库双层架构边界（裁判层 vs. 实验层）

为防止开发迭代污染评估基准，代码严格分为两层：

- **锁定的裁判层（`src/judge/` 与 `tests/test_anti_leakage.py`）**
  - 包含：动态可交易币池过滤、标签生成、Purged Walk-Forward 切分、含资金费率与漂移权重的回测账本、防泄露扰动测试套件。
  - **铁律**：裁判层一旦完成一期验收，后续任何因子或模型迭代任务中**禁止修改裁判层逻辑**；如发现真实 Bug，必须先向研发团队说明原因并获批后再改。
- **可高频迭代的实验层（`src/factors/`、`src/models/`、`configs/`、`scripts/`）**
  - 允许按任务书快速新增因子、模型与实验配置，但所有实验必须通过锁定的裁判层输出统一口径的样本外指标。

---

## 3. 量化开发五条硬性铁律（违反即视为严重 Bug）

1. **严禁全局预处理与后向填充**
   - 禁止对全历史数据集调用 `fit_transform`、全局 `mean/std` 或 `bfill`（后向填充）。
   - 所有跨时间拟合的统计量（模型权重、归一化参数等）必须在每个 Walk-Forward 训练窗口内部独立拟合；横截面标准化（Winsorize / Rank-ZScore）必须在单一时间戳 $t$ 内部独立计算。
2. **强制“信号—成交”时间错位**
   - $t$ 时刻 K 线收盘计算出的特征与预测分数，**绝不允许**用 $t$ 时刻收盘价成交。
   - 建仓价必须严格使用 $t+1$ 时刻的开盘价（或更保守的 $t+1$ 第一根 1H VWAP）。
3. **动态币池防幸存者偏差**
   - 严禁写死“当前市值前 60 的币种”列表去回测过去 3–4 年。
   - 每个调仓截面 $t$ 必须仅基于 $t$ 时刻及之前过去 30 天的成交额、上市天数与缺线情况动态筛选可交易池。
4. **防泄露扰动测试先行（Anti-Leakage Gate）**
   - 每新增或修改任何特征计算逻辑，必须通过 `tests/test_anti_leakage.py`：随机篡改 $t+1$ 及之后的全部价格、成交量与资金费率，断言 $t$ 时刻生成的特征矩阵与未篡改前**逐元素完全一致（误差为 0）**。
5. **诚实扣费与资金费率入账**
   - 任何回测报告必须同时核算：标的收益率、8H 资金费率净收支、以及基于价格漂移权重（$w^{\text{drift}}$）计算的双边手续费与滑点（基准单边 0.08%，压力测试 0.05% / 0.10% / 0.15%）。

---

## 4. 代码工程与可复现规范

- 所有核心逻辑写在 `src/` 下的 `.py` 模块中，脚本入口放在 `scripts/`，超参和路径统一通过 `configs/*.yaml` 驱动，禁止在代码中硬编码绝对路径或密钥。
- 每次实验运行后，将配置快照、样本外 RankIC、分层收益、扣费净值曲线与压力测试结果输出到 `outputs/<run_id>/`（该目录不入库）。
- **运行汇总随代码入库**：每次实验运行的汇总（`summary.md`、`summary.json`、`config_snapshot.yaml`）同时写入 `reports/<run_id>/`，与代码一起提交、推送；数据面板有变动时，面板体检汇总（`reports/panel_health/panel_health.md`、`panel_health.json`）同样入库。`reports/` 下**只放汇总文件**——逐期账本、样本外预测、持仓明细等大体积产物一律留在 `outputs/`。
- 底层历史数据依赖外部已打补丁的 `kline_data` 库（通过 `BinanceVisionDownloader` 拉取），本仓库只读取本地 Parquet，不重复造下载轮子。

---

## 5. 收工前 Git 提交与推送规范（强制执行）

**每次完成一个子任务、里程碑或结束本轮开发收工前，必须严格执行以下步骤将项目提交到已绑定的 GitHub 仓库：**

1. **检查 `.gitignore` 防误传大文件与敏感信息**
   - 确认 `data/`、`outputs/`、`logs/`、`*.parquet`、`*.csv`、`*.pkl`、`*.pt`、`*.h5`、`.env`、`.venv/`、`__pycache__/` 等均已被忽略；**严禁将任何原始行情数据、模型大文件或 API 密钥提交到 Git**。
   - 确认 `reports/` 下只有汇总文件（`summary.md` / `summary.json` / `config_snapshot.yaml` / `panel_health.md` / `panel_health.json`），没有明细或大文件。
2. **运行全量测试并确认通过**
   - 执行 `pytest -q`（必须包含 `tests/test_anti_leakage.py`），确保所有测试通过；若存在未解决的失败项，不得直接宣称完成，需先修复或在 `PROGRESS.md` 中明确标注阻塞原因。
3. **更新进度日志与运行汇总**
   - 在根目录 `PROGRESS.md` 追加本次收工记录（完成模块、测试结果、关键样本外指标及下一步待办）。
   - 本轮若有实验运行，确认其汇总已在 `reports/<run_id>/` 下，并随本次提交一并推送（规则见第 4 节）。
4. **规范提交并推送至 GitHub**
   - 检查 `git status` 和 `git diff --stat`，确认无临时垃圾文件。
   - 使用清晰的 Conventional Commits 格式提交（如 `feat(judge): implement purged walk-forward and funding-aware backtester`、`feat(factors): add 18 phase-1 orthogonal seed factors`）。
   - 执行 `git push`（若为首次推送空仓库，执行 `git push -u origin main`）；如因网络或远端未绑定导致推送失败，必须在本地完成 `git commit` 并在最终汇报中明确提示用户手动推送。
