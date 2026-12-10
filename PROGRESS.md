# PROGRESS.md — 研发进度日志

> 每次完成子任务 / 里程碑 / 收工前追加记录。记录内容：完成模块、测试结果、关键样本外指标、下一步待办。
> 裁判层（`src/judge/`、`tests/test_anti_leakage.py`）在一期验收后锁定，后续因子/模型迭代不得修改。

## 0. 环境与运行命令

- 运行环境：Windows 原生，Python 3.12（由 `uv` 管理，见 `.python-version`），包与虚拟环境由 `uv` 管理（`.venv/`，不入库）。
- 外部数据依赖：已打补丁的 [`kline_data`](https://github.com/blueforst/kline_data)（`BinanceVisionDownloader`），作为可选依赖 `ingest` 安装，仅在 `src/data/ingest.py` 中惰性导入。

```bash
uv sync --extra ingest                                                   # 安装依赖
uv run pytest -q                                                         # 全量测试
uv run --extra ingest python scripts/build_panel.py --ingest             # 拉取 UM 1H 数据并构建按月分区面板
uv run python scripts/run_phase1.py --config configs/phase1_baseline.yaml --offset-hours 0 4   # 滚动基线
```

## 1. 里程碑状态

| 里程碑 | 内容 | 状态 |
| :--- | :--- | :--- |
| M0 | 仓库骨架初始化（文档归位、.gitignore、pyproject、uv 环境） | 已完成 |
| M1 | 数据接入与全市场面板构建（`src/data/`） | 待开始 |
| M2 | 锁定裁判层与防泄露测试套件（`src/judge/`） | 待开始 |
| M3 | 18 个一期种子因子与防泄露闸门（`src/factors/`） | 待开始 |
| M4 | LightGBM 滚动基线与端到端脚本（`src/models/`、`scripts/run_phase1.py`） | 待开始 |

## 2. 收工记录

（按时间倒序追加）

### 2026-12-10 — M0 仓库骨架初始化

- 完成：任务包文档归位（`AGENTS.md` 根目录，`PHASE1_SPEC.md` / `TASK_BRIEF.md` 入 `docs/`，与任务包逐字节一致）；`.gitignore`（`/data/`、`/outputs/`、`/logs/`、`*.parquet`、`*.csv`、`*.pkl`、`*.pt`、`*.h5`、`.env`、`.venv/`、`__pycache__/`、`*.egg-info/` 等，目录规则均锚定到仓库根以免误伤 `src/data/`）；`pyproject.toml`（uv 格式，`kline_data` 作为可选依赖 `ingest`，以 git 依赖锁定到 `blueforst/kline_data@main`）；`uv.lock`；`.python-version`（3.12）。
- 环境：本机无系统 Python，`uv 0.13.13` 经 winget 用户级安装；Python 3.12.16 由 `uv python install` 托管（`%APPDATA%\uv\python`），项目虚拟环境 `.venv/`（不入库）。`uv sync --extra ingest` 解析并安装 113 个包（Polars 2.2.0 / DuckDB 2.0.1 / LightGBM 4.7.0 / pandas 3.1.2 / numpy 2.5.5 / scikit-learn 1.10.0）。
- 验证：`import kline_data` 正常（首次导入约 39s，因该库顶层聚合导入 ccxt/fastapi/talib 等）；用 `BinanceVisionDownloader.download_klines` 实测下载 `BTC/USDT:USDT` UM 1H（2026-10-28 ~ 2026-11-03）145 行，含 `quote_volume / count / taker_buy_* / mark_close / funding_rate`，资金费率仅在 00/08/16 UTC 整点非零。
- 测试：本里程碑尚无测试文件（`pytest -q` 报 no tests ran），M1 起补齐。
- 网络备注：`data.binance.vision` 与 PyPI 直连可达；Binance 合约 REST（`fapi.binance.com`，用于自动发现合约列表）需经本机代理 `127.0.0.1:7897`。
- 下一步：M1 数据接入与面板构建。
