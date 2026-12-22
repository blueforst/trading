# 硬盘恢复与启动前检查清单

## 第一步：硬盘与 Git 仓库健康检查
硬盘重新联机后，先在仓库根目录跑以下检查，确认没有掉盘写坏对象：

```bash
git status
git fsck --full
git branch -a
```

- 如果 `git fsck --full` 报损坏对象，先不要覆盖远端，直接从 GitHub 重新 `git fetch origin` 校验或新 clone 一份再拷回未追踪的本地数据目录。
- 如果之前已经切了 `feat/p23-regime-overlay` 且只跑了一半，先删除半截未提交的 `data_ext/exchange_info/` 临时文件；**暂不合并 `feat/p22-execution-stability` 到 `main`**。

## 第二步：核对现有本地 Batch 2 数据（可选抽检）
既然刚才发生过掉盘，把 `00_README_AND_GLM_PROMPT.md` 和 `01_PHASE22_FIX_SPEC.md` 发给 GLM 后，GLM 在实现 P1-3（文件存在、大小与摘要核对）时会顺带帮你把本地 `data_ext/batch2/` 的完整性也验一遍。

## 第三步：本轮节奏
- 本轮 `fix/p22-engineering-hardening` 是纯工程加固 + 测试提速，**零模型训练**，全部修完推送后叫我审计。
- 审计通过后再统一合入 `main`，接着就能在干净、安全、带 `stepSize` 正确对账且测试秒级/分钟级运行的底座上直接启动 Phase 23！
