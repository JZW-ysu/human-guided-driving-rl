# 后续开发与实验记录

默认分支为 `main`。第一阶段固定版本是 `stage-01-v0.1.0`；后续工作使用 `stage-02/<主题>` 或 `stage-03/<主题>` 分支，并通过 PR 说明变化。

## 每次实验需保留

- 所属阶段、研究问题、代码提交与上游来源。
- 数据版本和 SHA256、划分、随机种子与依赖版本。
- 配置、训练日志、模型选择规则、评估协议和原始结果。
- 对照实验、失败案例、结果限制及是否使用测试集作选择。

原有六个实验属于固定基线，请使用新的输出目录；不要将新模型覆盖到 `bc_seed0` 等目录。测试集用于最终报告，调参使用验证集。协议变化时为它命名新版本，分别报告结果。

## 提交与验证

程序、配置、摘要和必要文档进入 Git；大数据、权重和逐帧轨迹进入对应 Release，更新资产校验清单。不要提交虚拟环境、访问令牌或本机缓存。

在仓库根目录运行：

```powershell
python scripts/verify_repository.py --tracked-only
python -m unittest discover -s tests -v
```

有意修改已列入清单的文件时，先审阅差异，再更新 `repository_manifest.json` 中的字节数及 SHA256；修改第一阶段文件还要同步该阶段 `manifest.json`。清单更新不能替代行为测试。只有数据和文档调整时，不要求重新训练。

PR 写明问题、实际变化、验证方法、协议是否变化，以及结果能支持和不能支持的结论。使用 [实验计划](.github/ISSUE_TEMPLATE/experiment.yml) 或 [复现问题](.github/ISSUE_TEMPLATE/reproduction.yml) 模板整理讨论。
