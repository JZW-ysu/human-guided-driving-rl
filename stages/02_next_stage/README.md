# 第二阶段：控制接口修正与离线策略对照

2026-11-29 实验比较目标速度与直接加速度两种动作接口，并诊断保守价值学习的稳定性。直接读取 `../01_offline_baseline/data`；第一阶段模型和数据不覆盖。

## 方法及边界

- BC：确定性残差策略，48 维输入，两层 256 单元，区别于第一阶段条件 VAE。
- CQL-Cal：含 BC 约束和 Cal-QL 式训练轨迹回报校准的 CQL 变体。前 5,000 步监督预热，之后保留 BC 项；没有在线微调，不宣称完整复现原 CQL / Cal-QL。
- 去除两个训练恒零的位置误差维，增加过去加速度；归一化统计量只来自训练车辆。
- 速度模式移除原 15 m/s 加速门控，保留纵向 PID；加速度模式直接输出 ±4 m/s²，移除纵向 PID。两者均保留横向路线控制。
- 训练奖励仍为记录速度奖励。评估时碰撞扣分不进入离线训练，没有补造碰撞标签。

参考：[CQL](https://arxiv.org/abs/2006.04779)、[Cal-QL](https://arxiv.org/abs/2303.05479)、[作者代码](https://github.com/nakamotoo/Cal-QL)、[CORL PyTorch 校准实现](https://github.com/tinkoff-ai/CORL/blob/main/algorithms/finetune/cal_ql.py)。这是基于本地任务接口独立实现的研究变体。

## 对照协议

结果表、训练日志和逐车计数见 [本周技术摘要](summary/README.md)。

4 个配置（BC/CQL-Cal × 速度/加速度），各 3 个种子、30,000 步、batch 256。每 500 步记日志，每 10,000 步评价完整 103 辆验证车。按验证到达率、较低碰撞率、较低 ADE 的字典序选择 `best.pt`，再用固定的 103 辆测试车汇总。全部配置与失败试跑均报告，不根据测试调整参数。

第一阶段训练 105,000 步，模型与控制协议不同，历史结果不能作单因素公平比较。回报校准采用有限记录的末端语义，并未解决真实任务的截断偏差。背景车不响应本车，无跨场景泛化或道路部署结论。

## 运行顺序（从仓库根目录）

复用现有虚拟环境和第一阶段依赖。训练需要 CUDA PyTorch。

```powershell
# 审计与控制诊断
.venv\Scripts\python.exe stages\02_next_stage\experiment.py audit
.venv\Scripts\python.exe stages\02_next_stage\experiment.py controls
# 全部训练，结束后自动测试
.venv\Scripts\python.exe stages\02_next_stage\run_study.py
# 汇总
.venv\Scripts\python.exe stages\02_next_stage\analyze.py
# 只查看已有结果
.venv\Scripts\python.exe stages\01_offline_baseline\run.py dashboard
```

打开 http://127.0.0.1:8501，将“实验目录”改为 `stages/02_next_stage/results/week_2026_11_29` 的本机绝对路径。选择实验、测试/验证、检查点和车辆。碰撞红色提示与暂停逻辑继续适用；打开网页不触发训练。

本周开环与闭环验证均每 10,000 步记录，以实验日志为准。加速度模型没有目标速度曲线，其 `target_speed` 为空是预期行为。

```powershell
# 单独训练示例
.venv\Scripts\python.exe stages\02_next_stage\experiment.py train --algo cql --mode acceleration --control acceleration --seed 0 --steps 30000 --calibrate
```

完成的训练会跳过，已有但未完成的目录会报错。`run_seed2.py` 是本次提前执行 seed 2 的辅助调度，不是常规必要步骤；不要在主队列已开始 seed 2 时再次启动。

## 文件与核验

第二轮集中检查 CQL 的 Q 缩放、完整动作分布约束以及安全奖励，使用相同直接加速度接口开展四组、每组三种子的对照。公式、依据、边界与命令见 [CQL 更新与安全奖励设计](CQL_REWARD_STUDY.md)。第二轮保存在 `results/cql_safety_followup_2026_11_29`，不覆盖第一轮结果。

全部 12 次第二轮实验已完成；[第二轮结果与诊断](summary/cql_reward_followup/README.md) 保留所有配置。取消 Q 缩放后到达率由 43.0% 提高到 48.9%，平均碰撞率仍为 44.0%；本轮风险奖励未带来进一步整体改善。

| 文件 | 用途 |
|---|---|
| `experiment.py` | 数据接口、BC/CQL、控制器、训练与批量评估 |
| `run_study.py` | 固定 12 次主对照队列 |
| `analyze.py` | 全部结果、均值与样本标准差 |
| `test_experiment.py` | 数据隔离、单位、门控与更新检查 |
| `diagnose_policy.py` | 训练状态上的均值动作与采样动作诊断 |
| `verify_outputs.py` | 检查模型哈希、完整逐帧记录与回放兼容性 |
| `cql_followup.py` / `run_followup.py` | 第二轮 CQL 更新对照及并行训练测试队列 |
| `safety_reward.py` | 观测几何风险、舒适性奖励及标签审计 |
| `analyze_followup.py` / `replay_risk.py` | 三种子汇总、源代码一致性核验与逐车风险暴露 |
| `test_followup.py` | 动作密度、随机状态隔离、风险几何和更新检查 |
| `results/week_2026_11_29/` | 本地权重、日志及逐车逐帧结果 |

每次训练保留配置、日志、最终和验证选中的权重、`selection.json` 与 `evaluations/`。`comparison.csv` 为主对照，`all_results.csv` 同时包含短预算及失败试跑。

在本目录运行 `../../.venv/Scripts/python.exe -m unittest test_experiment -v` 进行核验。
