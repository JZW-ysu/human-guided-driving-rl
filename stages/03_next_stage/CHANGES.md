# 相对于最初项目的实际修改

这里比较的是仓库第一阶段原始 CQL 与最终 `dense_anchor6`，不是把每个中间探索都算作最终改进。结果来自这些修改的组合；没有充分消融时，不能把总体收益归因给某一项。

1. **连续物理动作接口。** 将原始目标速度接口改成 `a=4 tanh(μ(o))`，神经 Actor 直接输出加速度。不存在 9 档离散动作、IDM 控制、风险筛选后替换动作。
2. **局部环境观测。** 94 维：4 个自车量，加 10 辆邻车的 9 个特征。使用当前相对位置、相对速度、朝向、车身尺寸与有效掩码，不输入任务进度、剩余时间、候选动作风险、地图或绝对定位。
3. **邻车实体编码。** 共享邻车 MLP 和掩码最大池化处理车辆集合；最终没有注意力模块。
4. **Actor 输入掩码。** Actor 屏蔽自车历史加速度槽，Critic 保留；两者均不使用未来信息。此处是模型输入设计，不是修改评估观测来规避碰撞。
5. **动作和终止标签重建。** 从相邻速度差得到实际加速度；真实录制结束按截断处理并保留 bootstrap，碰撞作为终止，避免把录制截止时间当作价值截止目标。
6. **固定离线数据扩充。** 75,764 条真实转移加 176,216 条预先生成的神经 BC 加相关噪声回放转移，共 251,980 条 RL 数据。采集阶段使用项目回放环境，CQL 学习阶段仅从冻结文件采样；因此不是“全部为真实录制”的纯日志数据实验。
7. **恢复标签。** 132,157 条局部位置/速度扰动和 2 秒 Hermite 恢复标签，只用于 Actor 监督，不作为真实环境转移进入 TD 目标。这是额外监督先验，应与无此标签的原始 CQL 区分。
8. **BC 初始化和标签约束。** 先固定宽观测 BC（50k）和恢复标签 BC（预算 40k，选用 30k 权重），再做 CQL；Actor 使用标签 MSE 约束，权重 6。不是冻结神经参考策略的完整 SelfBC。
9. **连续 CQL 计算与尺度。** 双 Critic、目标网络、保守 log-sum-exp 惩罚；使用均匀动作及当前/下一状态策略动作的采样密度校正。保守权重 0.05、每类 5 个提议、熵系数 0.001；Actor 的 Q 项采用 TD3+BC 风格尺度归一化 2.5。
10. **物理奖励。** 速度、TTC、前后车距风险、实际加速度和碰撞共同构成奖励。固定速度峰值 18 m/s，与任务截止时间无关；最终 jerk 奖励权重为 0，仍报告 jerk 指标。
11. **训练稳定设置。** 前 5,000 步仅更新 Critic，Actor 冻结；总计 16,000 步，batch=128，Critic/Actor 学习率分别 1e-4/1e-5，γ=0.98，τ=0.005，CPU 单线程。每 1,000 步验证，锁定后测试。
12. **可核查评估与发布。** 固定验证/测试车辆、逐车计数、三种子模型及独立推理探针；保留原始目标到达判据、记录时域和几何碰撞检测。单独报告原始 BC、恢复 BC、最终 CQL，避免把 BC 初始化全部收益算作 CQL 更新的贡献。

## 未采用的探索

| 探索 | 最终模型状态 |
|---|---|
| 额外真实录制 001/002 的 379,570 条转移 | 未采用 |
| 地图、绝对定位、注意力 | 未采用 |
| NAF-CQL、非零 jerk 奖励 | 仅消融对照 |
| 冻结神经参考策略约束 / 完整 SelfBC | 未采用；最终是标签约束 |
| IDM、候选风险筛选、截止配速 | 最终控制链不含 |

这些尝试不构成最终性能收益的证据。历史实验留在原交付归档，干净版本只附最终运行所需代码与证据。

## 设计参考及边界

- Kumar et al., **Conservative Q-Learning for Offline Reinforcement Learning**, NeurIPS 2020：[论文](https://arxiv.org/abs/2006.04779)、[作者代码](https://github.com/aviralkumar2907/CQL)。对应保守价值学习；本项目不是作者原始基准复现。
- Fujimoto & Gu, **A Minimalist Approach to Offline Reinforcement Learning**, NeurIPS 2021：[论文](https://arxiv.org/abs/2106.06860)、[作者代码](https://github.com/sfujim/TD3_BC)。对应 BC 约束和 Q 尺度思路；最终算法仍是带 BC 约束的 CQL，不是 TD3+BC。
- [offlineRL-INTERACTION 原始项目](https://github.com/weiaiF/offlineRL-INTERACTION)，固定版本 `9784f6d107994515cf2baca6a55c5999aaee8b7d`：原始数据、BC/CQL 与驾驶回放基础。
- Zhan et al., **INTERACTION Dataset: An INTERnational, Adversarial and Cooperative moTION Dataset in Interactive Driving Scenarios with Semantic Maps**：[论文](https://arxiv.org/abs/1910.03088)。对应数据背景；不表示本版本包含官方全量数据。

恢复标签、扰动大小、奖励系数和选点规则是本项目工程设计，不能表述为上述论文已验证的最优参数。完整文献及其他对照来源见 [参考文献](evidence/references.json)。
