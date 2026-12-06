# 第三阶段：连续加速度 CQL 与恢复数据

**发布标识：stage-03-v0.1.0。** 最终模型为 `dense_anchor6_s0/s1/s2`；默认推理使用 seed 1、第 6000 步。方法是连续动作 CQL 加 BC 标签约束。“连续”指动作取值连续，目前未实现人类反馈学习或跨任务持续学习。

本阶段保留固定训练输入、三组 CQL 模型、BC 初始化、逐车评价和推理验证样本。发布整理未重新训练或改变模型参数。代码、配置与技术结果进入 Git；数据与权重通过独立 Release 资产恢复。

## 已记录结果

同一组 103 辆中国测试车，CQL 均报告三个优化种子的均值。

| 模型 | 到达率 ↑ | 碰撞率 ↓ | 超时率 ↓ |
|---|---:|---:|---:|
| 第一阶段原始 CQL | 4.21% | 72.82% | 22.98% |
| 第三阶段恢复 BC 初始化（单模型） | 57.28% | 27.18% | 15.53% |
| 第三阶段 CQL（三种子） | **62.46%** | **25.89%** | **11.65%** |
| 第三阶段默认 seed 1 | 62.14%（64 辆） | 25.24%（26 辆） | 12.62%（13 辆） |

第三阶段验证均值为 80.91% / 9.71% / 9.39%，但**测试到达率 >80%、碰撞率 <10% 的目标仍未达到**。美国外部场景 74 辆车的均值为 49.55% / 50.00% / 0.45%。所有比例按到达、碰撞、超时排列。

三种子共享一个恢复 BC 初始化；相对该初始化的到达率增益为 5.18 个百分点，已有配对 bootstrap 区间约为 [-0.32, 11.00] 个百分点，包含零。完整流水线的收益不能全部归因于 CQL 损失或某一项修改。见 [模型卡](MODEL_CARD.md)、[逐种子结果](evidence/per_seed.csv) 和 [验证/测试对照](evidence/validation_test_comparison.csv)。

## 数据与模型流程

```text
固定训练车辆的真实轨迹
  ├─ 75,764 条真实转移 ──────────────────┐
  ├─ 132,157 条恢复标签 → 恢复 BC 初始化  │
  └─ 固定恢复 BC 加相关噪声预采集         │
          176,216 条回放转移 ────────────┤
                       冻结 251,980 条 RL 转移
                                      ↓
              双 Critic：TD 误差 + CQL 保守约束
              Actor：Q 引导 + BC 标签误差
                                      ↓
                 验证选点 → 锁定 → 闭环测试
```

- 94 维局部观测：4 个自车量与 10 辆邻车各 9 个特征；共享邻车编码与掩码最大池化，无最终注意力模块。
- Actor 直接输出 `4*tanh(μ)` 加速度，单位 m/s²；纵向 PID 不参与该接口，空间路线与横向跟踪仍由回放环境提供。
- 真实日志、模拟回放转移与恢复标签分开追踪。恢复标签只进入 Actor 监督，不能作为 TD 转移。CQL 开始更新后不再采集数据。
- 奖励包含速度、TTC、前后车距风险、实际加速度和模拟碰撞。速度奖励在 18 m/s 达峰；碰撞惩罚为 −60，jerk 奖励权重为 0。
- 真实录制末尾按截断保留 bootstrap；碰撞转移终止 bootstrap。测试仍使用原记录时域、2 m 到达半径和车身几何碰撞检测。
- CQL 共 16,000 步，前 5,000 步冻结 Actor；batch 128，γ=0.98，CQL 权重 0.05，BC 权重 6，固定熵系数 0.001。每 1,000 步验证，选中步数为 7k、6k、7k。

详细定义见 [数据与设置](DATA.md)、[修改说明](CHANGES.md)。固定配置见 [locked.json](runtime/stages/05_pure_cql/results/final_selection/locked.json)。恢复 BC 的总预算为 40k，选中初始化是 30k；不要将预算与所用检查点混同。

## 下载与运行

在仓库根目录创建单独的 Python 3.12 环境；第三阶段依赖与第一阶段不同，不要覆盖第一阶段环境。

```powershell
cd stages/03_next_stage
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 下载并校验固定数据、模型及推理样本；仅需 Python 标准库
.\.venv\Scripts\python.exe restore_assets.py
.\.venv\Scripts\python.exe run.py verify --with-data
.\.venv\Scripts\python.exe run.py infer
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 重评默认模型，输出前缀必须未使用
.\.venv\Scripts\python.exe run.py evaluate --seed 1 --split test --output outputs/test_seed1

# 预览锁定训练配置，不启动训练
.\.venv\Scripts\python.exe run.py train --seed 1 --output outputs/reproduce_seed1 --print-only
```

Linux/macOS 对应使用 `python3.12 -m venv .venv` 和 `.venv/bin/python`。如需重新训练，去掉最后一条命令中的 `--print-only`；从固定 BC 初始化开始，不从零重建整个数据与 BC 链条。资产也可先从 [Release](https://github.com/JZW-ysu/human-guided-driving-rl/releases/tag/stage-03-v0.1.0) 下载，再运行 `python restore_assets.py --from-zip /path/to/stage-03-assets.zip`。

原记录环境为 Python 3.12.14 / NumPy 2.3.5 / pandas 3.0.1 / PyTorch 2.5.1、CPU 单线程。本次另在 Python 3.10.9 / NumPy 1.23.5 / pandas 1.5.3 / PyTorch 2.5.1 环境核对 256 条推理输出和 seed 1 完整测试集；逐车结局与步数一致，共同数值列差异小于 1e-12。这是迁移检查，不是新的训练复现。跨平台完整训练不承诺逐位一致。

## 文件导航

| 文件或目录 | 用途 |
|---|---|
| `run.py` / `restore_assets.py` | 统一执行入口 / 固定 Release 资产恢复 |
| `deployment/` | 独立 Actor、模型卡与固定推理探针 |
| `runtime/stages/05_pure_cql/` | 本阶段冻结训练器、数据构造器、配置与记录 |
| `runtime/stages/01_offline_baseline/` | 冻结的轨迹、划分与基础回放依赖 |
| `runtime/stages/02_next_stage/` | 冻结的直接加速度环境依赖 |
| `evidence/` | 测试、外部场景、发布检查和原始复现回执 |
| `manifest.json` / `assets.json` | 公开文件哈希 / 数据与模型哈希及下载位置 |

内部 `05_pure_cql` 是来源工程模块名，本仓库将其归在第三阶段。冻结依赖与此前代码重复保存，是为了让公开实验不受后续阶段代码修改影响。

## 评估边界

训练/验证/测试按自车分为 478/103/103，背景车辆来自同一录制，不是独立场景划分。历史测试数据在更早阶段已被查看，锁定清单明确记录这一点，不能称为研究全过程未接触过的全新盲测。车辆背景按记录运动，不响应策略车；该结果不构成真实道路部署验证。

第三阶段已接入共享网页：支持 CQL 三种子与 BC 初始化模型切换、训练/验证曲线、测试/验证逐车回放，以及碰撞提示与自动暂停。使用 `python run.py dashboard` 启动，安装与操作见[可视化说明](DASHBOARD.md)。网页读取第三阶段专用导出的轨迹，不使用第一阶段 49 维策略加载器解释 94 维模型。历史可选分支的全部探索资产不在本次交付范围，训练复现应使用 `run.py` 的锁定入口。

来源与许可范围见 [THIRD_PARTY](THIRD_PARTY.md)。固定来源与字节指纹见 [PROVENANCE](runtime/PROVENANCE.json)。
