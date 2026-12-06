# 人类引导自动驾驶强化学习研究

**Human-guided Driving RL · 分阶段实验仓库**

[![Repository checks](https://github.com/JZW-ysu/human-guided-driving-rl/actions/workflows/check.yml/badge.svg)](https://github.com/JZW-ysu/human-guided-driving-rl/actions/workflows/check.yml)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)](stages/01_offline_baseline/requirements.txt)
[![Stage 1](https://img.shields.io/badge/Stage%201-baseline%20recorded-orange)](docs/RESULTS.md)

这里保存论文研究的分阶段工作。第一阶段以 [offlineRL-INTERACTION](https://github.com/weiaiF/offlineRL-INTERACTION) 为基础，整理了 **BC / CQL 的 Python 离线学习程序、公开数据、六个模型、评估记录和交互可视化**。第二阶段比较控制接口、CQL 更新和风险奖励；第三阶段加入局部车辆实体编码、固定回放数据和恢复监督，保留锁定模型与逐车结果。

**当前没有实现人类反馈学习或在线持续学习。** 第一阶段记录了低到达率与 CQL 不稳定问题；第三阶段闭环结果改善，但测试到达率和碰撞率仍未达到既定目标。这里没有宣称复现原论文的性能。

## 研究阶段

| 阶段 | 工作范围 | 状态 | 入口 |
|---|---|---|---|
| 01 | BC/CQL 离线基线、数据审计、Python 回放评估、可视化 | 已有实验，固定保存 | [第一阶段](stages/01_offline_baseline/README.md) |
| 02 | 控制接口、CQL 关键计算、风险奖励与多种子对照 | 实验记录与结果分析 | [第二阶段](stages/02_next_stage/README.md) |
| 03 | 连续加速度 CQL、车辆实体编码、固定回放与恢复标签 | 已有锁定模型、数据和测试证据 | [第三阶段](stages/03_next_stage/README.md) |

阶段计划见 [ROADMAP](docs/ROADMAP.md)。后续改进使用新目录和新实验编号，保留本阶段的原始记录。

## 最新：第三阶段

固定 103 辆中国测试车，三种子平均 **到达 62.46%、碰撞 25.89%、超时 11.65%**。默认 seed 1 模型为 64/26/13 辆。恢复 BC 初始化自身到达率为 57.28%，因此不能把全部提升归于 CQL 更新。训练数据、控制、网络和预算同时变化，历史对比不是单项消融。

第三阶段使用 **94 维局部观测 → 神经 Actor → 连续加速度 ±4 m/s²**，保留路径与横向跟踪。数据包含真实记录和预先冻结的模拟转移，另有仅用于 Actor 的恢复标签。查看 [第三阶段设计、完整运行步骤及限制](stages/03_next_stage/README.md)；固定大文件见 [第三阶段 Release](https://github.com/JZW-ysu/human-guided-driving-rl/releases/tag/stage-03-v0.1.0)。

第三阶段需要单独环境，目前提供命令行训练、推理与评估；下方网页和快速使用命令仍针对第一阶段。

## 第一阶段结果

每种算法使用种子 0、1、2，训练各 105,000 步；每次闭环评估使用同一组 103 辆测试车辆。下表为三个种子的均值 ± 样本标准差。

| 算法 | 到达率 ↑ | 碰撞率 ↓ | 超时率 ↓ | 目标速度 MAE ↓ |
|---|---:|---:|---:|---:|
| BC（条件 VAE） | 25.9% ± 10.7 个百分点 | 43.0% ± 13.0 个百分点 | 31.1% ± 2.6 个百分点 | 0.0155 ± 0.0027 m/s |
| CQL | 4.2% ± 4.8 个百分点 | 72.8% ± 6.1 个百分点 | 23.0% ± 1.5 个百分点 | 0.5727 ± 0.0497 m/s |

离线预测准确不等于闭环驾驶安全。评估使用本项目的 **Python replay v1**，与原作者的 I-Sim 不同；其他车辆沿记录轨迹运动。结果只能在明确的本地协议下解读。见 [完整结果与限制](docs/RESULTS.md) 和 [评估协议](docs/PROTOCOL.md)。

## 快速使用

需要 Git 和 Python **3.10**。默认只查看已有结果，不训练或重新评估。

```powershell
git clone https://github.com/JZW-ysu/human-guided-driving-rl.git
cd human-guided-driving-rl
python scripts/restore_assets.py
python scripts/verify_repository.py
cd stages/01_offline_baseline
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe run.py check
.\.venv\Scripts\python.exe run.py dashboard
```

浏览器打开 **http://127.0.0.1:8501**。Linux/macOS 命令、离线恢复、重新评估和未来训练方法见 [运行指南](docs/QUICKSTART.md)。`restore_assets.py` 和仓库校验仅使用 Python 标准库。

Git 中保留程序、实验配置、日志、指标、逐车结果和技术文档。数据数组、模型及逐帧记录由 [第一阶段 Release](https://github.com/JZW-ysu/human-guided-driving-rl/releases/tag/stage-01-v0.1.0) 下载并校验，避免每次修改程序都重复传输大文件。也可直接下载 Release 的 `stage-01-complete.zip`，解压后作为独立工程运行。

“完整数据”指上游指定版本公开的全部驾驶数据：108,311 条转移、3 个轨迹 CSV、9 张地图等；**不是整个 INTERACTION 官方数据库**。详情见 [数据来源与范围](docs/DATA.md)。

## 可视化

- 第三版已接入：CQL seed 0/1/2 与 BC 初始化模型、训练和验证曲线、测试/验证车辆回放；详见[第三阶段网页说明](stages/03_next_stage/DASHBOARD.md)。侧栏可切换历史版本。

- 每 5 秒读取新记录；可切换实验、评估集合、模型步数和车辆。
- 第一阶段后续显式启动的训练每 500 步记录指标，每 10,000 步及结束时评估；第三阶段 CQL 已有记录为每 250 步日志、每 1,000 步闭环验证。原六个实验保留已有最终结果，不补造中间评估。
- 支持双实验车辆回放。碰撞时显示红色提示、标出涉事车辆，并暂停整个对比回放；刷新后仍保持暂停。
- 播放期间禁用时间轴拖动，暂停后可拖动；正常结束保持最后一帧，过期的控件消息不会导致回零。页面分别显示轨迹时长和预计观看时长，例如 32.8 秒的轨迹在 4× 下约需 8.2 秒。

![训练和评估总览](docs/images/overview.png)

<details>
<summary>查看碰撞暂停示例</summary>

![车辆碰撞后自动暂停](docs/images/collision-paused.png)

</details>

截图来自已有实验，界面中的本机路径仅为示例。网页由本地 Python 启动，GitHub 仓库本身不托管训练服务。

## 文件导航

```text
human-guided-driving-rl/
├── README.md                    研究首页
├── docs/                        运行、数据、结果、协议、阶段规划
├── stages/
│   ├── 01_offline_baseline/      原始基线与网页
│   ├── 02_next_stage/           控制接口与离线策略对照
│   └── 03_next_stage/           连续 CQL、恢复数据与锁定结果
├── scripts/                     数据模型恢复、仓库完整性检查
├── tests/                       发布包恢复的边界检查
├── .github/                     自动检查、Issue/PR 模板
├── assets.json                  Release 地址与 SHA256
├── repository_manifest.json     Git 文件及大文件校验清单
├── CHANGELOG.md                 阶段版本记录
├── CONTRIBUTING.md              后续实验和提交规范
└── THIRD_PARTY.md                上游归属与许可说明
```

研究方法、运行流程和实验结果分别见 [评估协议](docs/PROTOCOL.md)、[运行指南](docs/QUICKSTART.md) 和 [结果分析](docs/RESULTS.md)。

## 来源

上游项目：[weiaiF/offlineRL-INTERACTION](https://github.com/weiaiF/offlineRL-INTERACTION)，对应论文 *Offline Reinforcement Learning for Autonomous Driving with Real World Driving Data*；本阶段固定上游提交 `9784f6d107994515cf2baca6a55c5999aaee8b7d`。

本仓库是该研究计划的分阶段工作记录，并非原论文作者的官方仓库。第三方代码、数据和地图的归属及许可范围见 [THIRD_PARTY.md](THIRD_PARTY.md)。
