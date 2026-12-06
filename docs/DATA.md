# 数据来源、范围与划分

> 第三阶段已发布连续 CQL 与恢复数据：独立设置、运行步骤与结果见 [Stage 3](../stages/03_next_stage/README.md)。下文保留原阶段定义，不覆盖历史评估。

固定来源为 [weiaiF/offlineRL-INTERACTION](https://github.com/weiaiF/offlineRL-INTERACTION/tree/9784f6d107994515cf2baca6a55c5999aaee8b7d)。这里的“完整”指此版本仓库公开的全部驾驶数据，不是整个 INTERACTION 官方数据库。

## 保存了什么

| 内容 | 路径（相对第一阶段） | 数量/含义 |
|---|---|---|
| 离线经验池 | `data/buffer/` | 6 个 NPY，108,311 条转移；状态 49 维，动作 1 维 |
| 中国标准轨迹 | `data/tracks/DR_CHN_Merging_ZS/vehicle_tracks_000.csv` | 684 辆车、108,995 帧；用于现有实验 |
| 中国另一发布版本 | `data/tracks/DR_CHN_Merging_ZS_original/vehicle_tracks_000.csv` | 原仓库顶层版本，独立保留 |
| 美国轨迹 | `data/tracks/DR_USA_Intersection_EP0/vehicle_tracks_000.csv` | 74 辆车、14,118 帧；未用于现有模型训练 |
| 驾驶地图 | `data/maps/` | 全部 9 张 OSM 地图 |
| 固定划分与审计 | `data/processed/` | `splits.npz`、`episodes.csv`、`audit.json` |

经验池文件为 `state.npy`、`next_state.npy`、`action.npy`、`reward.npy`、`not_done.npy`、`ptr.npy`，最后一个是写入指针。整理只缩短了文件名，未改变数组内容。两个 RAR 是已解压内容的重复压缩副本，因此不重复保留。

中国另一版本的车辆 53 有 130 个时间戳相对标准版本偏移 +800 ms，并多出两列空列，不能当作完全相同文件删掉；本阶段不把它混入标准轨迹。

## 一条经验是什么意思

`(state, action, reward, next_state, not_done)` 相当于“当时看到了什么、做了什么、得了多少分、接下来怎样、记录是否继续”。采样间隔为 0.1 秒。

- 动作来自记录中的下一时刻速度除以 25，并限制在 `[0, 1]`。
- 训练奖励为 `0.5 × action`，没有负奖励和碰撞惩罚。
- 684 个终止标志对应车辆记录结束，并不是碰撞标签。
- 训练状态的前两个位置误差特征始终为零；闭环偏离轨迹后可以不为零。

这些特点影响算法能从数据里学到什么。不能把“有奖励列”理解为已经包含完整安全驾驶目标。

## 固定划分

随机种子为 42，按车辆划分：

| 集合 | 车辆数 | 转移数 | 用途 |
|---|---:|---:|---|
| 训练 | 478 | 75,764 | 更新模型 |
| 验证 | 103 | 15,934 | 查看误差及后续调参 |
| 测试 | 103 | 16,613 | 现有最终结果 |

车辆 ID 在三组之间不重叠，但都来自同一段记录场景，相邻车辆仍可能跨集合出现。这不是按城市、日期或完整交通场景隔离的泛化评估。

由标准轨迹重建的状态与公开经验池最大绝对误差约 `1.25e-13`。完整审计记录在 [audit.json](../stages/01_offline_baseline/data/processed/audit.json)。全部交付文件使用 SHA256 固定，下载恢复见 [运行指南](QUICKSTART.md)。
