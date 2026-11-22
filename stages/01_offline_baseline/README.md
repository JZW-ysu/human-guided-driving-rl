# 第一阶段：BC/CQL 离线基线

本目录保存第一阶段公开工程：Python 程序、固定数据划分、六个模型、日志、原始评估与可视化。发布整理仅调整文档和交付清单；没有重新训练，没有修改算法、动力学、模型权重或评估结果。

## 运行

通过 Git 克隆的用户，先在仓库根目录恢复数据与模型：

```powershell
python scripts/restore_assets.py
python scripts/verify_repository.py
```

然后进入 `stages/01_offline_baseline`。直接下载 Release 完整 ZIP 的用户，解压后的 `INTERACTION_CQL_BC` 目录已包含所需文件，无需运行恢复脚本。

在上述工程目录中，使用 Python 3.10：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe run.py check
.\.venv\Scripts\python.exe run.py dashboard
```

浏览器访问 http://127.0.0.1:8501。安装环境后也可双击 `启动可视化.py`。Linux/macOS 使用 `.venv/bin/python`；更多平台说明、离线恢复、评估和未来训练命令见 [运行指南](https://github.com/JZW-ysu/human-guided-driving-rl/blob/main/docs/QUICKSTART.md)。

网页只读取已有文件，默认每 5 秒刷新。可切换实验和车辆，并排比较两条回放。碰撞时显示红色提示并自动暂停，刷新后仍保持暂停。原六个实验只有原始日志与最终测试结果，没有后补中途模型。

播放时禁用时间轴拖动，暂停后恢复；正常结束保持最后一帧。页面区分轨迹时长和观看时长：例如车辆 617 的 32.8 秒轨迹在 4× 下约需 8.2 秒。更新程序后重新启动网页服务并刷新浏览器即可，无需重新训练。

## 当前结果

每算法三个种子，各 105,000 步。测试 103 辆车的平均到达率：BC **25.9%**，CQL **4.2%**。CQL 没有稳定收敛；本阶段完成流程和基线记录，不声称达到原论文性能。

评估使用 Python 回放，其他车辆沿记录轨迹运动，截止时间来自原记录。完整边界见 [协议](https://github.com/JZW-ysu/human-guided-driving-rl/blob/main/docs/PROTOCOL.md) 和 [结果](https://github.com/JZW-ysu/human-guided-driving-rl/blob/main/docs/RESULTS.md)。

## 文件

| 内容 | 路径 |
|---|---|
| 入口 | `run.py`、`启动可视化.py` |
| 网页 | `dashboard.py`、`.streamlit/` |
| 算法、训练、数据、仿真与评估 | `src/` |
| 依赖与交付校验 | `requirements.txt`、`manifest.json` |
| 全部公开经验池、轨迹、地图与划分 | `data/` |
| 六个模型及配置、日志 | `results/bc_seed0` 到 `bc_seed2`、`cql_seed0` 到 `cql_seed2` |
| 测试结果与两项控制对照 | `results/evaluation_test/` |

Git 克隆后需要从 Release 恢复大文件；Release 完整 ZIP 已包含这些文件。`run.py check` 校验全部 97 个交付文件。

数据来源为 [offlineRL-INTERACTION](https://github.com/weiaiF/offlineRL-INTERACTION)，固定提交 `9784f6d107994515cf2baca6a55c5999aaee8b7d`。包含该版本公开的 108,311 条转移、3 个轨迹 CSV 和 9 张地图，不是整个 INTERACTION 官方数据库。详见 [数据说明](https://github.com/JZW-ysu/human-guided-driving-rl/blob/main/docs/DATA.md)。

只有显式运行 `run.py train` 才会训练；`run.py` 不带子命令仅显示帮助。未来工作使用新输出目录，保护当前基线。
