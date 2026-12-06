# 第三方来源与归属

## offlineRL-INTERACTION

- 上游仓库：<https://github.com/weiaiF/offlineRL-INTERACTION>
- 固定版本：`9784f6d107994515cf2baca6a55c5999aaee8b7d`
- 对应论文：*Offline Reinforcement Learning for Autonomous Driving with Real World Driving Data*
- 本阶段依据其公开 BC/CQL 实现、经验池、轨迹和仿真设计整理 Python 工程。

上游算法与数据的归属保留给原作者及原数据权利人。本仓库添加了数据核验、固定划分、Python 回放评估、可视化、文档和发布管理；不是原作者官方发行版。

## 数据范围

交付包含指定版本仓库中公开的驾驶数据，不代表 INTERACTION 官方数据库的全部内容，也不包含作者未公开的经验池。详细清单见 [DATA.md](DATA.md)。

## 许可状态

所核对的上游版本没有独立的 LICENSE 文件，README 中 License 部分没有给出许可条款。本仓库因此没有给第三方代码或数据重新指定 MIT 等宽泛许可证，也不声称授予第三方素材的额外使用权。使用或再分发时应核对原作者及原数据集的条款。

Python、NumPy、pandas、PyTorch、Streamlit 和 Plotly 由各自项目维护；本仓库通过依赖列表安装它们，不打包其运行环境。
