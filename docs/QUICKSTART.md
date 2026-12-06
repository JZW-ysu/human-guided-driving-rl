# 运行指南

> 第三阶段已发布连续 CQL 与恢复数据：独立设置、运行步骤与结果见 [Stage 3](../stages/03_next_stage/README.md)。下文保留原阶段定义，不覆盖历史评估。

所有入口默认不训练。需要查看已有曲线与回放时，只恢复资产、安装依赖并启动网页即可。

## 1 获取完整内容

在终端中执行：

```powershell
git clone https://github.com/JZW-ysu/human-guided-driving-rl.git
cd human-guided-driving-rl
python scripts/restore_assets.py
python scripts/verify_repository.py
```

恢复程序使用 `assets.json` 中固定的 Release 地址，先校验完整 ZIP，再逐个校验并补齐 39 个大文件。已存在且相同的文件会跳过；不同文件会报错，避免覆盖个人修改。下载文件缓存在 `.cache/`，不提交 Git。恢复后不再需要网络读取数据。

如果本机已保存完整压缩包，可以离线恢复：

```powershell
python scripts/restore_assets.py --from-zip "D:\downloads\stage-01-complete.zip"
```

请使用当前 Release 中的 `stage-01-complete.zip`，其 SHA256 记录在 `assets.json` 和 Release 的 `SHA256SUMS.txt` 中。镜像、代理或浏览器下载后也必须通过脚本的哈希校验。

## 2 安装 Python 环境

使用 Python 3.10。Windows PowerShell：

```powershell
cd stages/01_offline_baseline
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe run.py check
.\.venv\Scripts\python.exe run.py dashboard
```

Linux/macOS，在同一阶段目录：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python run.py check
.venv/bin/python run.py dashboard
```

没有 Windows `py` 命令时，将它替换为已安装的 Python 3.10 解释器。安装依赖需要网络。查看现有模型结果与回放无需 GPU。PyTorch 的特定 CUDA 安装可依设备选择兼容的 2.5.1 版本；原实验环境记录在各实验 `config.json`。

## 3 查看网页

访问 **http://127.0.0.1:8501**；终端保持运行，`Ctrl+C` 停止服务。端口冲突时：

```powershell
.\.venv\Scripts\python.exe run.py dashboard --port 8502
```

总览中选择实验及“测试集（历史最终结果）”；原六次实验已结束，因此自动刷新不会凭空增加曲线。回放可选择一到两个实验及车辆。发生碰撞时红色提示并暂停，后退或从头回放可以观察碰撞前过程。

播放时，时间轴随进度更新并禁用拖动；点击“暂停”后可拖动。正常结束会停留在最后一帧，只有切换车辆或点击“从头回放”等明确操作才会从起点重新查看。轨迹时间和观看时间不同：测试集 BC seed 2 的车辆 617 共 328 帧、32.8 秒，1× 约需 32.8 秒，4× 约需 8.2 秒；绘制和浏览器调度可能带来少量延迟。

已有用户更新仓库文件后，应重新启动可视化服务并刷新网页。数据、模型和评估结果保持不变，不需要重新训练。安装上述网页依赖并恢复公开资产后，可在仓库根目录执行 `python -m unittest discover -s tests -v`，检查回放终点保持、旧时间轴事件、逐帧控制和碰撞暂停。

绘图背景是原始交通轨迹，不是道路边界。两个算法分别评估，仅在网页中叠加对比。`--headless` 可禁止自动打开浏览器；服务仍仅监听本机 `127.0.0.1`。

## 4 可选：重新评估已有模型

以下命令在第一阶段目录运行，写入新的验证集评估目录，不更新权重：

```powershell
.\.venv\Scripts\python.exe run.py evaluate --checkpoint results/bc_seed0/checkpoint.pt --output results/bc_seed0/evaluations/step_000105000_validation --run-name bc_seed0 --split validation --device cpu
```

评估完成后可在网页中切换到验证集。输出目录已存在时会写入该目录，因此请使用新的目录保留旧结果。完整测试评估用 `--split test` 并指定不同输出目录。

## 5 可选：未来明确需要时训练

**发布本仓库没有执行本节。** 以下示例使用新实验目录，并显式沿用原训练的线程数 1：

```powershell
.\.venv\Scripts\python.exe run.py train --algo bc --seed 0 --steps 105000 --threads 1 --output results/new_bc
.\.venv\Scripts\python.exe run.py train --algo cql --seed 0 --steps 105000 --threads 1 --output results/new_cql
```

默认每 500 步记录训练指标，每 5,000 步记录验证误差，每 10,000 步及最后一步评估验证集。独立 CPU 评估会使训练在评估边界等待；网页持续刷新。新实验会自动发现。`--resume` 用于按相同配置恢复；`--eval-every 0` 关闭周期闭环评估，正值须为 5,000 的倍数。其他参数见 `run.py train --help`。

不要用原六个实验目录承接新的训练。结果的评价边界见 [PROTOCOL.md](PROTOCOL.md)。

## 6 常见问题

| 现象 | 处理 |
|---|---|
| 缺少 `.npy` / `.pt` / `.csv.gz` | Git 克隆没有大文件，在仓库根目录运行恢复脚本 |
| SHA256 不匹配 | 重新下载指定 Release；如果本地文件是个人修改，先另存到新实验目录 |
| 找不到 Streamlit 或 Plotly | 使用当前阶段 `.venv` 的 Python 安装并运行 |
| 曲线不增长 | 原实验已经完成；网页不启动训练 |
| CQL 成绩很低 | 这是原始基线结果，不是网页错误；见结果说明 |

GitHub 自动检查使用 `python scripts/verify_repository.py --tracked-only`，不下载完整资产；本机完整核验应不加此参数。校验文件代表指定发布版本，以后主动修改代码需同步审阅并更新校验记录。
