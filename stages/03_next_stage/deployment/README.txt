纯神经连续加速度策略。安装 numpy / torch 后，在此目录执行：
python continuous_policy.py
程序将核对 256 个固定训练观测上的输出。无需原始数据、模拟器、IDM 或训练脚本。
API: from continuous_policy import load_policy; policy=load_policy("continuous_cql_actor.pt"); a=policy(obs)
obs 是已按 observation_schema 编码的当前观测。单条输入返回 float，单位 m/s²。
输入字段与尺度见模型卡及报告；该入口不负责传感器感知或横向控制。

测试结论：代表模型 64/103 到达、26/103 碰撞、13/103 超时。
到达率 62.14%、碰撞率 25.24%、超时率 12.62%，未达到全部性能目标。
详细的 94 维字段、缩放和车辆筛选规则位于 model_card.json 的 observation_contract。
