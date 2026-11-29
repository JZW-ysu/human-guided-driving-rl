"""Publish only small technical evidence, excluding private reports and weights."""
import hashlib,json,shutil
import pandas as pd
from experiment import HERE,save_json
from safety_reward import FOLLOW

def main():
    target=HERE/'summary/cql_reward_followup';target.mkdir(parents=True,exist_ok=True)
    if not json.loads((FOLLOW/'verification.json').read_text())['passed']:raise RuntimeError('Verification required')
    for name in ('comparison.csv','all_results.csv','paired_differences.csv','verification.json','study_plan.json',
                 'reward_spec.json','reward_audit.json','risk_comparison.csv'):
        shutil.copy2(FOLLOW/name,target/name)
    allrows=pd.read_csv(FOLLOW/'all_results.csv');records=[]
    for row in allrows.itertuples():
        source=FOLLOW/row.run;dest=target/'runs'/row.run;dest.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','training.csv','validation.csv','selection.json','completion.json'):
            shutil.copy2(source/name,dest/name)
        ev=source/'evaluations'/f'step_{row.selected_step:09d}_test'
        for name in ('metrics.json','episodes.csv','risk_summary.json','risk_episodes.csv'):
            shutil.copy2(ev/name,dest/('test_'+name))
        records.append(dict(run=row.run,selected_step=row.selected_step,sha256=row.checkpoint_sha256))
    save_json(target/'checkpoints.json',dict(local_checkpoints=records,weights_in_git=False))
    comparison=pd.read_csv(FOLLOW/'comparison.csv')
    lines=['# CQL 关键计算与安全奖励对照结果','',
           '2026-11-29：四组各三个种子，30,000 步、batch 256、直接加速度接口。全部配置先登记，验证选模型，固定 103 辆测试车统一评价。百分比后的 ± 为三个种子的样本标准差，单位为百分点。','',
           '| 配置 | 到达率 | 碰撞率 | 超时率 |','|---|---:|---:|---:|']
    for r in comparison.itertuples():
        lines.append(f'| {r.variant} | {r.success_rate_mean:.1%} ± {100*r.success_rate_std:.1f} | {r.collision_rate_mean:.1%} ± {100*r.collision_rate_std:.1f} | {r.timeout_rate_mean:.1%} |')
    s=comparison.set_index('variant');a=s.loc['scaled_mse'];b=s.loc['raw_mse'];c=s.loc['raw_likelihood'];e=s.loc['raw_likelihood_safety']
    lines+=['', '## 结果解释','',
        f"取消 Q 缩放后，到达率增加 {100*(b.success_rate_mean-a.success_rate_mean):.1f} 个百分点，碰撞率均值未降低。末次记录的 Bellman 均方误差三种子均值从 {a.final_bellman_mean:.1f} 降到 {b.final_bellman_mean:.2f}，剧烈数值发散明显减轻；末段 Q 和误差仍有趋势，不能据此证明收敛。",'',
        f"同时，平均绝对加速度从 {a.mean_abs_acc_mps2_mean:.3f} 增至 {b.mean_abs_acc_mps2_mean:.3f} m/s²，平均绝对加加速度从 {a.mean_abs_jerk_mps3_mean:.3f} 增至 {b.mean_abs_jerk_mps3_mean:.3f} m/s³。到达改善伴随更明显的速度调整，不能称为所有指标一起改善。",'',
        f"改成完整分布约束后，到达率为 {c.success_rate_mean:.1%}，碰撞率为 {c.collision_rate_mean:.1%}；加入本轮风险奖励后分别为 {e.success_rate_mean:.1%} 和 {e.collision_rate_mean:.1%}。本轮权重与标签设计没有带来进一步整体改善；这不等于证明所有风险奖励无效。",'',
        '逐车平均的 TTC 小于 2 秒暴露比例，原缩放组 11.84%，取消缩放组 13.20%，分布约束组 11.71%，风险奖励组 12.24%。碰撞终止帧不计入该暴露统计；它是常速度预测代理，而非独立的实际事故标签。', '',
        '![统一测试结果](figures/test_results.png)','', '![训练诊断](figures/training_diagnostics.png)']
    lines+=['','相邻对照分别检查：取消 Actor 的 Q 尺度归一化；从均值 MSE 改成行为负对数似然；加入风险与舒适性奖励。全部组共同修正 tanh log 密度数值计算及验证对训练随机流的影响。','',
            '算法仍包含 BC 约束和 Cal-QL 式训练回报校准，不等同于原版 CQL。训练记录没有观测到车辆矩形重叠；新增风险奖励不是新增事故标签，TTC 也不是碰撞概率。','',
            '安全奖励组的回报不能直接与其他组训练回报比较；所有测试继续使用同一原任务评分。到达、碰撞、超时和舒适性均保留。风险暴露统计是事后固定策略分析，不用于训练或选模。','',
            '详细公式、来源与运行步骤见 [实验设计](../../CQL_REWARD_STUDY.md)。第一轮结果见 [控制接口比较](../README.md)。','',
            '当前仍是同记录按车辆留出的非响应式交通回放；没有跨场景验证、安全屏障或恢复数据新增。研究改进不构成道路部署结论。完整权重和逐帧轨迹在本地结果目录，Git 保留配置、哈希、日志和逐车证据。']
    (target/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(target/'source_hashes.json',{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
        ('cql_followup.py','safety_reward.py','run_followup.py','analyze_followup.py','replay_risk.py','test_followup.py','experiment.py')})
    print('Published small technical evidence:',target)

if __name__=='__main__':main()
