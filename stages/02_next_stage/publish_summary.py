"""Prepare a small public technical summary; never copies local document reports."""
from pathlib import Path
import hashlib,json,shutil
import pandas as pd
from experiment import HERE,OUT,save_json

def main():
    target=HERE/'summary';target.mkdir(exist_ok=True)
    for name in ['comparison.csv','all_results.csv','analysis_protocol.json','data_audit.json','policy_diagnostics.csv','verification.json']:
        shutil.copy2(OUT/name,target/name)
    for name in ['study_plan.json','study_plan_calibrated.json']:
        shutil.copy2(OUT/name,target/name)
    models=pd.read_csv(OUT/'all_results.csv');records=[]
    for row in models[models.main_comparison].itertuples():
        source=OUT/row.run;dest=target/'runs'/row.run;dest.mkdir(parents=True,exist_ok=True)
        for name in ['config.json','training.csv','validation.csv','selection.json','completion.json']:
            shutil.copy2(source/name,dest/name)
        for item in (source/'evaluations').glob('*_test'):
            for name in ['metrics.json','episodes.csv']:shutil.copy2(item/name,dest/('test_'+name))
        records.append(dict(run=row.run,selected_step=row.selected_step,sha256=row.checkpoint_sha256))
    save_json(target/'checkpoints.json',dict(local_checkpoints=records,weights_in_git=False))
    comparison=pd.read_csv(OUT/'comparison.csv')
    lines=['# 2026-11-29 控制接口与离线策略对照','',
      '四配置 × 三个初始化种子，统一 30,000 步、batch 256。按验证集选择检查点，在固定 103 辆测试车上评价。下表为三次训练的均值 ± 样本标准差（百分点）。','',
      '| 配置 | 到达率 ↑ | 碰撞率 ↓ | 超时率 ↓ |','|---|---:|---:|---:|']
    for r in comparison.itertuples():
        lines.append(f'| {r.group} | {r.success_rate_mean:.1%} ± {100*r.success_rate_std:.1f} | {r.collision_rate_mean:.1%} ± {100*r.collision_rate_std:.1f} | {r.timeout_rate_mean:.1%} |')
    lines += ['', 'CQL-Cal 表示含 BC 均值约束和 Cal-QL 式回报校准的研究变体。校准没有消除训练后期发散；测试使用验证集选中的检查点，不能将完成训练视作稳定收敛。', '',
      '控制器诊断在验证集读取真实记录速度：原控制器 88/103 到达，移除 15 m/s 加速门控后 103/103；直接执行记录加速度亦为 103/103。这些读取未来记录的诊断不是模型成绩。','',
      '训练奖励仍为速度项。安全奖励、可信恢复数据、CQL 采样方差及关键计算是后续重点。背景车辆不响应本车，仍是同记录内按车辆留出的测试，不代表跨场景泛化。','',
      '第一阶段每次 105,000 步，网络和控制器不同；跨周差异不能作为单因素因果结论。完整逐次结果包含所有短预算、未校准失败试跑；主对照由 `main_comparison` 列明确标识。','',
      '本目录保留配置、训练与验证日志、模型选择依据、测试指标和逐车计数。完整权重和逐帧轨迹保存在运行机器的结果目录；这里没有宣称 Git 含有这些大文件。复现命令见 [阶段说明](../README.md)。']
    (target/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(target/'source_hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    print('Prepared public technical summary:',target)

if __name__=='__main__':main()
