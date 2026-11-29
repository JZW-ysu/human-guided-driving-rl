"""Aggregate preselected held-out results; never selects configurations from test outcomes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiment import OUT, save_json

def main():
    test=pd.read_csv(OUT/'test_summary.csv');rows=[]
    for row in test.to_dict('records'):
        folder=OUT/row['run'];c=json.loads((folder/'config.json').read_text(encoding='utf-8'))
        train=pd.read_csv(folder/'training.csv');val=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
        row.update(algorithm=c['algorithm'],action_mode=c['action_mode'],seed=c['seed'],calibration=c.get('calibration',False),method=c['method'],validation_success_rate=val['metrics']['success_rate'],
                   final_q_mean=float(train.q_mean.iloc[-1]) if 'q_mean' in train else np.nan,
                   final_bellman=float(train.bellman.iloc[-1]) if 'bellman' in train else np.nan)
        row['group']=('BC' if c['algorithm']=='bc' else 'CQL-Cal' if c.get('calibration') else 'CQL-pilot')+'-'+c['action_mode']
        row['main_comparison']=c['steps']==30000 and (c['algorithm']=='bc' or c.get('calibration',False))
        rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(OUT/'all_results.csv',index=False)
    main=df[df.main_comparison];summary=[]
    for name,g in main.groupby('group',sort=False):
        row=dict(group=name,seeds=len(g),steps=30000,test_vehicles_per_seed=103)
        for field in ['success_rate','collision_rate','timeout_rate','mean_return','mean_ade_m','mean_abs_acc_mps2','mean_abs_jerk_mps3','open_loop_next_speed_mae_mps','speed_tracking_mae_mps']:
            row[field+'_mean']=float(g[field].mean());row[field+'_std']=float(g[field].std(ddof=1)) if len(g)>1 else 0.
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'comparison.csv',index=False)
    save_json(OUT/'analysis_protocol.json',dict(group_count=len(summary),completed_runs=len(df),main_runs=len(main),seeds_per_group=3,standard_deviation='sample, ddof=1',
        checkpoint_selection='validation only: success, then collisions, then ADE',
        historical_baseline_comparable_budget=False,held_out_unit='vehicle, within same recording; not independent traffic scenes',
        main_budget=30000,historical_budget=105000,reward_changed=False,
        policy_variant='residual deterministic BC; CQL-Cal uses BC anchor and Cal-QL-inspired finite-record-return calibration; no online fine-tuning',
        test_tuning=False,all_failures_retained=True))
    print(pd.DataFrame(summary)[['group','seeds','success_rate_mean','collision_rate_mean','timeout_rate_mean']].to_string(index=False))

if __name__=='__main__':main()
