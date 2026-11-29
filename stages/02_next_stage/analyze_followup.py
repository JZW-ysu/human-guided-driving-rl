"""Aggregate every preregistered seed; never choose variants on test results."""
import hashlib,json
import numpy as np
import pandas as pd
from cql_followup import VARIANTS
from safety_reward import FOLLOW
from experiment import SPLITS,Scene,save_json,HERE
from src.dashboard_data import scan_runs,build_replay

def slope(x,y):
    # Closed-form univariate least squares avoids loading a second BLAS/OpenMP
    # runtime beside PyTorch on Windows. No numerical-library override is used.
    dx=np.asarray(x,dtype=float)-np.mean(x);dy=np.asarray(y,dtype=float)-np.mean(y)
    return float((dx*dy).sum()/(dx*dx).sum())

def main():
    rows=[];checks=[];runs={r['directory'].name:r for r in scan_runs(FOLLOW)};scene=Scene();source_hashes=None
    for variant in VARIANTS:
        for seed in (0,1,2):
            folder=FOLLOW/f'{variant}_seed{seed}_s30000'
            if not (folder/'completion.json').exists():raise RuntimeError(f'Not complete: {folder.name}')
            selection=json.loads((folder/'selection.json').read_text());step=selection['step']
            config=json.loads((folder/'config.json').read_text())
            assert config['variant']==variant and config['seed']==seed and config['steps']==30000
            if source_hashes is None:source_hashes=config['source_sha256']
            assert config['source_sha256']==source_hashes
            assert all(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest for name,digest in source_hashes.items())
            dest=folder/'evaluations'/f'step_{step:09d}_test';m=json.loads((dest/'metrics.json').read_text())
            assert (dest/'complete.json').exists()
            assert m['checkpoint_sha256']==hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()
            ep=pd.read_csv(dest/'episodes.csv');tr=pd.read_csv(dest/'traces.csv.gz');train=pd.read_csv(folder/'training.csv')
            assert set(ep.vehicle_id)==set(SPLITS['test_vehicles'])
            assert len(ep)==103 and len(tr)==ep.steps.sum()
            for outcome,key in [('success','success'),('collision','collision'),('time_exceed','timeout')]:
                count=int((ep.result==outcome).sum())
                assert count==m[key+'_count'] and abs(count/103-m[key+'_rate'])<1e-12
            assert np.isfinite(tr[['x','y','speed','acceleration']]).all().all()
            assert int(train.step.iloc[-1])==30000 and np.isfinite(train).all().all()
            ev=next(e for e in runs[folder.name]['evaluations'] if e.split=='test')
            collision=ep[ep.result=='collision']
            if len(collision):
                row=collision.iloc[0];rep=build_replay(scene,[(folder.name,ev)],int(row.vehicle_id))
                assert rep['collision_step']==int(row.steps) and rep['models'][0]['collision_partner'] is not None
            last=train.iloc[-1];late=train[train.step>=25000]
            stats={k:float(last[k]) for k in ('bellman','q_mean','target_mean','alpha','sampled_action_mae_mps2','deterministic_action_mae_mps2','latent_std')}
            stats={f'final_{k}':v for k,v in stats.items()}
            stats['late_q_slope_per_1000']=slope(late.step/1000,late.q_mean)
            stats['late_td_slope_per_1000']=slope(late.step/1000,late.bellman)
            lastval=json.loads((folder/'evaluations/step_000030000_validation/metrics.json').read_text())
            rows.append(dict(run=folder.name,variant=variant,seed=seed,selected_step=step,
                             selected_validation_success=selection['metrics']['success_rate'],last_validation_success=lastval['success_rate'],**m,**stats))
            checks.append(dict(run=folder.name,test_vehicles=len(ep),trace_frames=len(tr),checkpoint_sha256=m['checkpoint_sha256'],dashboard_compatible=True))
    allrows=pd.DataFrame(rows);allrows.to_csv(FOLLOW/'all_results.csv',index=False)
    keys=['success_rate','collision_rate','timeout_rate','mean_ade_m','mean_abs_acc_mps2','mean_abs_jerk_mps3',
          'mean_return','open_loop_next_speed_mae_mps','final_bellman','final_q_mean','final_sampled_action_mae_mps2',
          'late_q_slope_per_1000','late_td_slope_per_1000']
    keys=[k for k in keys if k in allrows]
    summary=[]
    for variant in VARIANTS:
        d=allrows[allrows.variant==variant];row=dict(variant=variant,seeds=len(d))
        for k in keys:row[k+'_mean']=float(d[k].mean());row[k+'_std']=float(d[k].std(ddof=1))
        summary.append(row)
    pd.DataFrame(summary).to_csv(FOLLOW/'comparison.csv',index=False)
    paired=[]
    for before,after in zip(VARIANTS[:-1],VARIANTS[1:]):
        a=allrows[allrows.variant==before].set_index('seed');b=allrows[allrows.variant==after].set_index('seed')
        for seed in (0,1,2):
            paired.append(dict(before=before,after=after,seed=seed,arrival_change_pp=100*(b.loc[seed,'success_rate']-a.loc[seed,'success_rate']),
                               collision_change_pp=100*(b.loc[seed,'collision_rate']-a.loc[seed,'collision_rate'])))
    pd.DataFrame(paired).to_csv(FOLLOW/'paired_differences.csv',index=False)
    save_json(FOLLOW/'verification.json',dict(passed=True,runs=12,checks=checks))
    print(pd.DataFrame(summary)[['variant','success_rate_mean','collision_rate_mean','final_bellman_mean','final_q_mean_mean']].to_string(index=False))

if __name__=='__main__':main()
