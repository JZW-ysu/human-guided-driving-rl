"""Training-only diagnostics of deterministic versus sampled CQL actions."""
import numpy as np
import pandas as pd
import torch
from experiment import OUT, SPLITS, load_arrays, load_new, seed_all, ACCEL_SCALE

def main():
    torch.set_num_threads(1);arr=load_arrays();ix=SPLITS['train'][::max(1,len(SPLITS['train'])//512)][:512]
    s=torch.tensor(arr['state'][ix]);rows=[]
    for folder in sorted(OUT.glob('cql_cal_*_s30000')):
        if not (folder/'completion.json').exists():continue
        for which in ('best','checkpoint'):
            seed_all(1729);agent,cp=load_new(folder/(which+'.pt'));mode=cp['config']['action_mode']
            for name in ('q1','q2'):getattr(agent,name).load_state_dict(cp[name])
            target=2*arr['action'][ix]-1 if mode=='speed' else (25*arr['action'][ix]-arr['state'][ix,3:4])/(.1*ACCEL_SCALE)
            target=torch.tensor(target)
            with torch.no_grad():
                det=agent.act(s);sample,_=agent.actor.sample(s.repeat_interleave(8,0));x=agent.actor.encode(s)
                qdata=torch.minimum(agent.q1(x,target),agent.q2(x,target))
                qsample=torch.minimum(agent.q1(x.repeat_interleave(8,0),sample),agent.q2(x.repeat_interleave(8,0),sample))
            physical=12.5 if mode=='speed' else ACCEL_SCALE
            rows.append(dict(run=folder.name,checkpoint=which,step=cp['step'],sample_size=512,source='training_only',physical_unit='m/s' if mode=='speed' else 'm/s2',
                deterministic_action_mae=float((det-target).abs().mean())*physical,
                sampled_action_mae=float((sample-target.repeat_interleave(8,0)).abs().mean())*physical,
                q_data_mean=float(qdata.mean()),q_sample_mean=float(qsample.mean())))
    pd.DataFrame(rows).to_csv(OUT/'policy_diagnostics.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
