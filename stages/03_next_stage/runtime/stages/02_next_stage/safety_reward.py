"""Bounded, auditable reward features from recorded states and transitions.

TTC is a constant-velocity, fixed-orientation swept-rectangle proxy, not a
collision probability or a ground-truth future collision label. It uses only
the five observed neighbours. No synthetic transitions or accidents are added.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from experiment import BASE, HERE, SPLITS, load_arrays, save_json

FOLLOW=HERE/'results/cql_safety_followup_2026_11_29'
SPEC=dict(dt_seconds=.1,ttc_horizon_seconds=4.,headway_reference_seconds=1.5,
          acceleration_scale_mps2=4.,progress_weight=.5,ttc_weight=2.,
          headway_weight=.5,acceleration_weight=.05,jerk_weight=.02,
          overlap_weight=10.,jerk_scale='training 95th percentile, at least 1 m/s^3',
          arrival_bonus=0.,record_end_bonus=0.,uses_future_trajectories=False,
          ttc_model='constant velocities and orientations, swept oriented rectangles',
          source='https://doi.org/10.1016/j.trc.2020.102662',
          status='project-specific bounded design; weights are hypotheses, not a universal standard')

def risk_features(states):
    s=np.asarray(states,dtype=np.float64).reshape(-1,49);n=s[:,8:43].reshape(-1,5,7)
    valid=s[:,44:49]>.5;front=n[:,:,3];left=n[:,:,2];c=n[:,:,5];sn=n[:,:,6]
    el=s[:,6:7]/2;ew=s[:,7:8]/2;ol=n[:,:,0]/2;ow=n[:,:,1]/2
    # Four separating axes: ego forward/left, other forward/left.
    distance=np.stack([front,left,front*c+left*sn,-front*sn+left*c],-1)
    radius=np.stack([el+ol*abs(c)+ow*abs(sn),ew+ol*abs(sn)+ow*abs(c),
                     ol+el*abs(c)+ew*abs(sn),ow+el*abs(sn)+ew*abs(c)],-1)
    ego_v=s[:,3:4];other_v=n[:,:,4]
    rel_x=other_v*c-ego_v;rel_y=other_v*sn
    velocity=np.stack([rel_x,rel_y,rel_x*c+rel_y*sn,-rel_x*sn+rel_y*c],-1)
    moving=abs(velocity)>1e-8;safe_v=np.where(moving,velocity,1.)
    t1=(-radius-distance)/safe_v;t2=(radius-distance)/safe_v
    enter=np.minimum(t1,t2);leave=np.maximum(t1,t2)
    separated=abs(distance)>radius+1e-9
    enter=np.where(moving,enter,np.where(separated,np.inf,-np.inf))
    leave=np.where(moving,leave,np.where(separated,-np.inf,np.inf))
    start=np.maximum(enter.max(-1),0.);end=leave.min(-1)
    ttc=np.where(valid&(end>=start),start,np.inf)
    minimum=ttc.min(1)
    overlap=(valid&(~separated).all(-1)).any(1)
    ttc_risk=np.square(np.clip(1-minimum/SPEC['ttc_horizon_seconds'],0,1))
    # Headway is a separate aligned-front margin, not a collision label.
    same_corridor=valid&(front>0)&(c>.9)&(abs(left)<radius[:,:,1])
    gap=np.maximum(front-radius[:,:,0],0.)
    headway=gap/np.maximum(ego_v,.1)
    headway_risk=np.where(same_corridor,np.square(np.clip(1-headway/SPEC['headway_reference_seconds'],0,1)),0).max(1)
    return dict(ttc_seconds=minimum,ttc_risk=ttc_risk,headway_risk=headway_risk,geometric_overlap=overlap.astype(float))

def build_reward(save=True):
    arr=load_arrays();s=arr['state'];ns=arr['next_state'];risk=risk_features(ns)
    acc=(ns[:,3]-s[:,3])/.1;previous=(s[:,3]-s[:,2])/.1;jerk=(acc-previous)/.1
    known_history=np.ones(len(s),bool)
    ep=pd.read_csv(BASE/'data/processed/episodes.csv');known_history[ep.start.to_numpy(int)]=False
    train=SPLITS['train'];good=train[known_history[train]]
    jerk_scale=max(1.,float(np.percentile(abs(jerk[good]),95)))
    terms=dict(progress=.5*np.clip(ns[:,3]/25,0,1),
               ttc=-2*risk['ttc_risk'],headway=-.5*risk['headway_risk'],
               acceleration=-.05*np.minimum((acc/4)**2,1),
               jerk=-.02*np.minimum((jerk/jerk_scale)**2,1)*known_history,
               overlap=-10*risk['geometric_overlap'])
    reward=sum(terms.values()).astype(np.float32).reshape(-1,1)
    if save:
        FOLLOW.mkdir(parents=True,exist_ok=True)
        spec=dict(SPEC,jerk_scale_value_mps3=jerk_scale,normalization_split='train only',
                  neighbour_scope='five observations, 30 m radius, forward distance > -12 m',
                  terminal_semantics='keep original finite-record mask; no fabricated arrival labels')
        save_json(FOLLOW/'reward_spec.json',spec);rows=[]
        for split in ('train','validation','test'):
            ix=SPLITS[split];finite=risk['ttc_seconds'][ix];finite=finite[np.isfinite(finite)]
            row=dict(split=split,rows=len(ix),negative_reward_rows=int((reward[ix]<0).sum()),
                     overlap_rows=int(risk['geometric_overlap'][ix].sum()),
                     ttc_below_4s_rows=int((risk['ttc_seconds'][ix]<4).sum()),
                     ttc_below_2s_rows=int((risk['ttc_seconds'][ix]<2).sum()),
                     ttc_quantiles=np.percentile(finite,[0,25,50,75,100]).tolist() if len(finite) else [],
                     reward_quantiles=np.percentile(reward[ix],[0,1,50,99,100]).tolist())
            row['term_means']={k:float(v[ix].mean()) for k,v in terms.items()};rows.append(row)
        save_json(FOLLOW/'reward_audit.json',dict(splits=rows,synthetic_transitions=0,ground_truth_crash_labels_available=False,
                     overlap_interpretation='rectangle overlap in observed states; not independently verified real accidents'))
        np.savez_compressed(FOLLOW/'reward_components.npz',reward=reward,**terms,**risk)
    return reward,risk,terms,jerk_scale

if __name__=='__main__':
    reward,risk,terms,scale=build_reward()
    print('reward',reward.shape,'jerk normalization',scale)
    print(json.dumps(json.loads((FOLLOW/'reward_audit.json').read_text()),ensure_ascii=False,indent=2))
