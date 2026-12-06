"""Fixed data collection with an offline-trained neural BC behavior policy.

This script must finish and freeze the dataset before a consuming CQL run.
It never queries a CQL learner, heldout ego track, or an expert future action.
"""
import argparse
import hashlib
import numpy as np
import torch
from setup_data import *
from train import load_actor
from wide_observation import sensed as wide_sensed,SCHEMA as WIDE_SCHEMA

def collect(checkpoint,output,seed=20261203):
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(1)
    policy=load_actor(checkpoint)
    if policy.encoder.neighbors!=10 or policy.encoder.map_count:
        raise ValueError('Collector uses ten current-frame neighbors without map')
    motion=policy.encoder.neighbor_features==11
    pose=policy.encoder.pose_dim>0
    yaw=policy.yaw_obs
    if yaw:
        from yaw_observation import sensed as observe,SCHEMA as schema
    elif pose:
        from pose_observation import sensed as observe,SCHEMA as schema
    elif motion:
        from motion_observation import sensed as observe,SCHEMA as schema
    else:observe,schema=wide_sensed,WIDE_SCHEMA
    scene=Scene()
    rng=np.random.default_rng(seed)
    recorded={k:[] for k in ('obs','next_obs','action','reward','terms','terminated','episode_end','vehicle','source')}
    outcome=[]
    for sigma in (0.,.5,1.):
        envs=[StudyEnv(scene,vid,'acceleration') for vid in split_indices('train',True)]
        noise={e.vehicle_id:0. for e in envs}
        active=envs
        while active:
            o=np.stack([observe(e) for e in active])
            raw=np.stack([sensed(e) for e in active])
            means=policy.command(o)
            actions=[]
            for e,mu in zip(active,means,strict=True):
                eps=.8*noise[e.vehicle_id]+np.sqrt(1-.8**2)*sigma*rng.normal()
                noise[e.vehicle_id]=eps
                actions.append(np.clip(mu+eps,-4,4))
            actions=np.asarray(actions,dtype=np.float32)
            done=[e.step(float(a/4)) for e,a in zip(active,actions,strict=True)]
            nxt=np.stack([observe(e) for e in active])
            raw_next=np.stack([sensed(e) for e in active])
            crash=np.array([e.result=='collision' for e in active])
            terms=reward_terms(raw,raw_next,crash)
            batch=dict(obs=o,next_obs=nxt,action=actions,reward=terms.sum(1),terms=terms,
                       terminated=crash,episode_end=np.asarray(done),vehicle=np.asarray([e.vehicle_id for e in active]),
                       source=np.full(len(active),2,dtype=np.int8))
            for k,v in batch.items():recorded[k].append(v)
            active=[e for e,d in zip(active,done,strict=True) if not d]
        counts={label:sum(e.result==result for e in envs) for label,result in
                [('success','success'),('collision','collision'),('timeout','time_exceed')]}
        outcome.append(dict(noise_sigma=sigma,**counts))
        print(sigma,counts,flush=True)
    filename='human_pose.npz' if pose else ('human_motion.npz' if motion else 'human_wide.npz')
    if yaw:filename='human_yaw.npz'
    with np.load(HERE/'data'/filename) as z:
        merged={k:np.concatenate([z[k],*recorded[k]]) for k in recorded}
    temporary=output.with_suffix('.pending')
    with temporary.open('xb') as stream:np.savez_compressed(stream,schema=schema,**merged)
    temporary.replace(output)
    save_json(output.with_suffix('.json'),dict(collector='offline-trained neural BC plus fixed AR(0.8) noise',
              checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              seed=seed,source_codes={'0':'real human','2':'fixed neural BC rollout'},
              outcomes=outcome,human_rows=75764,synthetic_rows=len(merged['action'])-75764,
              synthetic_collisions=int(merged['terminated'].sum()),train_vehicles=478,
              dataset_sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
    print(output,len(merged['action']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    collect(a.checkpoint,a.output)

