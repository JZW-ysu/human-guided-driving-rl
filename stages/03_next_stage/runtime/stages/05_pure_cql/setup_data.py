"""Freeze real logged training transitions and local-only observation interface."""
from pathlib import Path
import sys
import os
import json
import time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'02_next_stage'))
from experiment import BASE, StudyEnv, aggregate
from src.data import Scene, load_arrays
from safety_reward import risk_features

DT=.1
LIMIT=4.
OBS_DIM=49
SCHEMA='ego4_neighbor5x9_real_v2'


def save_json(path,value):
    """Atomic JSON save with retry for transient OneDrive/read-handle locks."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(40):
        try:
            os.replace(temporary,path)
            return
        except PermissionError:
            if attempt==39:raise
            time.sleep(min(.05*(attempt+1),1.))


def split_indices(split, vehicles=False):
    with np.load(BASE/'data/processed/splits.npz') as splits:
        return splits[split+('_vehicles' if vehicles else '')].copy()


def observation(raw):
    s=np.asarray(raw)
    speed=s[...,3]
    ego=np.stack((speed/20,(speed-s[...,2])/(DT*LIMIT),s[...,6]/5,s[...,7]/2),axis=-1)
    n=s[...,8:43].reshape(*s.shape[:-1],5,7)
    mask=s[...,44:49]
    length,width,left,forward,v,cosine,sine=np.moveaxis(n,-1,0)
    neighbors=np.stack((length/5,width/2,left/30,forward/30,(v*cosine-speed[...,None])/20,
                       v*sine/20,cosine,sine,mask),axis=-1)*mask[...,None]
    return np.concatenate((ego,neighbors.reshape(*s.shape[:-1],45)),axis=-1).astype(np.float32)


def sensed(env):
    c=env.car
    return env.scene.encode(env.vehicle_id,env.times[env.row],c.x,c.y,c.heading,
                            c.speed,env.old_speed,c.length,c.width)


def reward_terms(raw,following,collision):
    risk=risk_features(following)
    v=following[:,3]
    acc=(v-raw[:,3])/DT
    prev=(raw[:,3]-raw[:,2])/DT
    jerk=(acc-prev)/DT
    return np.column_stack((.20*(np.minimum(v,18)-np.maximum(v-18,0))/18,
           -.8*risk['ttc_risk'],-.3*risk['headway_risk'],
           -.04*(acc/LIMIT)**2,-.025*np.minimum((jerk/5)**2,1),-12*collision)).astype(np.float32)


def evaluate(policy,split,map_obs=False,wide_obs=False,motion_obs=False,pose_obs=False,yaw_obs=False):
    external=split=='usa_ep0'
    scene=Scene(BASE/'data/tracks/DR_USA_Intersection_EP0/vehicle_tracks_000.csv') if external else Scene()
    ids=sorted(scene.tracks) if external else split_indices(split,True)
    envs=[StudyEnv(scene,vid,'acceleration') for vid in ids]
    active=envs
    if map_obs:
        from geometry import LocalMap
        local_map=LocalMap('DR_USA_Intersection_EP0' if external else 'DR_CHN_Merging_ZS')
    if wide_obs:
        from wide_observation import sensed as wide_sensed
    if motion_obs:
        from motion_observation import sensed as wide_sensed
    if yaw_obs:
        from yaw_observation import sensed as wide_sensed
    if pose_obs:
        from pose_observation import sensed as wide_sensed,MapFrame
        scene.localization_frame=MapFrame('DR_USA_Intersection_EP0' if external else 'DR_CHN_Merging_ZS')
    while active:
        obs=np.stack([wide_sensed(env) for env in active]) if wide_obs else observation(np.stack([sensed(env) for env in active]))
        if map_obs:
            poses=np.asarray([[e.car.x,e.car.y,e.car.heading] for e in active])
            obs=np.column_stack((obs,local_map.encode(poses)))
        cmds=np.asarray(policy(obs))
        if cmds.shape!=(len(active),) or not np.isfinite(cmds).all() or abs(cmds).max()>LIMIT+1e-5:
            raise ValueError('Policy must output one bounded physical acceleration per observation')
        active=[env for env,cmd in zip(active,cmds,strict=True) if not env.step(float(cmd/LIMIT))]
    rows=[]
    for env in envs:
        row=env.metrics()
        a=np.asarray([r['acceleration'] for r in env.records])
        row['mean_abs_jerk_mps3']=float(abs(np.diff(a)).mean()/DT) if len(a)>1 else 0.
        rows.append(row)
    df=pd.DataFrame(rows)
    metrics=aggregate(df)
    metrics['mean_abs_jerk_mps3']=float(df.mean_abs_jerk_mps3.mean())
    return metrics,df


def build():
    out=HERE/'data'
    out.mkdir(exist_ok=True)
    arrays=load_arrays()
    ep=pd.read_csv(BASE/'data/processed/episodes.csv')
    vehicles=np.repeat(ep.vehicle_id.to_numpy(),ep.transitions.to_numpy())
    ix=split_indices('train')
    raw,nxt=arrays['state'][ix],arrays['next_state'][ix]
    actions=(nxt[:,3]-raw[:,3])/DT
    terms=reward_terms(raw,nxt,np.zeros(len(raw)))
    end=arrays['not_done'][ix,0]==0
    path=out/'human.npz'
    if path.exists(): raise FileExistsError(path)
    np.savez_compressed(path,schema=SCHEMA,obs=observation(raw),next_obs=observation(nxt),
           action=actions,reward=terms.sum(1),terms=terms,terminated=np.zeros(len(raw),bool),
           episode_end=end,vehicle=vehicles[ix],source=np.zeros(len(raw),np.int8))
    save_json(out/'human.json',dict(rows=len(ix),vehicles=len(np.unique(vehicles[ix])),source='recorded human trajectories only',
              action_range=[float(actions.min()),float(actions.max())],split_seed=42,
              collision_labels='unavailable',bootstrap='all real recording ends are censored',
              reward_weights=[.2,-.8,-.3,-.04,-.025,-12]))


if __name__=='__main__':build()

