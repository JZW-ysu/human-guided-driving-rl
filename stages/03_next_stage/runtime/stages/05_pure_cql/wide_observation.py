"""Wider current-frame perception, without route goals or future traffic."""
import numpy as np
import pandas as pd
from setup_data import HERE,BASE,Scene,split_indices,save_json

NEIGHBORS=10
RADIUS=80.
BACK=40.
SCHEMA='ego4_neighbor10x9_real_v1'


def encode(scene,vid,timestamp,x,y,heading,speed,previous,length,width):
    frame=scene.frames[int(timestamp)]
    delta=frame[:,1:3]-[x,y]
    c,s=np.cos(heading),np.sin(heading)
    forward=delta[:,0]*c+delta[:,1]*s
    left=-delta[:,0]*s+delta[:,1]*c
    dist=np.square(delta).sum(1)
    ix=np.flatnonzero((frame[:,0]!=vid)&(dist<=RADIUS**2)&(forward>-BACK))
    ix=ix[np.argsort(dist[ix],kind='stable')[:NEIGHBORS]]
    n=np.zeros((NEIGHBORS,9),np.float32)
    angle=frame[ix,5]-heading
    n[:len(ix)]=np.column_stack((frame[ix,6]/5,frame[ix,7]/2,left[ix]/30,forward[ix]/30,
                 (frame[ix,8]*np.cos(angle)-speed)/20,frame[ix,8]*np.sin(angle)/20,
                 np.cos(angle),np.sin(angle),np.ones(len(ix))))
    return np.r_[speed/20,(speed-previous)/.4,length/5,width/2,n.flatten()].astype(np.float32)


def sensed(env):
    c=env.car
    return encode(env.scene,env.vehicle_id,env.times[env.row],c.x,c.y,c.heading,c.speed,env.old_speed,c.length,c.width)


def build():
    scene=Scene()
    episodes=pd.read_csv(BASE/'data/processed/episodes.csv')
    states=[]
    successors=[]
    train=set(split_indices('train',True))
    for ep in episodes.itertuples():
        vid=int(ep.vehicle_id)
        if vid not in train:continue
        t=scene.tracks[vid]
        obs=[]
        for i,row in enumerate(t.itertuples()):
            obs.append(encode(scene,vid,row.timestamp_ms,row.x,row.y,row.psi_rad,row.speed,
                              t.speed.iloc[max(0,i-1)],row.length,row.width))
        states.extend(obs[:-1])
        successors.extend(obs[1:])
    with np.load(HERE/'data/human.npz') as z:result={k:z[k].copy() for k in z.files}
    result.update(obs=np.array(states),next_obs=np.array(successors),schema=SCHEMA)
    p=HERE/'data/human_wide.npz'
    with p.with_suffix('.pending').open('xb') as f:np.savez_compressed(f,**result)
    p.with_suffix('.pending').replace(p)
    save_json(p.with_suffix('.json'),dict(neighbors=NEIGHBORS,radius=RADIUS,back=BACK,dim=result['obs'].shape[1],
              encoding='physical current ego and traffic state only',rows=len(states)))

if __name__=='__main__':build()

