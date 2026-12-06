"""Offline recovery supervision from training logs, never Bellman transitions.

A fixed 2-second cubic Hermite connection supplies an initial-acceleration label.
Future log information is used only to make this supervised label, not input.
No trajectory controller is executed by the policy or used in CQL transitions.
"""
import argparse
import hashlib
import numpy as np
from setup_data import HERE,BASE,Scene,split_indices,save_json,LIMIT
from wide_observation import encode,SCHEMA as WIDE_SCHEMA
from risk_observation import risk_features

def cubic_acceleration(distance,speed,end_speed,horizon):
    return 6*distance/horizon**2-(4*speed+2*end_speed)/horizon

def cubic_is_feasible(distance,speed,end_speed,horizon):
    a=cubic_acceleration(distance,speed,end_speed,horizon)
    j=6*(speed+end_speed)/horizon**2-12*distance/horizon**3
    times=np.linspace(0,horizon,9)
    return abs(a)<=LIMIT and abs(a+j*horizon)<=LIMIT and np.min(speed+a*times+.5*j*times**2)>=-1e-6

def build(output,pose=False,seed=20261203,horizon=20,yaw=False):
    if output.exists():raise FileExistsError(output)
    if pose and yaw:raise ValueError('Pose and yaw are separate observation ablations')
    scene=Scene();rng=np.random.default_rng(seed)
    train=split_indices('train',True)
    rows=[];actions=[];vehicles=[];rejected=0
    if pose:
        from pose_observation import MapFrame,SCHEMA
        frame=MapFrame()
    else:SCHEMA=WIDE_SCHEMA
    if yaw:
        from yaw_observation import yaw_feature,SCHEMA
    for vid in train:
        track=scene.tracks[int(vid)]
        xy=track[['x','y']].to_numpy()
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        speed=track.speed.to_numpy()
        for i,row in enumerate(track.itertuples()):
            if i+horizon>=len(track):break
            duration=float((track.timestamp_ms.iloc[i+horizon]-row.timestamp_ms)/1000)
            if abs(duration-.1*horizon)>1e-6:continue
            for branch in range(2):
                shift=rng.uniform(-1,1)
                perturb=rng.uniform(-.5,.5)
                v=max(0,float(speed[i]+perturb))
                distance=float(arc[i+horizon]-arc[i]-shift)
                if not cubic_is_feasible(distance,v,speed[i+horizon],duration):
                    rejected+=1;continue
                label=cubic_acceleration(distance,v,speed[i+horizon],duration)
                x=row.x+shift*np.cos(row.psi_rad)
                y=row.y+shift*np.sin(row.psi_rad)
                prev=max(0,float(speed[max(0,i-1)]+perturb))
                o=encode(scene,int(vid),row.timestamp_ms,x,y,row.psi_rad,v,prev,row.length,row.width)
                if risk_features(o)['ttc_seconds'][0]==0:
                    rejected+=1;continue
                if pose:o=np.r_[o,frame.encode([[x,y,row.psi_rad]])[0]].astype(np.float32)
                if yaw:o[1]=yaw_feature(row.psi_rad,track.psi_rad.iloc[max(0,i-1)])
                rows.append(o);actions.append(label);vehicles.append(vid)
    with output.open('xb') as f:
        np.savez_compressed(f,obs=np.asarray(rows,np.float32),action=np.asarray(actions,np.float32),
                            vehicle=np.asarray(vehicles,np.int64),schema=SCHEMA,
                            purpose='supervised_recovery_labels_only')
    metadata=dict(rows=len(rows),rejected=rejected,seed=seed,horizon_steps=horizon,
                  horizon_seconds=horizon*.1,position_shift_m=[-1,1],speed_shift_mps=[-.5,.5],
                  labels='initial acceleration of cubic Hermite connection to training log at +2 seconds',
                  use='actor supervision only; NEVER a Bellman or CQL transition',
                  future_input=False,pose=pose,yaw=yaw,schema=SCHEMA,
                  dataset_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    save_json(output.with_suffix('.json'),metadata)
    print(metadata,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=__import__('pathlib').Path)
    p.add_argument('--pose',action='store_true')
    p.add_argument('--yaw',action='store_true')
    args=p.parse_args();build(args.output,args.pose,yaw=args.yaw)

