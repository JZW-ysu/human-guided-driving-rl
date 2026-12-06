"""Detailed replay diagnostics; never used to supply policy inputs or training."""
import argparse
import numpy as np
import pandas as pd
import torch
from setup_data import *
from train import load_actor

def replay(checkpoint,split,out):
    torch.set_num_threads(1)
    actor=load_actor(checkpoint)
    external=split=='usa_ep0'
    scene=Scene(BASE/'data/tracks/DR_USA_Intersection_EP0/vehicle_tracks_000.csv') if external else Scene()
    ids=sorted(scene.tracks) if external else split_indices(split,True)
    envs=[StudyEnv(scene,int(vid),'acceleration') for vid in ids]
    if actor.yaw_obs:
        from yaw_observation import sensed as encode
    elif actor.encoder.pose_dim:
        from pose_observation import sensed as encode,MapFrame
        scene.localization_frame=MapFrame('DR_USA_Intersection_EP0' if external else 'DR_CHN_Merging_ZS')
    elif actor.encoder.neighbor_features==11:
        from motion_observation import sensed as encode
    elif actor.encoder.neighbors==10:
        from wide_observation import sensed as encode
    else:
        encode=lambda env:observation(sensed(env))
    mapper=None
    if actor.encoder.map_count:
        from geometry import LocalMap
        mapper=LocalMap('DR_USA_Intersection_EP0' if external else 'DR_CHN_Merging_ZS')
    active=envs
    while active:
        o=np.stack([encode(e) for e in active])
        if mapper:
            o=np.column_stack((o,mapper.encode([[e.car.x,e.car.y,e.car.heading] for e in active])))
        a=actor.command(o)
        active=[e for e,cmd in zip(active,a,strict=True) if not e.step(float(cmd/4))]
    summaries=[];frames=[]
    for e in envs:
        row=e.metrics()
        row['distance_to_goal_m']=float(np.linalg.norm(e.xy[-1]-[e.car.x,e.car.y]))
        row['end_speed_mps']=e.car.speed
        row['logged_speed_at_end_mps']=float(e.track.speed.iloc[e.row])
        hit,other=e.collision()
        if hit:
            f=e.scene.frames[int(e.times[e.row])]
            n=f[f[:,0]==other][0];d=n[1:3]-[e.car.x,e.car.y]
            row.update(other_id=int(other),other_forward_m=float(d[0]*np.cos(e.car.heading)+d[1]*np.sin(e.car.heading)),
                       other_left_m=float(-d[0]*np.sin(e.car.heading)+d[1]*np.cos(e.car.heading)),
                       other_speed_mps=float(n[8]),
                       relative_heading_rad=float(np.arctan2(np.sin(n[5]-e.car.heading),np.cos(n[5]-e.car.heading))))
        acceleration=np.asarray([r['acceleration'] for r in e.records])
        row['mean_abs_jerk_mps3']=float(abs(np.diff(acceleration)).mean()/.1) if len(acceleration)>1 else 0.
        measured_speed=np.r_[float(e.track.speed.iloc[0]),[r['speed'] for r in e.records]]
        actual_acceleration=np.diff(measured_speed)/DT
        actual_jerk=np.diff(actual_acceleration)/DT
        np.testing.assert_allclose(actual_acceleration,acceleration,rtol=1e-6,atol=1e-7)
        commands=np.asarray([r['acceleration_command'] for r in e.records])
        row['mean_abs_command_acc_mps2']=float(abs(commands).mean())
        row['mean_abs_command_jerk_mps3']=float(abs(np.diff(commands)).mean()/DT) if len(commands)>1 else 0.
        row['mean_abs_actual_acc_mps2']=float(abs(actual_acceleration).mean())
        row['mean_abs_actual_jerk_mps3']=float(abs(actual_jerk).mean()) if len(actual_jerk) else 0.
        summaries.append(row)
        frames.extend([dict(vehicle_id=e.vehicle_id,result=e.result,**r,
                           actual_acceleration_mps2=float(actual_acceleration[i]),
                           actual_jerk_mps3=float(actual_jerk[i-1]) if i else 0.) for i,r in enumerate(e.records)])
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(summaries)
    df.to_csv(out/'episodes.csv',index=False)
    pd.DataFrame(frames).to_csv(out/'traces.csv.gz',index=False,compression='gzip')
    metrics=aggregate(df);metrics['mean_abs_jerk_mps3']=float(df.mean_abs_jerk_mps3.mean())
    metrics['mean_abs_actual_acc_mps2']=float(df.mean_abs_actual_acc_mps2.mean())
    metrics['mean_abs_actual_jerk_mps3']=float(df.mean_abs_actual_jerk_mps3.mean())
    save_json(out/'metrics.json',metrics)
    print(metrics,flush=True)
    failures=df[df.result=='collision']
    if len(failures):
        print('collision partner forward:',int((failures.other_forward_m>0).sum()),
              'behind:',int((failures.other_forward_m<=0).sum()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--split',choices=['validation','test','usa_ep0'],default='validation')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();replay(args.checkpoint,args.split,args.output)

