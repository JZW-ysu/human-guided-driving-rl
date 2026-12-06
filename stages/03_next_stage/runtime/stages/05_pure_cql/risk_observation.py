"""Risk reward from current observed rectangles and relative velocities only."""
import numpy as np

def risk_features(obs):
    o=np.asarray(obs)
    if o.ndim==1:o=o[None]
    if len(o)>32768:
        parts=[risk_features(o[start:start+32768]) for start in range(0,len(o),32768)]
        return {key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    o=np.asarray(o,dtype=np.float64)
    dim=o.shape[1]
    count=10 if dim in (94,98,114,134) else 5
    features=11 if dim==114 else 9
    n=o[:,4:4+count*features].reshape(-1,count,features)
    valid=n[:,:,-1]>.5
    left,front=n[:,:,2]*30,n[:,:,3]*30
    c,s=n[:,:,6],n[:,:,7]
    el,ew=o[:,2:3]*2.5,o[:,3:4]
    ol,ow=n[:,:,0]*2.5,n[:,:,1]
    distance=np.stack([front,left,front*c+left*s,-front*s+left*c],-1)
    radius=np.stack([el+ol*abs(c)+ow*abs(s),ew+ol*abs(s)+ow*abs(c),
                     ol+el*abs(c)+ew*abs(s),ow+el*abs(s)+ew*abs(c)],-1)
    rx,ry=n[:,:,4]*20,n[:,:,5]*20
    velocity=np.stack([rx,ry,rx*c+ry*s,-rx*s+ry*c],-1)
    moving=abs(velocity)>1e-8
    safe_v=np.where(moving,velocity,1.)
    t1=(-radius-distance)/safe_v;t2=(radius-distance)/safe_v
    separated=abs(distance)>radius+1e-9
    enter=np.where(moving,np.minimum(t1,t2),np.where(separated,np.inf,-np.inf))
    leave=np.where(moving,np.maximum(t1,t2),np.where(separated,-np.inf,np.inf))
    start=np.maximum(enter.max(-1),0.)
    end=leave.min(-1)
    ttc=np.where(valid&(end>=start),start,np.inf)
    minimum=ttc.min(1)
    risk=np.square(np.clip(1-minimum/4,0,1))
    corridor=valid&(front>0)&(c>.9)&(abs(left)<radius[:,:,1])
    gap=np.maximum(front-radius[:,:,0],0.)
    headway=gap/np.maximum(o[:,0:1]*20,.1)
    headway_risk=np.where(corridor,np.square(np.clip(1-headway/1.5,0,1)),0).max(1)
    behind=valid&(front<0)&(c>.9)&(abs(left)<radius[:,:,1])
    rear_gap=np.maximum(-front-radius[:,:,0],0.)
    following_speed=np.maximum(rx+o[:,0:1]*20,.1)
    rear_headway=rear_gap/following_speed
    rear_risk=np.where(behind,np.square(np.clip(1-rear_headway/1.5,0,1)),0).max(1)
    return dict(ttc_seconds=minimum,ttc_risk=risk,headway_risk=headway_risk,rear_headway_risk=rear_risk)

