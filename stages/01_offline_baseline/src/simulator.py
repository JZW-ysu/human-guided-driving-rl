"""Pure Python/NumPy trajectory-replay evaluation, without Lanelet2 or Docker.

This is an explicit evaluation adaptation, NOT a byte-identical I-Sim port.
Retained: 0.1 s steps, author's bicycle/PID dynamics, 25 m/s action scale,
recorded nonreactive traffic, known ground-truth route, and terminal rewards.
Adapted: robust arc-length route sampling, SAT rectangle collision detection
against all present vehicles, collision/success checks before time limit.
No lane topology or off-road test; see report and README for implications.
"""
from collections import deque
import math
import numpy as np


def rectangle_corners(x,y,heading,length,width):
    c,s=math.cos(heading),math.sin(heading)
    rotation=np.array([[c,-s],[s,c]])
    corners=np.array([[length/2,width/2],[length/2,-width/2],[-length/2,-width/2],[-length/2,width/2]])
    return corners@rotation.T+[x,y]


def rectangles_intersect(a,b):
    """Separating-axis theorem also detects crossing rectangles with no inside corner."""
    for poly in (a,b):
        for edge in (poly[1]-poly[0],poly[2]-poly[1]):
            axis=np.array([-edge[1],edge[0]])
            pa,pb=a@axis,b@axis
            if pa.max()<pb.min()-1e-10 or pb.max()<pa.min()-1e-10:
                return False
    return True


class PID:
    def __init__(self,kp,kd,ki):
        self.kp,self.kd,self.ki=kp,kd,ki
        self.errors=deque(maxlen=10)
    def step(self,error):
        self.errors.append(float(error))
        derivative=(self.errors[-1]-self.errors[-2])/.1 if len(self.errors)>1 else 0.
        integral=sum(self.errors)*.1 if len(self.errors)>1 else 0.
        return float(np.clip(self.kp*error+self.kd*derivative+self.ki*integral,-1,1))


class Bicycle:
    def __init__(self,row):
        self.x,self.y,self.heading=float(row.x),float(row.y),float(row.psi_rad)
        self.vx,self.vy=float(row.vx),float(row.vy)
        self.length,self.width=float(row.length),float(row.width)
        self.lon,self.lat=PID(1.,0.,.05),PID(1.4,.05,.25)
    @property
    def speed(self): return math.hypot(self.vx,self.vy)
    def step(self,action,waypoint):
        speed=self.speed
        if action == -1.:
            acceleration,steering=-10000.,0.
        else:
            acceleration=3*self.lon.step(25*action-speed)
            vector=np.asarray(waypoint)-[self.x,self.y]
            norm=np.linalg.norm(vector)
            if norm<1e-10:
                error=0.
            else:
                direction=np.array([math.cos(self.heading),math.sin(self.heading)])
                error=math.acos(float(np.clip(vector@direction/norm,-1,1)))
                if direction[0]*vector[1]-direction[1]*vector[0]<0: error=-error
            steering=math.radians(30*self.lat.step(error))
        rear_length=self.length*.6*.6
        beta=math.atan(.6*math.tan(steering))
        self.x+=speed*math.cos(self.heading+beta)*.1
        self.y+=speed*math.sin(self.heading+beta)*.1
        self.heading+=speed/rear_length*math.sin(beta)*.1
        # Preserve the unusual upstream acceleration gate exactly.
        if not (acceleration>0 and speed>=15):
            new_speed=max(0.,speed+acceleration*.1)
            self.vx=new_speed*math.cos(self.heading)
            self.vy=new_speed*math.sin(self.heading)
        return acceleration,steering


class ReplayEnv:
    def __init__(self,scene,vehicle_id):
        self.scene,self.vehicle_id=scene,int(vehicle_id)
        self.track=scene.tracks[self.vehicle_id]
        self.xy=self.track[['x','y']].to_numpy()
        self.times=self.track.timestamp_ms.to_numpy()
        self.row=0
        self.car=Bicycle(self.track.iloc[0])
        self.old_speed=self.car.speed
        # Use a continuous arc-length route instead of requiring Lanelet2.
        lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.xy,axis=0),axis=1))]
        keep=np.r_[True,np.diff(lengths)>1e-10]
        self.total_length=float(lengths[-1])
        route_dist=np.r_[np.arange(0,self.total_length,2.),self.total_length]
        self.route=np.column_stack([np.interp(route_dist,lengths[keep],self.xy[keep,i]) for i in (0,1)])
        self.route_dist=route_dist
        self.last_route_index=0
        self.return_sum=0.
        self.records=[]
        self.result='running'
        self.initial_collision=self.collision()[0]

    def state(self):
        c=self.car
        return self.scene.encode(self.vehicle_id,self.times[self.row],c.x,c.y,c.heading,
            c.speed,self.old_speed,c.length,c.width,reference_xy=self.xy[self.row])

    def waypoint(self):
        c=self.car
        # Monotonic progress and ~4 m lookahead; no future speed is supplied to policy.
        start=max(0,self.last_route_index-1)
        nearest=start+int(np.argmin(np.sum((self.route[start:]-[c.x,c.y])**2,axis=1)))
        self.last_route_index=max(self.last_route_index,nearest)
        return self.route[min(nearest+2,len(self.route)-1)]

    def collision(self):
        c=self.car
        frame=self.scene.frames[int(self.times[self.row])]
        center=np.array([c.x,c.y])
        radius=.5*math.hypot(c.length,c.width)
        # Broad phase covers all cars, including any behind the observation range.
        distances=np.linalg.norm(frame[:,1:3]-center,axis=1)
        candidates=frame[(frame[:,0]!=self.vehicle_id)&(distances<=radius+.5*np.hypot(frame[:,6],frame[:,7]))]
        ego=rectangle_corners(c.x,c.y,c.heading,c.length,c.width)
        for other in candidates:
            if rectangles_intersect(ego,rectangle_corners(other[1],other[2],other[5],other[6],other[7])):
                return True,int(other[0])
        return False,None

    def step(self,action):
        if self.result!='running': raise RuntimeError('Episode is already finished')
        action=float(action)
        if not np.isfinite(action) or not -1.00001<=action<=1.00001:
            raise ValueError(f'Invalid action {action}')
        self.old_speed=self.car.speed
        acceleration_command,steer=self.car.step(action,self.waypoint())
        self.row+=1
        c=self.car
        # The upstream speed gate and hard stop make the PID command differ
        # from the actual change in speed. Report physical acceleration.
        acceleration=(c.speed-self.old_speed)/.1
        collision,other_id=self.collision()
        goal_dist=float(np.linalg.norm(self.xy[-1]-[c.x,c.y]))
        if collision:
            self.result='collision'
        elif goal_dist<2.:
            self.result='success'
        elif self.row==len(self.track)-1:
            self.result='time_exceed'
        terminal={'collision':-100.,'success':50.,'time_exceed':0.,'running':0.}[self.result]
        speed_reward=.5*(c.speed/25 if c.speed<=25 else 1-(c.speed-25)/25)
        reward=speed_reward+terminal
        self.return_sum+=reward
        error=float(np.linalg.norm(self.xy[self.row]-[c.x,c.y]))
        route_error=float(np.min(np.linalg.norm(self.route-[c.x,c.y],axis=1)))
        self.records.append(dict(step=self.row,time_ms=int(self.times[self.row]),x=c.x,y=c.y,
            heading=c.heading,speed=c.speed,action=action,target_speed=25*action,
            acceleration=acceleration,acceleration_command=acceleration_command,
            steering_rad=steer,reward=reward,displacement_error=error,
            route_error=route_error,reference_x=float(self.xy[self.row,0]),reference_y=float(self.xy[self.row,1])))
        return self.result!='running'

    def metrics(self):
        rec=self.records
        return dict(vehicle_id=self.vehicle_id,result=self.result,steps=self.row,
            horizon_steps=len(self.track)-1,return_sum=self.return_sum,
            mean_speed_mps=float(np.mean([r['speed'] for r in rec])),
            ade_m=float(np.mean([r['displacement_error'] for r in rec])),fde_m=rec[-1]['displacement_error'],
            mean_abs_acc_mps2=float(np.mean([abs(r['acceleration']) for r in rec])),
            max_route_distance_m=max(r['route_error'] for r in rec),initial_collision=self.initial_collision)


def simulation_checks(scene):
    from .data import ROOT,write_json
    a=rectangle_corners(0,0,0,4,2)
    assert rectangles_intersect(a,rectangle_corners(1,0,0,4,2))
    assert not rectangles_intersect(a,rectangle_corners(10,0,.7,4,2))
    # Crossing long thin rectangles, an important failure mode of corner-only tests.
    assert rectangles_intersect(rectangle_corners(0,0,0,10,1),rectangle_corners(0,0,np.pi/2,10,1))
    vehicle=scene.tracks[1].iloc[0].copy()
    vehicle['psi_rad']=0.;vehicle['vx']=10.;vehicle['vy']=0.
    car=Bicycle(vehicle)
    x,y=car.x,car.y
    car.step(.4,[x+10,y])
    assert abs(car.x-x-1)<1e-10 and abs(car.y-y)<1e-10 and abs(car.speed-10)<1e-10
    e1,e2=ReplayEnv(scene,1),ReplayEnv(scene,1)
    for _ in range(10):
        d1=e1.step(.3);d2=e2.step(.3)
        assert np.array_equal(e1.state(),e2.state())
        if d1 or d2: break
    result=dict(rectangle_geometry=True,straight_line_kinematics=True,repeatable_rollout=True,
                collision_priority='collision then success then time limit',lanelet_equivalence_claimed=False)
    write_json(ROOT/'results/simulator_checks.json',result)
    return result
