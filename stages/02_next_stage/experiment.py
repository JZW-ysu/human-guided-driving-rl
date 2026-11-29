"""Week 2 reproducible offline-control study. Never overwrites the Stage 1 baseline."""
from pathlib import Path
import argparse, copy, csv, hashlib, json, math, os, random, sys, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'01_offline_baseline'
sys.path.insert(0,str(BASE))
from src.data import Scene, load_arrays
from src.simulator import Bicycle, ReplayEnv
from src.evaluation import aggregate
from src.experiment import load_agent

OUT=HERE/'results/week_2026_11_29'
SPLITS=np.load(BASE/'data/processed/splits.npz')
ACCEL_SCALE=4.0

def save_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def features(s):
    return np.concatenate([s[:,2:],((s[:,3]-s[:,2])/.1)[:,None]],axis=1)

def training_returns(arr, gamma=.99):
    """Finite-record return-to-go; never read held-out trajectories for learning."""
    result=np.zeros_like(arr['reward'])
    episodes=pd.read_csv(BASE/'data/processed/episodes.csv')
    for row in episodes[episodes['split']=='train'].itertuples():
        value=0.
        for i in range(row.end-1,row.start-1,-1):
            value=float(arr['reward'][i,0])+gamma*float(arr['not_done'][i,0])*value
            result[i,0]=value
    return result

class Policy(nn.Module):
    def __init__(self,mean,std,mode):
        super().__init__();self.mode=mode
        self.register_buffer('center',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(std,dtype=torch.float32))
        self.net=nn.Sequential(nn.Linear(48,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU())
        self.mu=nn.Linear(256,1);self.logstd=nn.Linear(256,1)
        nn.init.zeros_(self.mu.weight);nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.logstd.weight);nn.init.constant_(self.logstd.bias,-3.)
    def encode(self,s):
        x=torch.cat([s[:,2:],((s[:,3]-s[:,2])/.1).unsqueeze(1)],1)
        return ((x-self.center)/self.scale).clamp(-10,10)
    def forward(self,s):
        h=self.net(self.encode(s))
        base=2*s[:,3:4]/25-1 if self.mode=='speed' else (s[:,3:4]-s[:,2:3])/(.1*ACCEL_SCALE)
        mu=torch.atanh(base.clamp(-.98,.98))+self.mu(h)
        return mu,self.logstd(h).clamp(-5,1)
    def sample(self,s):
        mu,ls=self(s);u=mu+ls.exp()*torch.randn_like(mu);a=u.tanh()
        lp=(-.5*((u-mu)/ls.exp()).square()-ls-.5*math.log(2*math.pi)-torch.log(1-a.square()+1e-6)).sum(1,keepdim=True)
        return a,lp
    def deterministic(self,s):return self(s)[0].tanh()

class QNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(49,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,1))
    def forward(self,s,a):return self.net(torch.cat([s,a],1))

class Agent:
    def __init__(self,mean,std,mode,algo='bc',device='cuda',calibrate=False):
        self.device=torch.device(device);self.mode=mode;self.algo=algo;self.calibrate=calibrate
        self.actor=Policy(mean,std,mode).to(device)
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=3e-4 if algo=='bc' else 1e-4)
        if algo=='cql':
            self.q1=QNet().to(device);self.q2=QNet().to(device)
            self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
            self.qopt=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=3e-4)
            self.log_alpha=torch.tensor([-2.3],device=device,requires_grad=True)
            self.aopt=torch.optim.Adam([self.log_alpha],lr=1e-4)
    @torch.no_grad()
    def act(self,s):return self.actor.deterministic(torch.as_tensor(s,dtype=torch.float32,device=self.device).reshape(-1,49))
    def update(self,batch,step):
        s,a,ns,r,m=batch[:5]
        returns=batch[5] if len(batch)>5 else None
        pred=self.actor.deterministic(s);bc=F.mse_loss(pred,a)
        if self.algo=='bc':
            self.actor_opt.zero_grad(set_to_none=True);bc.backward();self.actor_opt.step()
            return {'loss':bc.detach(),'bc_mse':bc.detach()}
        x=self.actor.encode(s);nx=self.actor.encode(ns)
        with torch.no_grad():
            na,nlp=self.actor.sample(ns)
            # Explicit deterministic-backup CQL variant, also supported by the reference.
            y=r+.99*m*torch.minimum(self.t1(nx,na),self.t2(nx,na))
        q1,q2=self.q1(x,a),self.q2(x,a)
        td1,td2=F.mse_loss(q1,y),F.mse_loss(q2,y)
        count=5;n=len(s);ss=s.repeat_interleave(count,0);nss=ns.repeat_interleave(count,0)
        xx=x.repeat_interleave(count,0)
        with torch.no_grad():
            ca,clp=self.actor.sample(ss);na,nlp=self.actor.sample(nss)
            ra=torch.rand_like(ca)*2-1
        candidates=torch.cat([ra,ca,na]);states=torch.cat([xx,xx,xx]);corr=torch.cat([torch.full_like(clp,math.log(.5)),clp,nlp])
        def conservative(q,qd):
            raw=q(states,candidates).reshape(3,n,count)
            if self.calibrate:
                if returns is None:raise ValueError('Calibration requires training trajectory returns')
                # Cal-QL: floor only policy proposals, BEFORE importance correction.
                # Uniform proposals remain conservative; no test/validation returns enter training.
                raw=torch.cat([raw[:1],torch.maximum(raw[1:],returns.reshape(1,n,1))],0)
            values=(raw.reshape(-1,1)-corr).reshape(3,n,count).permute(1,0,2).reshape(n,3*count)
            return torch.logsumexp(values,1).mean()-qd.mean()
        c1,c2=conservative(self.q1,q1),conservative(self.q2,q2)
        loss=td1+td2+c1+c2
        self.qopt.zero_grad(set_to_none=True);loss.backward()
        grad=nn.utils.clip_grad_norm_(list(self.q1.parameters())+list(self.q2.parameters()),10.)
        self.qopt.step()
        for q in (self.q1,self.q2):q.requires_grad_(False)
        pa,lp=self.actor.sample(s);qpi=torch.minimum(self.q1(x,pa),self.q2(x,pa))
        # A named CQL+BC variant: retain an explicit supervised anchor after warm-up.
        q_scale=qpi.detach().abs().mean().clamp(min=1.)
        actor_loss=bc if step<=5000 else (self.log_alpha.exp().detach()*lp-qpi/q_scale).mean()+10*bc
        self.actor_opt.zero_grad(set_to_none=True);actor_loss.backward();nn.utils.clip_grad_norm_(self.actor.parameters(),10.);self.actor_opt.step()
        for q in (self.q1,self.q2):q.requires_grad_(True)
        alpha_loss=-(self.log_alpha*(lp-1).detach()).mean()
        self.aopt.zero_grad(set_to_none=True);alpha_loss.backward();self.aopt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(-9,1)
            for t,q in ((self.t1,self.q1),(self.t2,self.q2)):
                for tp,qp in zip(t.parameters(),q.parameters()):tp.lerp_(qp,.005)
        return dict(loss=loss.detach(),bellman=((td1+td2)/2).detach(),conservative=((c1+c2)/2).detach(),q_mean=((q1+q2)/2).mean().detach(),target_mean=y.mean().detach(),actor_loss=actor_loss.detach(),bc_mse=bc.detach(),alpha=self.log_alpha.exp().detach().squeeze(),critic_grad=grad.detach())
    def checkpoint(self,config,step):
        d={'config':config,'step':step,'actor':self.actor.state_dict()}
        if self.algo=='cql':d.update(q1=self.q1.state_dict(),q2=self.q2.state_dict(),target1=self.t1.state_dict(),target2=self.t2.state_dict(),log_alpha=self.log_alpha.detach().cpu())
        return d

def load_new(path,device='cpu'):
    d=torch.load(path,map_location=device,weights_only=False);c=d['config']
    a=Agent(c['state_mean'],c['state_std'],c['action_mode'],c['algorithm'],device)
    a.actor.load_state_dict(d['actor']);return a,d

class CalibratedBicycle(Bicycle):
    def __init__(self,row,mode):super().__init__(row);self.mode=mode
    def step(self,action,waypoint):
        speed=self.speed
        acceleration=float(ACCEL_SCALE*action) if self.mode=='acceleration' else 3*self.lon.step(25*action-speed)
        v=np.asarray(waypoint)-[self.x,self.y];norm=np.linalg.norm(v)
        direction=np.array([math.cos(self.heading),math.sin(self.heading)])
        err=0. if norm<1e-10 else math.acos(float(np.clip(v@direction/norm,-1,1)))
        if direction[0]*v[1]-direction[1]*v[0]<0:err=-err
        steering=math.radians(30*self.lat.step(err));beta=math.atan(.6*math.tan(steering))
        self.x+=speed*math.cos(self.heading+beta)*.1;self.y+=speed*math.sin(self.heading+beta)*.1
        self.heading+=speed/(self.length*.36)*math.sin(beta)*.1
        speed=max(0.,speed+acceleration*.1)
        self.vx=speed*math.cos(self.heading);self.vy=speed*math.sin(self.heading)
        return acceleration,steering

class StudyEnv(ReplayEnv):
    def __init__(self,scene,vehicle,control):
        super().__init__(scene,vehicle);self.control=control
        if control!='legacy':self.car=CalibratedBicycle(self.track.iloc[0],control)
    def step(self,action):
        done=super().step(action)
        if self.control=='acceleration':self.records[-1]['target_speed']=np.nan
        return done

def evaluate(scene,vehicles,agent=None,mode='speed',control='legacy',baseline=None,seed=2026,trace=True):
    seed_all(seed);envs=[StudyEnv(scene,int(v),control) for v in vehicles];active=list(envs)
    while active:
        if baseline:
            acts=[]
            for e in active:
                if baseline=='current_speed':a=e.car.speed/25
                elif baseline=='recorded_speed':a=float(e.track.speed.iloc[e.row+1]/25)
                elif baseline=='recorded_acceleration':a=float((e.track.speed.iloc[e.row+1]-e.track.speed.iloc[e.row])/(.1*ACCEL_SCALE))
                else:raise ValueError(baseline)
                acts.append(a)
        else:
            acts=agent.act(np.stack([e.state() for e in active])).detach().cpu().numpy()[:,0]
            if mode=='speed':acts=(acts+1)/2
        pending=[]
        for e,a in zip(active,acts):
            if not e.step(float(np.clip(a,-1,1))):pending.append(e)
        active=pending
    rows=[];traces=[]
    for e in envs:
        row=e.metrics();acc=np.array([r['acceleration'] for r in e.records]);row['mean_abs_jerk_mps3']=float(np.abs(np.diff(acc)/.1).mean()) if len(acc)>1 else 0.
        row['speed_tracking_mae_mps']=float(np.mean([abs(r['speed']-e.track.speed.iloc[r['step']]) for r in e.records]))
        rows.append(row)
        if trace:traces.extend(dict(vehicle_id=e.vehicle_id,**r) for r in e.records)
    df=pd.DataFrame(rows);metrics=aggregate(df)
    metrics.update(mean_abs_jerk_mps3=float(df.mean_abs_jerk_mps3.mean()),speed_tracking_mae_mps=float(df.speed_tracking_mae_mps.mean()))
    return metrics,df,pd.DataFrame(traces)

def dump_evaluation(folder,result,step,split):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);m,ep,tr=result
    m=dict(m,training_steps=step,split=split)
    ep.to_csv(folder/'episodes.csv',index=False);tr.to_csv(folder/'traces.csv.gz',index=False,compression='gzip')
    save_json(folder/'metrics.json',m);save_json(folder/'complete.json',dict(completed=True,step=step,split=split))
    return m

def train(algo,mode,control,seed,steps=30000,batch=256,device='cuda',eval_every=10000,calibrate=False):
    label=algo+'_cal' if calibrate else algo
    folder=OUT/f'{label}_{mode}_{control}_seed{seed}_s{steps}'
    if (folder/'completion.json').exists():return folder
    if folder.exists():raise FileExistsError(f'Incomplete existing run: {folder}')
    folder.mkdir(parents=True);seed_all(seed);torch.set_num_threads(1)
    arr=load_arrays();idx=SPLITS['train'];f=features(arr['state'][idx]);mean=f.mean(0);std=f.std(0);std[std<.1]=1.
    target=2*arr['action']-1 if mode=='speed' else (25*arr['action']-arr['state'][:,3:4])/(.1*ACCEL_SCALE)
    config=dict(algorithm=algo,method='deterministic residual BC' if algo=='bc' else 'CQL+BC anchor with deterministic backup',seed=seed,steps=steps,batch_size=batch,device=device,threads=1,action_mode=mode,control=control,state_mean=mean.tolist(),state_std=std.tolist(),state_features=48,state_normalization='train only',state_drop=[0,1],hidden_width=256,hidden_layers=2,acceleration_scale=ACCEL_SCALE,warmup_steps=5000 if algo=='cql' else 0,actor_bc_weight=10 if algo=='cql' else 1,gamma=.99,polyak=.005,cql_samples_per_source=5,training_reward='unchanged 0.5 * recorded normalized speed',seed_split=42,test_used_for_selection=False,checkpoint_policy='validation success then fewer collisions then lower ADE',source_baseline='fd0edef',torch=torch.__version__)
    config['calibration']=calibrate
    config.update(actor_lr=3e-4 if algo=='bc' else 1e-4,critic_lr=3e-4,alpha_lr=1e-4,
                  target_entropy=-1,gradient_clip=10.,conservative_weight=1.,input_clip=10.,
                  evaluation_policy='deterministic actor mean',protocol='python-replay-control-study-2026-11-29',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if calibrate:config['method']='Cal-QL-inspired CQL+BC, training-trajectory return calibration'
    config['calibration_reference']='https://arxiv.org/abs/2303.05479' if calibrate else None
    save_json(folder/'config.json',config);agent=Agent(mean,std,mode,algo,device,calibrate)
    arrays=(arr['state'],target,arr['next_state'],arr['reward'],arr['not_done'])
    if calibrate:arrays=arrays+(training_returns(arr),)
    data=tuple(torch.tensor(v[idx],device=device) for v in arrays)
    scene=Scene();start=time.monotonic();running={};best=None
    def log(path,row):
        exists=path.exists()
        with path.open('a',newline='',encoding='utf-8') as h:
            w=csv.DictWriter(h,fieldnames=list(row))
            if not exists:w.writeheader()
            w.writerow(row)
    for step in range(1,steps+1):
        ix=torch.randint(len(idx),(batch,),device=device);stats=agent.update(tuple(t[ix] for t in data),step)
        for k,v in stats.items():running[k]=running.get(k,0)+v
        if step%500==0 or step==steps:
            row={k:float((v/(500 if step%500==0 else step%500)).cpu()) for k,v in running.items()};running={}
            if not all(np.isfinite(v) for v in row.values()):raise FloatingPointError(row)
            log(folder/'training.csv',dict(step=step,elapsed_seconds=time.monotonic()-start,**row))
            save_json(folder/'monitor.json',dict(phase='training',step=step,total_steps=steps))
            print(f'{folder.name} {step}/{steps} {time.monotonic()-start:.1f}s loss={row["loss"]:.5g}',flush=True)
        if step%eval_every==0 or step==steps:
            cp=agent.checkpoint(config,step);torch.save(cp,folder/'checkpoint.pt')
            val_idx=SPLITS['validation']
            with torch.no_grad():pred=np.concatenate([agent.act(arr['state'][b]).cpu().numpy() for b in np.array_split(val_idx,16)])[:,0]
            vmae=float(np.abs(pred-target[val_idx,0]).mean())
            physical=vmae*(12.5 if mode=='speed' else ACCEL_SCALE*.1)
            log(folder/'validation.csv',dict(step=step,action_mae=vmae,target_speed_mae_mps=physical))
            cpu_agent,_=load_new(folder/'checkpoint.pt','cpu')
            ev=evaluate(scene,SPLITS['validation_vehicles'],cpu_agent,mode,control)
            m=dump_evaluation(folder/'evaluations'/f'step_{step:09d}_validation',ev,step,'validation')
            score=(m['success_rate'],-m['collision_rate'],-m['mean_ade_m'])
            if best is None or score>best:
                best=score;torch.save(cp,folder/'best.pt');save_json(folder/'selection.json',dict(step=step,metrics=m,validation_only=True))
            print('VALIDATION',folder.name,step,m['success_count'],m['collision_count'],m['timeout_count'],flush=True)
    save_json(folder/'completion.json',dict(completed=True,steps=steps,elapsed_seconds=time.monotonic()-start))
    save_json(folder/'monitor.json',dict(phase='completed',step=steps,total_steps=steps))
    return folder

def controls():
    torch.set_num_threads(1);scene=Scene();rows=[]
    for baseline,control in [('current_speed','legacy'),('recorded_speed','legacy'),('recorded_speed','speed'),('recorded_acceleration','acceleration')]:
        m,ep,tr=evaluate(scene,SPLITS['validation_vehicles'],control=control,baseline=baseline)
        name=baseline+'_'+control;dump_evaluation(OUT/'controls'/name,(m,ep,tr),0,'validation');rows.append(dict(name=name,**m));print(name,m,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'controls/summary.csv',index=False)

def audit():
    arr=load_arrays();rows=[]
    for split in ('train','validation','test'):
        ix=SPLITS[split];s=arr['state'][ix];a=(25*arr['action'][ix,0]-s[:,3])/.1
        gaps=[]
        for j in range(5):
            n=s[:,8+7*j:15+7*j];valid=(s[:,44+j]>.5)&(np.abs(n[:,2])<(s[:,7]+n[:,1])/2)&(n[:,3]>0)
            gaps.extend((n[valid,3]-(n[valid,0]+s[valid,6])/2).tolist())
        rows.append(dict(split=split,rows=len(ix),acceleration_quantiles=np.percentile(a,[0,1,50,99,100]).tolist(),acceleration_clipped_fraction=float((abs(a)>ACCEL_SCALE).mean()),nonzero_position_error_rows=int((abs(s[:,:2]).max(1)>1e-8).sum()),negative_rewards=int((arr['reward'][ix]<0).sum()),positive_speed_gate_fraction=float(((s[:,3]>=15)&(a>0)).mean()),forward_lane_neighbor_observations=len(gaps),gap_below_2m_observations=int((np.array(gaps)<2).sum())))
    save_json(OUT/'data_audit.json',dict(splits=rows,feature_design='drop zero reference-position errors; append previous acceleration; normalize on training split only',reward_proposal={'progress':'bounded route progress or speed','safety':'geometry collision plus validated proximity/TTC risk','comfort':'acceleration and jerk penalties','terminal':'distinguish physical termination from recording truncation'},reward_changed_in_this_study=False,reason='Keep the existing reward fixed to separate interface/stability changes; no synthetic collision labels introduced.'))

def final_test():
    scene=Scene();torch.set_num_threads(1);rows=[];arr=load_arrays();ix=SPLITS['test']
    for folder in sorted(OUT.glob('*_seed*')):
        if not (folder/'completion.json').exists():continue
        path=folder/'best.pt';agent,cp=load_new(path)
        config=cp['config'];started=time.monotonic()
        m,ep,tr=evaluate(scene,SPLITS['test_vehicles'],agent,config['action_mode'],config['control'])
        mode=config['action_mode']
        target=2*arr['action'][ix,0]-1 if mode=='speed' else (25*arr['action'][ix,0]-arr['state'][ix,3])/(.1*ACCEL_SCALE)
        pred=np.concatenate([agent.act(arr['state'][b]).cpu().numpy() for b in np.array_split(ix,16)])[:,0]
        m['open_loop_action_mae']=float(np.abs(pred-target).mean())
        m['open_loop_next_speed_mae_mps']=m['open_loop_action_mae']*(12.5 if mode=='speed' else .1*ACCEL_SCALE)
        m['evaluation_seconds']=time.monotonic()-started
        m['checkpoint_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        m=dump_evaluation(folder/'evaluations'/f'step_{cp["step"]:09d}_test',(m,ep,tr),cp['step'],'test')
        rows.append(dict(run=folder.name,selected_step=cp['step'],budget=config['steps'],**m));print('TEST',folder.name,m['success_count'],m['collision_count'],m['timeout_count'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'test_summary.csv',index=False)
    # Deployable non-learning reference under the same test vehicles and physics.
    result=evaluate(scene,SPLITS['test_vehicles'],control='speed',baseline='current_speed')
    dump_evaluation(OUT/'controls/current_speed_speed_test',result,0,'test')

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['audit','controls','train','test']);p.add_argument('--algo',choices=['bc','cql'],default='bc');p.add_argument('--mode',choices=['speed','acceleration'],default='speed');p.add_argument('--control',choices=['legacy','speed','acceleration'],default='legacy');p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=30000);p.add_argument('--eval-every',type=int,default=10000);p.add_argument('--calibrate',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.command=='audit':audit()
    elif a.command=='controls':controls()
    elif a.command=='test':final_test()
    else:train(a.algo,a.mode,a.control,a.seed,a.steps,eval_every=a.eval_every,calibrate=a.calibrate)

if __name__=='__main__':main()
