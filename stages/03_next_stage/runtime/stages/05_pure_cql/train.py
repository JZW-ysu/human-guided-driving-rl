"""Continuous CQL from fixed transitions, with supervised warm start and neural actors."""
import argparse
import copy
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from setup_data import HERE, LIMIT, OBS_DIM, SCHEMA, evaluate, save_json, split_indices


def rank(m):
    violation=max(0,m['collision_rate']-.10)/.10+max(0,m['timeout_rate']-.20)/.20+max(0,.80-m['success_rate'])/.80
    feasible=m['collision_rate']<.10 and m['timeout_rate']<.20 and m['success_rate']>.80
    return (int(feasible),-violation,m['success_count'],-m['collision_count'],-m['mean_abs_jerk_mps3'])


class Encoder(nn.Module):
    def __init__(self,center,scale,width,entity=False,attention=False):
        super().__init__()
        self.entity=entity
        self.attention=attention
        self.neighbors=10 if len(center) in (94,98,114,134) else 5
        self.neighbor_features=11 if len(center)==114 else 9
        self.traffic_dim=4+self.neighbor_features*self.neighbors
        self.pose_dim=4 if len(center)==98 else 0
        self.map_count=(len(center)-self.traffic_dim-self.pose_dim)//2
        self.register_buffer('center',torch.as_tensor(center,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
        if attention:
            token_width=width//2
            self.ego_token=nn.Linear(4+self.pose_dim,token_width)
            self.agent_token=nn.Linear(self.neighbor_features,token_width)
            if self.map_count:self.map_token=nn.Linear(2,token_width)
            self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(token_width,2,token_width*2,dropout=0.,batch_first=True,norm_first=True) for _ in range(2)])
            self.final_norm=nn.LayerNorm(token_width)
            inputs=token_width
        elif entity:
            self.neighbor=nn.Sequential(nn.Linear(4+self.neighbor_features,width//2),nn.SiLU(),nn.Linear(width//2,width//2),nn.SiLU())
            inputs=4+width//2+self.pose_dim
            if self.map_count:
                self.map_encoder=nn.Sequential(nn.Linear(2,width//2),nn.SiLU(),nn.Linear(width//2,width//2),nn.SiLU())
                inputs+=width//2
        else:
            inputs=len(center)
        self.body=nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())

    def forward(self,o):
        x=((o-self.center)/self.scale).clamp(-10,10)
        if self.attention:
            n=o[:,4:self.traffic_dim].reshape(-1,self.neighbors,self.neighbor_features)
            ego=torch.cat((x[:,:4],x[:,-self.pose_dim:]),-1) if self.pose_dim else x[:,:4]
            tokens=[self.ego_token(ego)[:,None],self.agent_token(n)]
            masks=[torch.zeros((len(o),1),device=o.device,dtype=torch.bool),n[:,:,-1]<.5]
            if self.map_count:
                tokens.append(self.map_token(o[:,self.traffic_dim:].reshape(-1,self.map_count,2)))
                masks.append(torch.zeros((len(o),self.map_count),device=o.device,dtype=torch.bool))
            sequence=torch.cat(tokens,1)
            mask=torch.cat(masks,1)
            for block in self.blocks:sequence=block(sequence,src_key_padding_mask=mask)
            x=self.final_norm(sequence[:,0])
        elif self.entity:
            n=o[:,4:self.traffic_dim].reshape(-1,self.neighbors,self.neighbor_features)
            ego=x[:,:4,None].transpose(1,2).expand(-1,self.neighbors,-1)
            f=self.neighbor(torch.cat((ego,n),dim=-1))
            f=f.masked_fill(n[:,:,-1:]<.5,-1e4).max(1).values
            f=torch.where((n[:,:,-1].sum(1)>0)[:,None],f,torch.zeros_like(f))
            x=torch.cat((x[:,:4],f),dim=-1)
            if self.pose_dim:x=torch.cat((x,o[:,-self.pose_dim:]),-1)
            if self.map_count:
                mapped=self.map_encoder(o[:,self.traffic_dim:].reshape(-1,self.map_count,2)).max(1).values
                x=torch.cat((x,mapped),dim=-1)
        return self.body(x)


class Actor(nn.Module):
    def __init__(self,center,scale,width=128,entity=False,mask_acc=False,attention=False):
        super().__init__()
        self.mask_acc=mask_acc
        self.encoder=Encoder(center,scale,width,entity,attention)
        self.mu=nn.Linear(width,1)
        self.logstd=nn.Linear(width,1)
        nn.init.uniform_(self.mu.weight,-.01,.01)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.logstd.weight)
        nn.init.constant_(self.logstd.bias,-3.)

    def distribution(self,o):
        if self.mask_acc:
            o=o.clone()
            o[:,1]=0
        h=self.encoder(o)
        return self.mu(h),self.logstd(h).clamp(-6,0)

    def forward(self,o):
        if self.mask_acc:
            o=o.clone()
            o[:,1]=0
        return self.mu(self.encoder(o)).tanh()

    def sample(self,o,count=1):
        mu,ls=self.distribution(o)
        mu,ls=mu[:,None],ls[:,None]
        e=torch.randn(len(o),count,1,device=o.device)
        z=mu+ls.exp()*e
        lp=-.5*(e.square()+math.log(2*math.pi))-ls-2*(math.log(2)-z-F.softplus(-2*z))
        return z.tanh(),lp

    def log_prob(self,o,a):
        mu,ls=self.distribution(o)
        z=torch.atanh(a.clamp(-.999999,.999999))
        return -.5*(((z-mu)/ls.exp()).square()+math.log(2*math.pi))-ls-2*(math.log(2)-z-F.softplus(-2*z))

    @torch.no_grad()
    def command(self,o):
        return LIMIT*self(torch.as_tensor(o,dtype=torch.float32)).squeeze(-1).numpy()


class Critic(nn.Module):
    def __init__(self,center,scale,width=128,entity=False,attention=False,mask_acc=False):
        super().__init__()
        self.mask_acc=mask_acc
        self.encoder=Encoder(center,scale,width,entity,attention)
        self.output=nn.Sequential(nn.Linear(width+1,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,o,a):
        if self.mask_acc:
            o=o.clone();o[:,1]=0
        h=self.encoder(o)
        if a.ndim==3:
            h=h[:,None].expand(-1,a.size(1),-1)
        return self.output(torch.cat((h,a),dim=-1))


def load_data(path,args=None):
    with np.load(path) as z:
        if 'purpose' in z and str(z['purpose'])=='supervised_recovery_labels_only':
            raise ValueError('Supervised recovery labels are not RL transitions')
        if str(z['schema']) not in (SCHEMA,'ego4_neighbor5x9_localmap20_v1','ego4_neighbor10x9_real_v1','ego4_neighbor10x9_localmap20_v1','ego4_neighbor10x11_motion_v1','ego4_neighbor10x9_localization4_v1','ego4_yaw_neighbor10x9_real_v1'):
            raise ValueError('Schema or data partition mismatch')
        from partition_validation import validate_partition
        validate_partition(z)
        cols=[z['obs'],z['next_obs'],z['action'][:,None]/LIMIT,z['reward'][:,None],z['terminated'][:,None]]
        if args is not None:
            terms=z['terms'].copy()
            speed_target=getattr(args,'speed_target',18.)
            if speed_target<=0:raise ValueError('Speed reward target must be positive')
            if speed_target!=18.:
                v=z['next_obs'][:,0]*20
                terms[:,0]=.20*(np.minimum(v,speed_target)-np.maximum(v-speed_target,0))/speed_target
            if getattr(args,'risk_scope','legacy')=='observed':
                from risk_observation import risk_features
                risk=risk_features(z['next_obs'])
                terms[:,1]=-.8*risk['ttc_risk']
                terms[:,2]=-.3*risk['headway_risk']
                if getattr(args,'headway_mode','front')=='both':
                    terms[:,2]=-.3*np.maximum(risk['headway_risk'],risk['rear_headway_risk'])
            factors=np.asarray([args.speed_factor,args.risk_factor,args.risk_factor,
                                args.comfort_factor,args.comfort_factor*getattr(args,'jerk_factor',1.),args.collision_factor])
            cols[3]=(terms*factors).sum(1)[:,None]
            if getattr(args,'reward_mode','weighted')=='nonnegative':
                t=terms
                # Project-specific physical reward, inspired by HighwayEnv's
                # nonnegative living rewards. No clock, route progress or goal.
                score=.4*np.clip(t[:,0]/.2,0,1)+.5*t[:,1]+.5*t[:,2]+.5*t[:,3]+.4*getattr(args,'jerk_factor',1.)*t[:,4]
                cols[3]=(np.clip((score+.58)/.98,0,1)*(1-z['terminated']))[:,None]
    if any(not np.isfinite(c).all() for c in cols) or abs(cols[2]).max()>1.00001:
        raise ValueError('Invalid transition')
    return [torch.from_numpy(c.astype(np.float32)) for c in cols]


def fit(args):
    resumed=None
    if args.resume:
        resumed=torch.load(args.output/'last.pt',weights_only=True,map_location='cpu')
        for key,value in resumed['config'].items():
            if hasattr(args,key) and key!='resume':
                if key in ('output','data','init_actor','recovery_data','human_data') and value is not None:value=Path(value)
                setattr(args,key,value)
    if args.freeze_warmup_actor and (args.algo!='cql' or not args.init_actor):
        raise ValueError('Frozen Actor warmup requires CQL and a pretrained neural Actor')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data=load_data(args.data,args)
    with np.load(args.data) as pack:dataset_schema=str(pack['schema'])
    yaw_obs=dataset_schema=='ego4_yaw_neighbor10x9_real_v1'
    if yaw_obs and (args.mask_acc or args.mask_critic_acc or args.jerk_factor):
        raise ValueError('Yaw schema requires unmasked yaw input and zero jerk reward because previous acceleration is absent')
    dim=data[0].shape[1]
    map_obs=dim in (89,134)
    wide_obs=dim in (94,98,114,134)
    pose_obs=dim==98
    motion_obs=dim==114
    human_file='human_motion.npz' if motion_obs else ('human_widemap.npz' if wide_obs and map_obs else ('human_wide.npz' if wide_obs else ('human_map.npz' if map_obs else 'human.npz')))
    if pose_obs:human_file='human_pose.npz'
    if yaw_obs:human_file='human_yaw.npz'
    human_path=args.human_data or HERE/'data'/human_file
    human=data if human_path.resolve()==args.data.resolve() else load_data(human_path,args)
    with np.load(human_path) as hpack:
        if str(hpack['schema'])!=dataset_schema or np.any(hpack['source']!=0):
            raise ValueError('Human supervision must contain real training records with matching observation schema')
    recovery=None
    if args.recovery_data:
        with np.load(args.recovery_data) as z:
            if str(z['purpose'])!='supervised_recovery_labels_only' or str(z['schema'])!=dataset_schema:
                raise ValueError('Recovery data must be separate supervised labels with matching schema')
            if not np.isin(z['vehicle'],split_indices('train',True)).all():
                raise ValueError('Recovery data leaks heldout ego vehicles')
            recovery=[torch.tensor(z['obs'],dtype=torch.float32),torch.tensor(z['action'][:,None]/LIMIT,dtype=torch.float32)]
            if any(not torch.isfinite(c).all() for c in recovery) or recovery[1].abs().max()>1.00001:
                raise ValueError('Invalid recovery supervision')
    action_bins=torch.linspace(-1,1,11)
    bin_index=torch.bucketize(human[2].flatten(),action_bins[1:-1])
    counts=torch.bincount(bin_index,minlength=10).float()
    bin_weights=(counts[counts>0].mean()/counts.clamp_min(1)).sqrt().clamp(.2,5.)
    def supervised(obs,actions,nll=False):
        loss=-actor.log_prob(obs,actions).flatten() if nll else (actor(obs)-actions).square().flatten()
        if args.bc_balanced:
            w=bin_weights[torch.bucketize(actions.flatten(),action_bins[1:-1])]
            return (loss*w).sum()/w.sum()
        return loss.mean()
    center=data[0].mean(0)
    scale=data[0].std(0).clamp_min(.05)
    actor=Actor(center,scale,args.width,args.entity,args.mask_acc,args.attention)
    q=nn.ModuleList([Critic(center,scale,args.width,args.entity,args.attention,args.mask_critic_acc) for _ in range(2)])
    if args.init_actor:
        previous=torch.load(args.init_actor,weights_only=True,map_location='cpu')
        if bool(previous['config'].get('yaw_obs',False))!=yaw_obs:
            raise ValueError('Initial Actor observation semantics must match yaw schema')
        actor.load_state_dict(previous['actor'])
        for net in q:net.encoder.load_state_dict(actor.encoder.state_dict())
    target=copy.deepcopy(q).requires_grad_(False)
    reference_actor=None
    if args.anchor_reference=='initial':
        if not args.init_actor or args.algo!='cql':raise ValueError('Initial-policy anchoring requires a pretrained neural Actor and CQL')
        reference_actor=copy.deepcopy(actor).eval().requires_grad_(False)
    opt_a=torch.optim.Adam(actor.parameters(),lr=args.lr)
    opt_q=torch.optim.Adam(q.parameters(),lr=args.lr)
    args.output.mkdir(parents=True,exist_ok=bool(resumed))
    snapshot=f'resume_snapshot_{resumed["step"]}.py' if resumed else 'trainer_snapshot.py'
    shutil.copy2(__file__,args.output/snapshot)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    cfg['dataset_sha256']=hashlib.sha256(args.data.read_bytes()).hexdigest()
    cfg['human_data_file']=str(human_path)
    cfg['human_data_sha256']=hashlib.sha256(human_path.read_bytes()).hexdigest()
    if args.init_actor:cfg['initial_actor_sha256']=hashlib.sha256(args.init_actor.read_bytes()).hexdigest()
    if args.recovery_data:cfg['recovery_data_sha256']=hashlib.sha256(args.recovery_data.read_bytes()).hexdigest()
    cfg['map_obs']=map_obs
    cfg['wide_obs']=wide_obs
    cfg['motion_obs']=motion_obs
    cfg['pose_obs']=pose_obs
    cfg['yaw_obs']=yaw_obs
    cfg['observation_dim']=data[0].shape[1]
    cfg['observation_schema']=dataset_schema
    cfg['bc_action_bin_edges']=action_bins.tolist()
    cfg['bc_action_bin_weights']=bin_weights.tolist() if args.bc_balanced else None
    if not resumed:save_json(args.output/'config.json',cfg)
    trace=[]
    history={}
    best=None
    started=time.time()
    first_step=1
    if resumed:
        if cfg['dataset_sha256']!=resumed['config']['dataset_sha256']:
            raise ValueError('Cannot resume with changed offline data')
        if cfg.get('recovery_data_sha256')!=resumed['config'].get('recovery_data_sha256'):
            raise ValueError('Cannot resume with changed recovery supervision')
        if cfg.get('initial_actor_sha256')!=resumed['config'].get('initial_actor_sha256'):
            raise ValueError('Cannot resume with changed pretrained policy')
        if 'human_data_sha256' in resumed['config'] and cfg['human_data_sha256']!=resumed['config']['human_data_sha256']:
            raise ValueError('Cannot resume with changed real supervision data')
        actor.load_state_dict(resumed['actor']);q.load_state_dict(resumed['critics'])
        target.load_state_dict(resumed['target'])
        opt_a.load_state_dict(resumed['actor_optimizer']);opt_q.load_state_dict(resumed['critic_optimizer'])
        torch.set_rng_state(resumed['rng_state'])
        first_step=resumed['step']+1
        trace=json.loads((args.output/'trace.json').read_text())
        trace=[row for row in trace if row['step']<first_step]
        history=json.loads((args.output/'validation.json').read_text())
        history={k:v for k,v in history.items() if int(k)<first_step}
        if (args.output/'best.json').exists():best=rank(json.loads((args.output/'best.json').read_text())['metrics'])
        started-=trace[-1]['elapsed'] if trace else 0
        cfg=resumed['config']
        events_path=args.output/'resume_events.json'
        events=json.loads(events_path.read_text()) if events_path.exists() else []
        events.append(dict(checkpoint_step=resumed['step'],resume_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),trainer_snapshot=snapshot))
        save_json(events_path,events)
        print(args.output.name,'resuming from',resumed['step'],flush=True)
    for step in range(first_step,args.steps+1):
        ix=torch.randint(len(data[0]),(args.batch,))
        o,nxt,a,r,d=(c[ix] for c in data)
        hix=torch.randint(len(human[0]),(args.batch,))
        ho,ha=human[0][hix],human[2][hix]
        if args.human_fraction:
            count=int(args.batch*args.human_fraction)
            for batch,col in zip((o,nxt,a,r,d),human,strict=True):
                batch[:count]=col[hix[:count]]
        if recovery is not None:
            count=int(args.batch*args.recovery_fraction)
            rix=torch.randint(len(recovery[0]),(count,))
            ho[:count]=recovery[0][rix]
            ha[:count]=recovery[1][rix]
        rl=args.algo=='cql' and step>args.warmup
        opt_a.param_groups[0]['lr']=args.actor_lr if rl else args.lr
        td=gap=0.
        if args.algo=='cql':
            with torch.no_grad():
                na,nlp=actor.sample(nxt)
                qt=torch.minimum(*(net(nxt,na[:,0]) for net in target))
                y=r+args.discount*(1-d)*(qt-args.entropy*nlp[:,0])
                ca,clp=actor.sample(o,args.proposals)
                sa,slp=actor.sample(nxt,args.proposals)
                ua=torch.empty_like(ca).uniform_(-1,1)
                candidates=torch.cat((ua,ca,sa),dim=1)
                density=torch.cat((torch.full_like(clp,-math.log(2)),clp,slp),dim=1)
            losses=[]
            tds=[]
            gaps=[]
            for net in q:
                values=net(o,torch.cat((a[:,None],candidates),1))
                logged=values[:,0]
                scores=values[:,1:]-density
                conservative=(torch.logsumexp(scores,1)-math.log(candidates.size(1))-logged).mean()
                bellman=F.mse_loss(logged,y)
                losses.append(bellman+args.weight*conservative)
                tds.append(bellman.item())
                gaps.append(conservative.item())
            opt_q.zero_grad(set_to_none=True)
            sum(losses).backward()
            nn.utils.clip_grad_norm_(q.parameters(),20.)
            opt_q.step()
            with torch.no_grad():
                for slow,fast in zip(target.parameters(),q.parameters(),strict=True):
                    slow.lerp_(fast,.005)
            td,gap=float(np.mean(tds)),float(np.mean(gaps))
        if rl:
            q.requires_grad_(False)
            sample,logp=actor.sample(o)
            value=torch.minimum(*(net(o,sample[:,0]) for net in q))
            qscale=args.q_normalize/(value.detach().abs().mean()+1e-6) if args.q_normalize else 1.
            actor_loss=(args.entropy*logp[:,0]-qscale*value).mean()
            if args.anchor:
                if reference_actor is not None:
                    with torch.no_grad():reference_actions=reference_actor(ho)
                    actor_loss=actor_loss+args.anchor*F.mse_loss(actor(ho),reference_actions)
                else:
                    actor_loss=actor_loss+args.anchor*supervised(ho,ha)
        else:
            actor_loss=supervised(ho,ha,nll=args.bc_loss=='nll')
        if not (args.freeze_warmup_actor and not rl):
            opt_a.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),20.)
            opt_a.step()
        q.requires_grad_(True)
        if step%250==0:
            trace.append(dict(step=step,actor_loss=actor_loss.item(),td_mse=td,cql_gap=gap,
                              supervised_mse=float(F.mse_loss(actor(o),a).detach()),elapsed=time.time()-started))
            save_json(args.output/'progress.json',trace[-1])
        if step%args.eval_every==0 or step==args.steps:
            m,rows=evaluate(actor.command,'validation',map_obs=map_obs,wide_obs=wide_obs,motion_obs=motion_obs,pose_obs=pose_obs,yaw_obs=yaw_obs)
            history[str(step)]=m
            rows.to_csv(args.output/f'validation_{step}.csv',index=False)
            payload=dict(schema=dataset_schema,config=cfg,step=step,actor=actor.state_dict(),
                         critics=q.state_dict(),target=target.state_dict(),
                         actor_optimizer=opt_a.state_dict(),critic_optimizer=opt_q.state_dict(),
                         rng_state=torch.get_rng_state())
            torch.save(payload,args.output/'last.pt')
            if (rl or args.algo=='bc') and (best is None or rank(m)>best):
                best=rank(m)
                torch.save(payload,args.output/'best.pt')
                save_json(args.output/'best.json',dict(step=step,metrics=m))
            if step==args.warmup:
                torch.save(payload,args.output/'warmup.pt')
            save_json(args.output/'validation.json',history)
            save_json(args.output/'trace.json',trace)
            print(args.output.name,step,m['success_count'],m['collision_count'],m['timeout_count'],round(time.time()-started),flush=True)
    save_json(args.output/'complete.json',dict(steps=args.steps,seconds=time.time()-started))


def load_actor(path):
    ckpt=torch.load(path,weights_only=True,map_location='cpu')
    cfg=ckpt['config']
    dim=cfg.get('observation_dim',OBS_DIM)
    actor=Actor(np.zeros(dim),np.ones(dim),cfg['width'],cfg['entity'],cfg.get('mask_acc',False),cfg.get('attention',False))
    actor.load_state_dict(ckpt['actor'])
    actor.yaw_obs=cfg.get('yaw_obs',False)
    return actor.eval()


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='op',required=True)
    fitp=sub.add_parser('train')
    fitp.add_argument('output',type=Path)
    fitp.add_argument('--resume',action='store_true',help='Restore last saved model, optimizer, RNG and original training configuration')
    fitp.add_argument('--data',type=Path,default=HERE/'data/human.npz')
    fitp.add_argument('--human-data',type=Path,help='Explicitly admitted real training records for BC and human sampling; defaults to schema-matched original training split')
    fitp.add_argument('--algo',choices=['bc','cql'],default='cql')
    fitp.add_argument('--seed',type=int,default=0)
    fitp.add_argument('--steps',type=int,default=30000)
    fitp.add_argument('--warmup',type=int,default=10000)
    fitp.add_argument('--eval-every',type=int,default=5000)
    fitp.add_argument('--batch',type=int,default=256)
    fitp.add_argument('--width',type=int,default=128)
    fitp.add_argument('--entity',action='store_true')
    fitp.add_argument('--attention',action='store_true')
    fitp.add_argument('--init-actor',type=Path)
    fitp.add_argument('--freeze-warmup-actor',action='store_true')
    fitp.add_argument('--mask-acc',action='store_true')
    fitp.add_argument('--mask-critic-acc',action='store_true')
    fitp.add_argument('--weight',type=float,default=.5)
    fitp.add_argument('--entropy',type=float,default=.005)
    fitp.add_argument('--discount',type=float,default=.99)
    fitp.add_argument('--anchor',type=float,default=0.)
    fitp.add_argument('--anchor-reference',choices=['labels','initial'],default='labels',help='Anchor to offline action labels or the frozen pretrained neural policy; no rule controller')
    fitp.add_argument('--lr',type=float,default=.0003)
    fitp.add_argument('--actor-lr',type=float,default=.0001)
    fitp.add_argument('--bc-loss',choices=['mse','nll'],default='mse')
    fitp.add_argument('--bc-balanced',action='store_true')
    fitp.add_argument('--recovery-data',type=Path,help='Separate actor-only supervised recovery labels')
    fitp.add_argument('--recovery-fraction',type=float,default=.5)
    fitp.add_argument('--proposals',type=int,default=5)
    fitp.add_argument('--threads',type=int,default=1)
    fitp.add_argument('--human-fraction',type=float,default=0.)
    fitp.add_argument('--speed-factor',type=float,default=1.)
    fitp.add_argument('--speed-target',type=float,default=18.,help='Physical speed reward peak in m/s, fixed before training; unrelated to episode deadline')
    fitp.add_argument('--risk-factor',type=float,default=1.)
    fitp.add_argument('--risk-scope',choices=['legacy','observed'],default='legacy')
    fitp.add_argument('--headway-mode',choices=['front','both'],default='front')
    fitp.add_argument('--comfort-factor',type=float,default=1.)
    fitp.add_argument('--jerk-factor',type=float,default=1.)
    fitp.add_argument('--collision-factor',type=float,default=1.)
    fitp.add_argument('--reward-mode',choices=['weighted','nonnegative'],default='weighted')
    fitp.add_argument('--q-normalize',type=float,default=0.,help='TD3+BC style scale for actor Q term; 0 disables')
    ev=sub.add_parser('evaluate')
    ev.add_argument('checkpoint',type=Path)
    ev.add_argument('--split',choices=['validation','test','usa_ep0'],required=True)
    ev.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.op=='train':fit(args)
    else:
        torch.set_num_threads(1)
        actor=load_actor(args.checkpoint)
        m,rows=evaluate(actor.command,args.split,map_obs=actor.encoder.map_count>0,wide_obs=actor.encoder.neighbors==10,motion_obs=actor.encoder.neighbor_features==11,pose_obs=actor.encoder.pose_dim>0,yaw_obs=actor.yaw_obs)
        save_json(args.output.with_suffix('.json'),m)
        rows.to_csv(args.output.with_suffix('.csv'),index=False)


if __name__=='__main__':main()

