"""Controlled CQL update/reward ablations; preserves the completed first study."""
import argparse, contextlib, csv, hashlib, json, math, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from experiment import (Agent, BASE, HERE, SPLITS, ACCEL_SCALE, Scene, features,
    load_arrays, load_new, evaluate, dump_evaluation, seed_all, save_json, training_returns)
from safety_reward import FOLLOW, build_reward

VARIANTS=('scaled_mse','raw_mse','raw_likelihood','raw_likelihood_safety')

def log_jacobian(u):
    return 2*(math.log(2)-u-F.softplus(-2*u))

def sample_policy(actor,s):
    mu,ls=actor(s);u=mu+ls.exp()*torch.randn_like(mu)
    lp=(-.5*((u-mu)/ls.exp()).square()-ls-.5*math.log(2*math.pi)-log_jacobian(u)).sum(1,keepdim=True)
    return u.tanh(),lp

def action_log_prob(actor,s,a):
    mu,ls=actor(s);u=torch.atanh(a.clamp(-1+1e-6,1-1e-6))
    return (-.5*((u-mu)/ls.exp()).square()-ls-.5*math.log(2*math.pi)-log_jacobian(u)).sum(1,keepdim=True)

@contextlib.contextmanager
def preserve_rng():
    """Validation must not alter subsequent minibatches or policy samples."""
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
        if state[3] is not None:torch.cuda.set_rng_state_all(state[3])

class CheckedAgent(Agent):
    def __init__(self,mean,std,variant,device='cuda'):
        super().__init__(mean,std,'acceleration','cql',device,True)
        self.variant=variant

    def update(self,batch,step):
        s,a,ns,r,m,returns=batch
        x=self.actor.encode(s);nx=self.actor.encode(ns)
        with torch.no_grad():
            na,_=sample_policy(self.actor,ns)
            y=r+.99*m*torch.minimum(self.t1(nx,na),self.t2(nx,na))
        q1,q2=self.q1(x,a),self.q2(x,a)
        td1,td2=F.mse_loss(q1,y),F.mse_loss(q2,y)
        n=len(s);count=5;ss=s.repeat_interleave(count,0);nss=ns.repeat_interleave(count,0)
        xx=x.repeat_interleave(count,0)
        with torch.no_grad():
            ca,clp=sample_policy(self.actor,ss);na,nlp=sample_policy(self.actor,nss)
            ra=torch.rand_like(ca)*2-1
        candidates=torch.cat([ra,ca,na]);states=torch.cat([xx,xx,xx])
        corr=torch.cat([torch.full_like(clp,math.log(.5)),clp,nlp])
        def conservative(q,qd):
            raw=q(states,candidates).reshape(3,n,count)
            raw=torch.cat([raw[:1],torch.maximum(raw[1:],returns.reshape(1,n,1))],0)
            values=(raw.reshape(-1,1)-corr).reshape(3,n,count).permute(1,0,2).reshape(n,3*count)
            return torch.logsumexp(values,1).mean()-qd.mean()
        c1,c2=conservative(self.q1,q1),conservative(self.q2,q2)
        loss=td1+td2+c1+c2
        self.qopt.zero_grad(set_to_none=True);loss.backward()
        critic_grad=nn.utils.clip_grad_norm_(list(self.q1.parameters())+list(self.q2.parameters()),10.)
        self.qopt.step()
        for q in (self.q1,self.q2):q.requires_grad_(False)
        pred=self.actor.deterministic(s);bc=F.mse_loss(pred,a)
        nll=-action_log_prob(self.actor,s,a).mean()
        pa,lp=sample_policy(self.actor,s);qpi=torch.minimum(self.q1(x,pa),self.q2(x,pa))
        q_scale=qpi.detach().abs().mean().clamp(min=1.) if self.variant=='scaled_mse' else 1.
        likelihood='likelihood' in self.variant
        anchor=nll if likelihood else 10*bc
        if step<=5000:
            actor_loss=nll if likelihood else bc
        else:
            actor_loss=(self.log_alpha.exp().detach()*lp-qpi/q_scale).mean()+anchor
        self.actor_opt.zero_grad(set_to_none=True);actor_loss.backward()
        actor_grad=nn.utils.clip_grad_norm_(self.actor.parameters(),10.);self.actor_opt.step()
        for q in (self.q1,self.q2):q.requires_grad_(True)
        alpha_loss=-(self.log_alpha*(lp-1).detach()).mean()
        self.aopt.zero_grad(set_to_none=True);alpha_loss.backward();self.aopt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(-9,1)
            for t,q in ((self.t1,self.q1),(self.t2,self.q2)):
                for tp,qp in zip(t.parameters(),q.parameters()):tp.lerp_(qp,.005)
            _,ls=self.actor(s)
        return dict(loss=loss.detach(),bellman=((td1+td2)/2).detach(),conservative=((c1+c2)/2).detach(),
                    q_mean=((q1+q2)/2).mean().detach(),target_mean=y.mean().detach(),q_policy=qpi.mean().detach(),
                    actor_loss=actor_loss.detach(),bc_mse=bc.detach(),behavior_nll=nll.detach(),
                    alpha=self.log_alpha.exp().detach().squeeze(),critic_grad=critic_grad.detach(),actor_grad=actor_grad.detach(),
                    sampled_action_mae_mps2=(pa-a).abs().mean().detach()*4,
                    deterministic_action_mae_mps2=(pred-a).abs().mean().detach()*4,
                    latent_std=ls.exp().mean().detach(),entropy=-lp.mean().detach())

def log_csv(path,row):
    exists=path.exists()
    with path.open('a',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(row))
        if not exists:w.writeheader()
        w.writerow(row)

def train(variant,seed,steps=30000,device='cuda'):
    folder=FOLLOW/f'{variant}_seed{seed}_s{steps}'
    if (folder/'completion.json').exists():return folder
    if folder.exists():raise FileExistsError(f'Incomplete run retained: {folder}')
    folder.mkdir(parents=True);seed_all(seed);torch.set_num_threads(1)
    arr=load_arrays();idx=SPLITS['train'];f=features(arr['state'][idx]);mean=f.mean(0);std=f.std(0);std[std<.1]=1
    target=(25*arr['action']-arr['state'][:,3:4])/(.1*ACCEL_SCALE)
    reward=build_reward(save=False)[0] if variant.endswith('safety') else arr['reward']
    rarr=dict(arr,reward=reward);returns=training_returns(rarr)
    config=dict(algorithm='cql',method='CQL with return calibration and behavior anchor',variant=variant,
                seed=seed,steps=steps,batch_size=256,action_mode='acceleration',control='acceleration',
                state_mean=mean.tolist(),state_std=std.tolist(),state_features=48,hidden_width=256,hidden_layers=2,
                gamma=.99,polyak=.005,warmup_steps=5000,actor_lr=1e-4,critic_lr=3e-4,alpha_lr=1e-4,
                target_entropy=-1,gradient_clip=10.,conservative_weight=1.,cql_samples_per_source=5,
                calibration=True,entropy_in_backup=False,actor_q_scale='batch mean absolute Q' if variant=='scaled_mse' else 'none',
                behavior_anchor='negative log likelihood, weight 1' if 'likelihood' in variant else 'mean-action MSE, weight 10 after warmup',
                training_reward='bounded TTC/headway/comfort' if variant.endswith('safety') else '0.5 recorded speed / 25',
                evaluation_reward='unchanged common speed + arrival 50 / collision -100',
                fixed_test_vehicles=103,checkpoint_policy='validation success then fewer collisions then lower ADE',
                normalization_split='train only',evaluation_rng_isolated=True,test_used_for_selection=False,
                source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('cql_followup.py','safety_reward.py','experiment.py')})
    save_json(folder/'config.json',config);agent=CheckedAgent(mean,std,variant,device)
    data=tuple(torch.tensor(v[idx],device=device) for v in (arr['state'],target,arr['next_state'],reward,arr['not_done'],returns))
    scene=Scene();start=time.monotonic();running={};best=None
    for step in range(1,steps+1):
        ix=torch.randint(len(idx),(256,),device=device);stats=agent.update(tuple(t[ix] for t in data),step)
        for k,v in stats.items():running[k]=running.get(k,0)+v
        if step%500==0 or step==steps:
            row={k:float((v/(500 if step%500==0 else step%500)).cpu()) for k,v in running.items()};running={}
            if not all(np.isfinite(v) for v in row.values()):raise FloatingPointError(row)
            log_csv(folder/'training.csv',dict(step=step,elapsed_seconds=time.monotonic()-start,**row))
            save_json(folder/'monitor.json',dict(phase='training',step=step,total_steps=steps))
            print(folder.name,step,round(time.monotonic()-start,1),'TD',round(row['bellman'],3),'Q',round(row['q_mean'],3),flush=True)
        if step%10000==0 or step==steps:
            cp=agent.checkpoint(config,step)
            cp['optimizers']={k:getattr(agent,k).state_dict() for k in ('actor_opt','qopt','aopt')}
            cp['rng']={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
                       'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            path=folder/f'checkpoint_{step:09d}.pt';torch.save(cp,path)
            with preserve_rng():
                vi=SPLITS['validation']
                with torch.no_grad():pred=np.concatenate([agent.act(arr['state'][b]).cpu().numpy() for b in np.array_split(vi,16)])[:,0]
                mae=float(abs(pred-target[vi,0]).mean())
                log_csv(folder/'validation.csv',dict(step=step,action_mae=mae,next_speed_mae_mps=.4*mae))
                cpu,_=load_new(path,'cpu')
                result=evaluate(scene,SPLITS['validation_vehicles'],cpu,'acceleration','acceleration')
                m=dump_evaluation(folder/'evaluations'/f'step_{step:09d}_validation',result,step,'validation')
            score=(m['success_rate'],-m['collision_rate'],-m['mean_ade_m'])
            if best is None or score>best:
                best=score;torch.save(cp,folder/'best.pt');save_json(folder/'selection.json',dict(step=step,metrics=m,validation_only=True))
            print('VALIDATION',folder.name,step,m['success_count'],m['collision_count'],m['timeout_count'],flush=True)
    save_json(folder/'completion.json',dict(completed=True,steps=steps,elapsed_seconds=time.monotonic()-start))
    save_json(folder/'monitor.json',dict(phase='completed',step=steps,total_steps=steps))
    return folder

def final_test(folder):
    torch.set_num_threads(1);folder=HERE/folder if not folder.is_absolute() else folder
    if not (folder/'completion.json').exists():raise ValueError('Training incomplete')
    cp_path=folder/'best.pt';agent,cp=load_new(cp_path,'cpu');scene=Scene()
    dest=folder/'evaluations'/f'step_{cp["step"]:09d}_test'
    if (dest/'complete.json').exists():return
    result=evaluate(scene,SPLITS['test_vehicles'],agent,'acceleration','acceleration')
    m,ep,tr=result;arr=load_arrays();ix=SPLITS['test'];target=(25*arr['action'][ix,0]-arr['state'][ix,3])/.4
    pred=np.concatenate([agent.act(arr['state'][b]).cpu().numpy() for b in np.array_split(ix,16)])[:,0]
    m.update(open_loop_action_mae=float(abs(pred-target).mean()),open_loop_next_speed_mae_mps=float(abs(pred-target).mean())*.4,
             checkpoint_sha256=hashlib.sha256(cp_path.read_bytes()).hexdigest())
    dump_evaluation(dest,(m,ep,tr),cp['step'],'test')
    print('TEST',folder.name,cp['step'],m['success_count'],m['collision_count'],m['timeout_count'],flush=True)

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','test']);p.add_argument('--variant',choices=VARIANTS);p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=30000);p.add_argument('--folder',type=Path);a=p.parse_args()
    if a.command=='train':train(a.variant,a.seed,a.steps)
    else:final_test(a.folder)
