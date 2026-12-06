"""Train on the training vehicles only; record validation without using test data."""
from pathlib import Path
import csv
import json
import os
import platform
import random
import inspect
import time
import numpy as np
import torch
from .algorithms import make_agent
from .data import ROOT, KEYS, load_arrays, write_json
from .monitoring import atomic_json, publish_status, evaluation_due, evaluate_snapshot


def read_checkpoint(path,device):
    # Only load the trusted checkpoints produced by this project. The explicit
    # flag supports PyTorch 2.6+; older CPU installations have no such argument.
    kwargs={'map_location':device}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kwargs['weights_only']=False
    return torch.load(path,**kwargs)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_torch(threads=2):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def open_loop(agent, arrays, indices, seed=2026, predictions=False):
    # Evaluation cannot change the training random sequence.
    devices = [agent.device.index or 0] if agent.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        pred = np.concatenate([agent.act(arrays['state'][batch]).cpu().numpy()
            for batch in np.array_split(indices, max(1, (len(indices)+2047)//2048))])[:,0]
    actual = arrays['action'][indices,0]
    diff = pred-actual
    metrics = dict(n=len(indices), action_mae=float(abs(diff).mean()), action_rmse=float(np.sqrt((diff**2).mean())),
        target_speed_mae_mps=float(25*abs(diff).mean()), target_speed_rmse_mps=float(25*np.sqrt((diff**2).mean())),
        action_min=float(pred.min()), action_max=float(pred.max()), negative_action_fraction=float((pred<0).mean()))
    return (metrics,pred) if predictions else metrics


def train(name,seed=0,steps=105000,batch_size=256,device='auto',threads=2,resume=False,output=None,
          eval_every=10000,eval_split='validation',eval_device='cpu'):
    if steps<1 or batch_size<1 or threads<1:
        raise ValueError('steps, batch_size and threads must be positive.')
    if eval_every<0 or (eval_every and eval_every%5000):
        raise ValueError('eval_every must be 0 (disabled) or a positive multiple of 5000.')
    if eval_split not in ('validation','test') or eval_device not in ('cpu','cuda'):
        raise ValueError('Invalid evaluation split or device.')
    directory = Path(output) if output else ROOT/'results'/f'{name}_seed{seed}'
    logfile=directory/'training.csv'
    valfile=directory/'validation.csv'
    checkpoint=directory/'checkpoint.pt'
    # Reject an accidental overwrite before touching any saved metadata.
    if not resume and any(p.exists() for p in (logfile,valfile,checkpoint)):
        raise FileExistsError(f'{directory} already contains a run. Use --resume or a new output directory.')
    if resume and not checkpoint.exists():
        raise FileNotFoundError(f'Cannot resume without a checkpoint: {checkpoint}')
    setup_torch(threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    seed_all(seed)
    agent = make_agent(name,device)
    # Independent run seed after constructors which use fixed critic init seeds.
    seed_all(seed)
    arrays = load_arrays()
    splits = np.load(ROOT/'data/processed/splits.npz')
    train_idx, val_idx = splits['train'],splits['validation']
    tensors = tuple(torch.tensor(arrays[k][train_idx],device=device) for k in KEYS)
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(algorithm=name, bc_variant='conditional VAE' if name=='bc' else None,
        seed=seed, steps=steps,batch_size=batch_size,device=device,threads=threads,train_rows=len(train_idx),
        validation_rows=len(val_idx),test_used_for_training=False,state_normalization=False,
        hidden_width=256,hidden_layers=2,training_reward='unmodified public reward',
        checkpoint_policy='latest checkpoint plus periodic evaluation snapshots; no test selection',
        log_every=500,validation_every=5000,evaluation_every=eval_every,
        evaluation_split=eval_split,evaluation_device=eval_device,
        split_seed=42,torch=torch.__version__,python=platform.python_version(),numpy=np.__version__,
        gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
        upstream_commit='9784f6d107994515cf2baca6a55c5999aaee8b7d')
    first=0
    elapsed_before=0.
    if resume:
        cp=read_checkpoint(checkpoint,device)
        if (cp['algorithm'],cp['seed'],cp['config']['batch_size'])!=(name,seed,batch_size):
            raise ValueError('Resume must keep the checkpoint algorithm, seed and batch size.')
        if steps<cp['step']:
            raise ValueError('Requested budget is below the saved checkpoint step.')
        agent.restore(cp['agent'],optimizer=True)
        torch.set_rng_state(cp['cpu_rng'].cpu())
        if device.startswith('cuda'):
            if cp['cuda_rng'] is not None:
                torch.cuda.set_rng_state(cp['cuda_rng'].cpu())
        first,elapsed_before=cp['step'],cp['elapsed_seconds']
        # An interruption can leave log rows after the last atomic checkpoint.
        # Remove those rows before replaying the corresponding updates.
        for path in (logfile,valfile):
            if path.exists():
                with path.open(newline='',encoding='utf-8') as f:
                    reader=csv.DictReader(f)
                    fields=reader.fieldnames
                    rows=[row for row in reader if int(row['step'])<=first]
                temp=path.with_suffix('.tmp')
                with temp.open('w',newline='',encoding='utf-8') as f:
                    writer=csv.DictWriter(f,fieldnames=fields)
                    writer.writeheader();writer.writerows(rows)
                os.replace(temp,path)
    atomic_json(directory/'config.json',config)
    if steps>first and (directory/'completion.json').exists():
        (directory/'completion.json').unlink()
    def append_row(path,row):
        exists=path.exists()
        with path.open('a',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            if not exists: writer.writeheader()
            writer.writerow(row)
    if first==0:
        append_row(valfile,dict(step=0,**open_loop(agent,arrays,val_idx)))
    start=time.perf_counter()
    publish_status(directory,'training',first,total_steps=steps)
    # A crash can happen after the atomic checkpoint but before its evaluation.
    if resume and first and evaluation_due(first,steps,eval_every):
        marker=directory/'evaluations'/f'step_{first:09d}_{eval_split}'/'complete.json'
        if not marker.exists():
            evaluate_snapshot(directory,first,eval_split,eval_device)
    running={}
    running_n=0
    for step in range(first+1,steps+1):
        idx=torch.randint(len(train_idx),(batch_size,),device=device)
        losses=agent.update(tuple(t[idx] for t in tensors))
        for k,v in losses.items(): running[k]=running.get(k,0)+v
        running_n+=1
        if step%500==0 or step==steps:
            stats={k:float((v/running_n).cpu()) for k,v in running.items()}
            if not all(np.isfinite(v) for v in stats.values()):
                raise FloatingPointError(f'Nonfinite losses at step {step}: {stats}')
            elapsed=elapsed_before+time.perf_counter()-start
            append_row(logfile,dict(step=step,elapsed_seconds=elapsed,**stats))
            publish_status(directory,'training',step,total_steps=steps)
            print(f'{name} seed={seed} step={step}/{steps} elapsed={elapsed:.1f}s loss={stats["loss"]:.6g}',flush=True)
            running,running_n={},0
        if step%5000==0 or step==steps:
            val=open_loop(agent,arrays,val_idx)
            append_row(valfile,dict(step=step,**val))
            cp=dict(algorithm=name,seed=seed,step=step,agent=agent.checkpoint(),config=config,
                    elapsed_seconds=elapsed_before+time.perf_counter()-start,
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device.startswith('cuda') else None)
            # Replace a complete checkpoint atomically; an interrupted write preserves the old one.
            torch.save(cp,directory/'checkpoint.tmp')
            os.replace(directory/'checkpoint.tmp',directory/'checkpoint.pt')
            if evaluation_due(step,steps,eval_every):
                evaluate_snapshot(directory,step,eval_split,eval_device)
    atomic_json(directory/'completion.json',dict(completed=True,steps=steps,
        elapsed_seconds=elapsed_before+time.perf_counter()-start,validation=open_loop(agent,arrays,val_idx)))
    publish_status(directory,'completed',steps,total_steps=steps)
    return directory


def load_agent(checkpoint,device='cpu'):
    data=read_checkpoint(checkpoint,device)
    agent=make_agent(data['algorithm'],device)
    agent.restore(data['agent'])
    return agent,data
