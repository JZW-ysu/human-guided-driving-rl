"""Re-run a locked CQL configuration from fixed data and an audited initializer."""
import argparse,copy,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path,PureWindowsPath
from setup_data import HERE,save_json

def resolve_input(value):
    path=Path(value)
    if path.exists():return path.resolve()
    portable=PureWindowsPath(value) if chr(92) in str(value) else path
    parts=portable.parts
    if 'data' in parts:candidate=HERE/'data'/portable.name
    elif 'results' in parts:candidate=HERE/Path(*parts[parts.index('results'):])
    else:raise FileNotFoundError(value)
    if not candidate.exists():raise FileNotFoundError(candidate)
    return candidate.resolve()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selection',type=Path,default=HERE/'results/final_selection')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--print-only',action='store_true')
    a=p.parse_args();output=a.output.resolve();selection=a.selection.resolve()
    locked=json.loads((selection/'locked.json').read_text())
    matches=[x for x in locked['models'] if x['family']=='cql' and x['seed']==a.seed]
    if len(matches)!=1:raise ValueError('Choose a seed present in the locked CQL model list')
    entry=matches[0];cfg=entry['config'];os.chdir(HERE)
    command=[sys.executable,'-X','utf8',str(HERE/'train.py'),'train',str(output)]
    paths={'data':'dataset_sha256','init_actor':'initial_actor_sha256',
           'recovery_data':'recovery_data_sha256','human_data':'human_data_sha256'}
    resolved={}
    for key,digest_key in paths.items():
        value=cfg.get(key)
        if key=='human_data' and not value:value=cfg.get('human_data_file')
        if not value:continue
        path=resolve_input(value)
        if digest_key in cfg and hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[digest_key]:
            raise ValueError(f'Fixed input changed: {key}')
        resolved[key]=path
    if entry.get('continuation'):
        origin=selection/'models'/entry['origin_model_file']
        if hashlib.sha256(origin.read_bytes()).hexdigest()!=entry['origin_sha256']:
            raise ValueError('Frozen optimizer origin changed')
        command+=['--resume']
        print(json.dumps(dict(command=command,origin=str(origin),
            from_step=entry['continuation']['source_step'],to_step=cfg['steps'],
            note='Replays the exact checkpoint-refinement window; no reset of optimizers or random state'),indent=2),flush=True)
        if a.print_only:return
        import torch
        cp=torch.load(origin,weights_only=True,map_location='cpu')
        resumed_cfg=copy.deepcopy(cfg);resumed_cfg.update(output=str(output),resume=True)
        for key,path in resolved.items():resumed_cfg[key]=str(path)
        if 'human_data' in resolved:resumed_cfg['human_data_file']=str(resolved['human_data'])
        cp['config']=resumed_cfg
        output.mkdir(parents=True,exist_ok=False)
        torch.save(cp,output/'last.pt');torch.save(cp,output/'best.pt')
        save_json(output/'config.json',resumed_cfg)
        save_json(output/'best.json',dict(step=cp['step'],metrics=entry['origin_validation']))
        save_json(output/'validation.json',{str(cp['step']):entry['origin_validation']})
        save_json(output/'trace.json',[])
        save_json(output/'continuation.json',entry['continuation'])
        shutil.copy2(origin,output/'origin.pt')
        shutil.copy2(HERE/'results'/entry['run']/'trainer_snapshot.py',output/'trainer_snapshot.py')
        source_rows=HERE/'results'/entry['run']/f'validation_{cp["step"]}.csv'
        if source_rows.exists():shutil.copy2(source_rows,output/source_rows.name)
    else:
        for key,path in resolved.items():command+=['--'+key.replace('_','-'),str(path)]
        flags=['entity','attention','mask_acc','mask_critic_acc','bc_balanced','freeze_warmup_actor']
        for key in flags:
            if cfg.get(key):command+=['--'+key.replace('_','-')]
        numbers=['seed','steps','warmup','eval_every','batch','width','weight','entropy','discount','anchor',
                 'lr','actor_lr','recovery_fraction','proposals','threads','human_fraction','speed_factor',
                 'speed_target','risk_factor','comfort_factor','jerk_factor','collision_factor','q_normalize']
        choices=['algo','anchor_reference','bc_loss','risk_scope','headway_mode','reward_mode']
        for key in numbers+choices:
            if key in cfg:command+=['--'+key.replace('_','-'),str(cfg[key])]
        print(json.dumps(command,ensure_ascii=False,indent=2),flush=True)
        if a.print_only:return
    subprocess.run(command,check=True,cwd=HERE)
if __name__=='__main__':main()

