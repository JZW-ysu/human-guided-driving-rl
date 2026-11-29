"""Bounded parallel GPU queue; freeze all variants before any final test."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, time
from cql_followup import VARIANTS
from safety_reward import FOLLOW, build_reward
from experiment import HERE, save_json

def run(job):
    variant,seed=job;name=f'{variant}_seed{seed}_s30000';log=FOLLOW/'logs'/f'{name}.log'
    if (FOLLOW/name/'completion.json').exists():return dict(run=name,returncode=0,skipped_completed=True)
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf-8') as h:
        p=subprocess.run([sys.executable,str(HERE/'cql_followup.py'),'train','--variant',variant,'--seed',str(seed)],stdout=h,stderr=subprocess.STDOUT,cwd=HERE)
    return dict(run=name,returncode=p.returncode)

def test(name):
    log=FOLLOW/'logs'/f'{name}_test.log'
    with log.open('w',encoding='utf-8') as h:
        p=subprocess.run([sys.executable,str(HERE/'cql_followup.py'),'test','--folder',str(FOLLOW/name)],stdout=h,stderr=subprocess.STDOUT,cwd=HERE)
    return dict(run=name,returncode=p.returncode)

def main(workers=6):
    FOLLOW.mkdir(parents=True,exist_ok=True)
    for config_path in FOLLOW.glob('*_seed*_s30000/config.json'):
        config=json.loads(config_path.read_text())
        if any(hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest for name,digest in config['source_sha256'].items()):
            raise RuntimeError('Training source changed; preserve this study and choose a new experiment directory.')
    if not (FOLLOW/'reward_spec.json').exists():build_reward()
    jobs=[(variant,seed) for seed in (0,1,2) for variant in VARIANTS]
    plan=dict(steps=30000,seeds=[0,1,2],workers=workers,jobs=jobs,
        action='direct acceleration in [-4,4] m/s^2',training_samples=75764,
        variants=list(VARIANTS),shared_fixes=['stable tanh log density','preserve training RNG during validation'],
        contrasts=['raw_mse minus scaled_mse: remove Q normalization','raw_likelihood minus raw_mse: constrain full action distribution',
                   'raw_likelihood_safety minus raw_likelihood: bounded risk/comfort reward'],
        validation='103 fixed vehicles every 10000 steps; rank success, -collision, -ADE',
        test='103 held-out vehicles, only after all planned training finishes; all variants retained',
        source_hashes_frozen=True)
    if not (FOLLOW/'study_plan.json').exists():save_json(FOLLOW/'study_plan.json',plan)
    start=time.monotonic();results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(run,j) for j in jobs]):
            results.append(f.result());save_json(FOLLOW/'queue_status.json',results);print(results[-1],flush=True)
    if any(r['returncode'] for r in results):raise SystemExit('Failed training runs retained; inspect logs.')
    with ThreadPoolExecutor(max_workers=min(workers,6)) as pool:
        tests=list(pool.map(test,[r['run'] for r in results]))
    save_json(FOLLOW/'test_status.json',tests)
    if any(r['returncode'] for r in tests):raise SystemExit('Failed test runs retained; inspect logs.')
    save_json(FOLLOW/'study_complete.json',dict(completed=True,elapsed_seconds=time.monotonic()-start,runs=results,tests=tests))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);a=p.parse_args();main(a.workers)
