"""Run the preregistered 30k-step comparison with two concurrent GPU workers."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json, subprocess, sys, time

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/week_2026_11_29'

def run(job):
    algo,mode,seed=job;name=f'{algo}_{"cal_" if algo=="cql" else ""}{mode}_seed{seed}';path=OUT/'logs'/f'{name}.log'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,str(HERE/'experiment.py'),'train','--algo',algo,'--mode',mode,
            '--control',mode,'--seed',str(seed),'--steps','30000','--eval-every','10000']+(['--calibrate'] if algo=='cql' else []),stdout=log,stderr=subprocess.STDOUT,cwd=HERE)
    return dict(name=name,returncode=result.returncode,log=str(path))

def main():
    # Define all comparisons before looking at the test set.
    jobs=[(algo,mode,seed) for seed in (0,1,2) for algo in ('bc','cql') for mode in ('speed','acceleration')]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'study_plan_calibrated.json').write_text(json.dumps(dict(steps=30000,seeds=[0,1,2],workers=2,jobs=jobs,
        calibration='Cal-QL-inspired floor from training-only finite-record returns; original uncalibrated seed0 pilots retained',
        split='same train/validation/test vehicles as stage 1',model_selection='validation only',
        test_policy='evaluate every completed 30k configuration, including failures; never choose configurations from test results',
        independent_factors=['policy family BC versus CQL+BC','target speed with uncapped PID versus direct acceleration'],
        algorithm_bundle='train normalization, drop reference-position errors, add previous acceleration, residual deterministic policy; CQL additionally gets reference alpha objective, full TD MSE, BC warm-up and anchor'),ensure_ascii=False,indent=2),encoding='utf-8')
    results=[];start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(run,j) for j in jobs]
        for task in as_completed(tasks):
            result=task.result();results.append(result);print(result,'elapsed',round(time.monotonic()-start),flush=True)
            (OUT/'queue_status.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    if any(r['returncode'] for r in results):raise SystemExit('Some runs failed; inspect logs before testing.')
    subprocess.run([sys.executable,str(HERE/'experiment.py'),'test'],check=True,cwd=HERE)
    (OUT/'study_complete.json').write_text(json.dumps(dict(completed=True,elapsed_seconds=time.monotonic()-start,runs=results),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
