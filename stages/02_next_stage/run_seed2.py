"""Additional two GPU workers for seed 2; safe to run beside the primary queue.

Run before the primary queue starts seed 2. Completed runs are reused by the queue.
This script intentionally does not run test evaluation.
"""
from concurrent.futures import ThreadPoolExecutor
from run_study import run

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        print(list(pool.map(run,[('bc',mode,2) for mode in ('speed','acceleration')])),flush=True)
        print(list(pool.map(run,[('cql',mode,2) for mode in ('speed','acceleration')])),flush=True)
