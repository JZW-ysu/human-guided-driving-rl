"""Evaluate one saved model without training or rewriting legacy test results."""
from pathlib import Path
import time
import numpy as np
from .data import ROOT, Scene, load_arrays
from .experiment import setup_torch, load_agent, open_loop
from .evaluation import rollout_set, aggregate
from .monitoring import atomic_json


def evaluate_checkpoint(checkpoint, output, split='validation', device='cpu', run_name=None):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if split not in ('validation', 'test'):
        raise ValueError('Only held-out validation/test splits may be evaluated.')
    output.mkdir(parents=True, exist_ok=True)
    (output/'complete.json').unlink(missing_ok=True)
    setup_torch(1)
    started = time.perf_counter()
    agent, cp = load_agent(checkpoint, device)
    arrays = load_arrays()
    with np.load(ROOT/'data/processed/splits.npz') as splits:
        indices, vehicles = splits[split], splits[split+'_vehicles']
    metrics, prediction = open_loop(agent, arrays, indices, predictions=True)
    episodes, traces = rollout_set(Scene(), vehicles, agent=agent)
    # The completion marker is committed last; dashboards ignore partial writes.
    episodes.to_csv(output/'episodes.csv', index=False)
    traces.to_csv(output/'traces.csv.gz', index=False, compression='gzip')
    np.savez_compressed(output/'predictions.npz', indices=indices, actions=prediction)
    row = dict(run=run_name or checkpoint.parent.name, algorithm=cp['algorithm'], seed=cp['seed'],
        training_steps=cp['step'], split=split, evaluation_seconds=time.perf_counter()-started,
        evaluation_protocol='Python replay v1', **metrics, **aggregate(episodes))
    atomic_json(output/'metrics.json', row)
    atomic_json(output/'complete.json', dict(completed=True, step=cp['step'], split=split,
        checkpoint=str(checkpoint), run=row['run'], episodes=len(episodes)))
    print(f'Evaluated {row["run"]} at step {cp["step"]}: {row["success_rate"]:.1%} success', flush=True)
    return row
