"""Training telemetry and isolated evaluation; no learner or optimizer changes."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import shutil
import subprocess
import sys
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def publish_status(directory, phase, step, **extra):
    atomic_json(Path(directory)/'monitor.json', dict(phase=phase, step=int(step),
        updated_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), **extra))


def evaluation_due(step, final_step, every=10000):
    return every > 0 and (step % every == 0 or step == final_step)


def evaluate_snapshot(directory, step, split='validation', device='cpu'):
    """Freeze the current checkpoint, then evaluate in a separate process.

    Waiting at the boundary avoids GPU/memory contention. A separate process
    prevents model construction and per-vehicle seeds from changing learner RNG.
    The webpage remains responsive because it runs in its own process.
    """
    directory = Path(directory).resolve()
    snapshots = directory/'checkpoints'
    snapshots.mkdir(exist_ok=True)
    checkpoint = snapshots/f'step_{step:09d}.pt'
    temp = checkpoint.with_suffix('.tmp')
    shutil.copyfile(directory/'checkpoint.pt', temp)
    os.replace(temp, checkpoint)
    output = directory/'evaluations'/f'step_{step:09d}_{split}'
    output.mkdir(parents=True, exist_ok=True)
    publish_status(directory, 'evaluating', step, split=split)
    # Invalidate a previous evaluation at this step before a resumed attempt.
    (output/'complete.json').unlink(missing_ok=True)
    command = [sys.executable, str(Path(__file__).resolve().parents[1]/'run.py'),
               'evaluate-checkpoint', '--checkpoint', str(checkpoint), '--output', str(output),
               '--split', split, '--device', device, '--run-name', directory.name]
    started = time.perf_counter()
    with (output/'evaluation.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode or not (output/'complete.json').exists():
        error = dict(step=step, split=split, exit_code=result.returncode,
                     message='Evaluation failed; inspect evaluation.log. Training checkpoint is retained.')
        atomic_json(output/'error.json', error)
        publish_status(directory, 'evaluation_failed', step, **{k:v for k,v in error.items() if k!='step'})
        print(f'WARNING: evaluation failed at step {step}; see {output}', flush=True)
        return False
    (output/'error.json').unlink(missing_ok=True)
    publish_status(directory, 'training', step, last_evaluation_step=step,
                   evaluation_seconds=time.perf_counter()-started)
    return True
