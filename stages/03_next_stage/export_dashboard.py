"""Export frozen selected models for the shared dashboard; never trains a model.

Run once with the Stage 3 evaluation environment. The dashboard only reads the
exported files and therefore does not require Torch or the Stage 3 data payload.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / 'runtime/stages/05_pure_cql'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def export(output):
    if output.exists():
        raise FileExistsError('Choose a new output directory; existing exports are not overwritten.')
    # Check frozen code and assets before executing the published evaluation code.
    subprocess.run([sys.executable, str(ROOT / 'run.py'), 'verify', '--with-data'], check=True)
    output.mkdir(parents=True)
    receipt = []
    for name, source in [(f'cql_seed{s}', f'dense_anchor6_s{s}') for s in range(3)] + [('initial_bc_seed0', 'recovery_bc_s0')]:
        original = RUNTIME / 'results' / source
        checkpoint = RUNTIME / 'results/final_selection/models' / f'{name}.pt'
        selected = int(read(original / 'best.json')['step'])
        config = read(original / 'config.json')
        folder = output / name
        folder.mkdir()
        config.update(algorithm=config['algo'], dashboard_stage=3, selected_step=selected,
                      action_units='m/s²', action_mode='continuous_acceleration',
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      checkpoint_path=checkpoint.relative_to(ROOT).as_posix(),
                      scene='DR_CHN_Merging_ZS', log_interval=250)
        write(folder / 'config.json', config)
        if (original / 'trace.json').exists():
            pd.DataFrame(read(original / 'trace.json')).to_csv(folder / 'training.csv', index=False)
        # Keep every saved validation checkpoint for curves, but expose replay only
        # for the selected weight file that actually exists in this release.
        validation = read(original / 'validation.json')
        pd.DataFrame([dict(step=int(step), **metrics) for step, metrics in validation.items()]).sort_values('step').to_csv(folder / 'validation.csv', index=False)
        write(folder / 'completion.json', dict(completed=True, steps=config['steps']))
        for split in ('test', 'validation'):
            dest = folder / 'evaluations' / f'step_{selected:06d}_{split}'
            subprocess.run([sys.executable, '-X', 'utf8', str(RUNTIME / 'trace_policy.py'),
                            str(checkpoint), '--split', split, '--output', str(dest)], check=True)
            actual = pd.read_csv(dest / 'episodes.csv').sort_values('vehicle_id').reset_index(drop=True)
            reference = (ROOT / 'evidence/heldout/test' / name / 'episodes.csv' if split == 'test'
                         else original / f'validation_{selected}.csv')
            # Do not publish replays if their outcomes differ from the reported run.
            if reference.exists():
                expected = pd.read_csv(reference).sort_values('vehicle_id').reset_index(drop=True)
                pd.testing.assert_frame_equal(actual[['vehicle_id', 'result', 'steps']],
                                              expected[['vehicle_id', 'result', 'steps']], check_dtype=False)
            metrics = read(dest / 'metrics.json')
            if split == 'validation':
                expected_metrics = validation[str(selected)]
                for metric in ('episodes', 'success_count', 'collision_count', 'timeout_count'):
                    if metrics[metric] != expected_metrics[metric]:
                        raise ValueError(f'{name}: validation {metric} changed')
            metrics.update(training_steps=selected, split=split)
            write(dest / 'metrics.json', metrics)
            write(dest / 'complete.json', dict(completed=True, step=selected, split=split))
            receipt.append(dict(model=name, split=split, episodes=len(actual),
                                outcomes_and_steps_match=reference.exists(),
                                validation_counts_match=split == 'validation',
                                checkpoint_sha256=config['checkpoint_sha256']))
        print(f'Exported and verified {name}', flush=True)
    write(output / 'verification.json', dict(no_training=True, scene='DR_CHN_Merging_ZS', checks=receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dashboard_results')
    export(parser.parse_args().output.resolve())
