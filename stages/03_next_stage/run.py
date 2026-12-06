"""Portable entry point for the frozen final CQL release (Python 3.12)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'runtime/stages/05_pure_cql'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_records(records):
    errors = []
    for row in records:
        path = ROOT / row['path']
        if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            errors.append(row['path'])
    if errors:
        raise RuntimeError('Missing or changed files: ' + ', '.join(errors))
    print(f'Verified {len(records)} files', flush=True)


def run(command):
    subprocess.run([sys.executable, '-X', 'utf8', *map(str, command)], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    v = sub.add_parser('verify', help='Verify published file hashes')
    v.add_argument('--with-data', action='store_true')
    sub.add_parser('infer', help='Verify 256 frozen continuous Actor outputs (no data download)')
    dashboard = sub.add_parser('dashboard', help='View saved Stage 3 curves and vehicle replays (requires dashboard dependencies)')
    dashboard.add_argument('--port', type=int, default=8501)
    dashboard.add_argument('--headless', action='store_true')
    t = sub.add_parser('train', help='Reproduce the locked 16000-step CQL run; fixed BC initializer')
    t.add_argument('--seed', type=int, choices=[0, 1, 2], default=1)
    t.add_argument('--output', type=Path, required=True)
    t.add_argument('--print-only', action='store_true')
    e = sub.add_parser('evaluate', help='Replay a frozen full checkpoint')
    e.add_argument('--seed', type=int, choices=[0, 1, 2], default=1)
    e.add_argument('--split', choices=['validation', 'test', 'usa_ep0'], default='test')
    e.add_argument('--output', type=Path, required=True, help='New output prefix, without extension')
    a = p.parse_args()
    if a.command == 'dashboard':
        run([ROOT.parent / '01_offline_baseline/run.py', 'dashboard', '--port', a.port,
             *(['--headless'] if a.headless else [])])
    elif a.command == 'verify':
        verify_records(json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))['files'])
        if a.with_data:
            verify_records(json.loads((ROOT / 'assets.json').read_text(encoding='utf-8'))['files'])
    elif a.command == 'infer':
        verify_records(json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))['files'])
        run([ROOT / 'deployment/continuous_policy.py'])
    else:
        verify_records(json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))['files'])
        verify_records(json.loads((ROOT / 'assets.json').read_text(encoding='utf-8'))['files'])
        output = a.output.resolve()
        if a.command == 'train':
            if output.exists():
                raise FileExistsError('Choose a new training output directory')
            cmd = [STAGE / 'reproduce_selected.py', '--seed', a.seed, '--output', output]
            if a.print_only:
                cmd.append('--print-only')
            run(cmd)
        else:
            if output.with_suffix('.json').exists() or output.with_suffix('.csv').exists():
                raise FileExistsError('Choose a new evaluation output prefix')
            run([STAGE / 'train.py', 'evaluate', STAGE / f'results/final_selection/models/cql_seed{a.seed}.pt',
                 '--split', a.split, '--output', output])


if __name__ == '__main__':
    main()
