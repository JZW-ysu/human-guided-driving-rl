"""Standard-library verification; no training, inference or evaluation."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def check_record(item):
    path = ROOT / item['path']
    if not path.is_file():
        return f'Missing: {item["path"]}'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.stat().st_size != item['bytes'] or digest != item['sha256']:
        return f'Changed: {item["path"]}'
    return None


def check_results():
    stage = ROOT / 'stages/01_offline_baseline'
    with (stage / 'results/evaluation_test/summary.csv').open(encoding='utf-8', newline='') as stream:
        rows = {row['run']: row for row in csv.DictReader(stream)}
    expected = {
        'bc_seed0': (23, 50, 30), 'bc_seed1': (18, 54, 31), 'bc_seed2': (39, 29, 35),
        'cql_seed0': (1, 80, 22), 'cql_seed1': (2, 77, 24), 'cql_seed2': (10, 68, 25),
        'current_speed': (28, 48, 27), 'recorded_target_speed': (80, 1, 22),
    }
    if set(rows) != set(expected):
        raise ValueError('Baseline summary experiment list changed.')
    for name, counts in expected.items():
        row = rows[name]
        actual = tuple(int(row[key]) for key in ('success_count', 'collision_count', 'timeout_count'))
        if actual != counts or sum(actual) != int(row['episodes']) or int(row['episodes']) != 103:
            raise ValueError(f'Baseline episode counts changed: {name}')
        for count, metric in zip(counts, ('success_rate', 'collision_rate', 'timeout_rate')):
            if abs(float(row[metric]) - count / 103) > 1e-12:
                raise ValueError(f'Baseline rate mismatch: {name}/{metric}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracked-only', action='store_true', help='CI check without large Release payloads')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'repository_manifest.json').read_text(encoding='utf-8'))
    records = list(manifest['tracked_files'])
    if not args.tracked_only:
        records += manifest['asset_files']
    problems = [problem for item in records if (problem := check_record(item))]
    for item in manifest['tracked_files']:
        path = ROOT / item['path']
        if not path.is_file():
            continue
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=item['path'])
        elif path.suffix == '.md':
            for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
                url = urlsplit(link.strip('<>'))
                if not url.scheme and url.path and not (path.parent / unquote(url.path)).exists():
                    problems.append(f'Broken local link in {item["path"]}: {link}')
    check_results()
    if problems:
        raise SystemExit('\n'.join(problems))
    mode = 'tracked files only' if args.tracked_only else 'tracked files and Release payloads'
    print(f'OK: {len(records)} files verified ({mode}); syntax, document links and baseline counts checked.')
    print('No training, inference or evaluation executed.')


if __name__ == '__main__':
    main()
