"""Restore pinned Stage 3 payloads without overwriting code or changed files."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_destination(root, relative):
    rel = PurePosixPath(relative)
    if not relative or rel.is_absolute() or '..' in rel.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'Unsafe asset path: {relative}')
    root = Path(root).resolve()
    target = root.joinpath(*rel.parts).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError(f'Asset escapes destination: {relative}')
    return target


def restore_archive(archive, root, spec):
    archive, root = Path(archive), Path(root).resolve()
    if sha256_file(archive) != spec['archive_sha256']:
        raise ValueError('Archive SHA256 mismatch; use the pinned Stage 3 complete ZIP.')
    targets = []
    for item in spec['files']:
        target = safe_destination(root, item['path'])
        if target.exists():
            if not target.is_file() or sha256_file(target) != item['sha256']:
                raise ValueError(f'Refusing to overwrite changed file: {item["path"]}')
        targets.append((item, target))
    restored = 0
    with zipfile.ZipFile(archive) as bundle:
        # Check all selected archive members before extracting any of them.
        for item, _ in targets:
            with bundle.open(item['archive_member']) as stream:
                digest = hashlib.sha256()
                size = 0
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
                    size += len(chunk)
            if size != item['bytes'] or digest.hexdigest() != item['sha256']:
                raise ValueError(f'Archive member mismatch: {item["archive_member"]}')
        for item, target in targets:
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=target.name + '.', suffix='.part', dir=target.parent)
            temporary = Path(temporary)
            try:
                with os.fdopen(fd, 'wb') as output, bundle.open(item['archive_member']) as source:
                    shutil.copyfileobj(source, output)
                if sha256_file(temporary) != item['sha256']:
                    raise ValueError(f'Extracted file mismatch: {item["path"]}')
                # Exclusive create protects a file added during restoration.
                with target.open('xb') as output, temporary.open('rb') as source:
                    try:
                        shutil.copyfileobj(source, output)
                    except BaseException:
                        output.close()
                        target.unlink(missing_ok=True)
                        raise
                restored += 1
            finally:
                temporary.unlink(missing_ok=True)
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-zip', type=Path, help='Use a local complete ZIP without network access')
    args = parser.parse_args()
    spec = json.loads((ROOT / 'assets.json').read_text(encoding='utf-8'))
    archive = args.from_zip
    if archive is None:
        archive = ROOT / '.cache' / spec['archive_name']
        if not archive.exists() or sha256_file(archive) != spec['archive_sha256']:
            archive.parent.mkdir(parents=True, exist_ok=True)
            partial = archive.with_suffix('.zip.part')
            print(f'Downloading {spec["url"]}', flush=True)
            try:
                request = urllib.request.Request(spec['url'], headers={'User-Agent': 'human-guided-driving-rl'})
                with urllib.request.urlopen(request, timeout=60) as source, partial.open('wb') as output:
                    shutil.copyfileobj(source, output)
                if sha256_file(partial) != spec['archive_sha256']:
                    raise ValueError('Downloaded archive SHA256 mismatch.')
                partial.replace(archive)
            finally:
                partial.unlink(missing_ok=True)
    restored = restore_archive(archive, ROOT, spec)
    print(f'OK: {len(spec["files"])} payload files verified; {restored} restored.')
    print('No training or evaluation executed. Next: python run.py verify --with-data')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit(f'Asset restoration failed: {error}') from error
