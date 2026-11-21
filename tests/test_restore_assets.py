"""Boundary tests for ZIP input and protecting existing experiments."""
from pathlib import Path
import hashlib
import importlib.util
import tempfile
import unittest
import zipfile

MODULE = Path(__file__).resolve().parents[1] / 'scripts/restore_assets.py'
spec = importlib.util.spec_from_file_location('restore_assets', MODULE)
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / 'example.zip'
        self.destination = self.root / 'repo'
        self.destination.mkdir()
        content = b'original payload'
        with zipfile.ZipFile(self.archive, 'w') as bundle:
            bundle.writestr('bundle/data.bin', content)
            bundle.writestr('bundle/code.py', b'do not overwrite code')
        self.spec = {'archive_sha256': restore.sha256_file(self.archive), 'files': [
            {'path': 'data/data.bin', 'archive_member': 'bundle/data.bin', 'bytes': len(content),
             'sha256': hashlib.sha256(content).hexdigest()}]}

    def test_selective_and_idempotent(self):
        (self.destination / 'code.py').write_text('local code', encoding='utf-8')
        self.assertEqual(restore.restore_archive(self.archive, self.destination, self.spec), 1)
        self.assertEqual(restore.restore_archive(self.archive, self.destination, self.spec), 0)
        self.assertEqual((self.destination / 'code.py').read_text(encoding='utf-8'), 'local code')
        self.assertEqual((self.destination / 'data/data.bin').read_bytes(), b'original payload')

    def test_archive_hash_rejected_before_writing(self):
        self.spec['archive_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            restore.restore_archive(self.archive, self.destination, self.spec)
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_changed_local_file_preserved(self):
        path = self.destination / 'data/data.bin'
        path.parent.mkdir()
        path.write_bytes(b'new research result')
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            restore.restore_archive(self.archive, self.destination, self.spec)
        self.assertEqual(path.read_bytes(), b'new research result')

    def test_bad_member_rejected_before_writing(self):
        self.spec['files'][0]['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'member mismatch'):
            restore.restore_archive(self.archive, self.destination, self.spec)
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_traversal_and_windows_paths_rejected(self):
        for name in ('../escape.bin', '/absolute', 'C:/absolute', 'a\\escape', 'a/../../escape', '.'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                restore.safe_destination(self.destination, name)


if __name__ == '__main__':
    unittest.main()
