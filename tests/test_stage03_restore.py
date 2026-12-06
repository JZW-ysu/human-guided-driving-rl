"""Apply the archive boundary contract to the standalone Stage 3 restorer."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import test_restore_assets as boundaries

path = Path(__file__).resolve().parents[1] / 'stages/03_next_stage/restore_assets.py'
spec = importlib.util.spec_from_file_location('stage03_restore_assets', path)
stage03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage03)


class Stage03RestoreTests(boundaries.RestoreTests):
    def setUp(self):
        replacement = patch.object(boundaries, 'restore', stage03)
        replacement.start()
        self.addCleanup(replacement.stop)
        super().setUp()
