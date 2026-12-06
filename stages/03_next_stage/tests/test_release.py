"""Release contract checks; no training data or environment rollouts required."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class ActorContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        policy = module('final_policy', ROOT / 'deployment/continuous_policy.py')
        cls.policy = policy.load_policy(ROOT / 'deployment/continuous_cql_actor.pt')

    def test_frozen_outputs_and_physical_bounds(self):
        with np.load(ROOT / 'deployment/inference_verification.npz') as probe:
            actual = self.policy(probe['obs'])
            # Cross-platform tolerance; reference platform also checks exact equality.
            np.testing.assert_allclose(actual, probe['acceleration_mps2'], rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(actual, self.policy(probe['obs']))
            self.assertTrue(np.all(np.abs(actual) <= 4))
            self.assertGreater(len(np.unique(actual)), 9)

    def test_invalid_observations_rejected(self):
        for value in (np.zeros(93), np.full(94, np.nan), np.zeros((1, 1, 94))):
            with self.assertRaises(ValueError):
                self.policy(value)


if __name__ == '__main__':
    unittest.main()
