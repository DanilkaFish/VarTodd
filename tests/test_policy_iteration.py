"""Python boundary and independent threaded calls to policy_iteration."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "the_latest_version"))

from node import _ext as native
from mcts_dao import ModeDao
import numpy as np


def fingerprint(result):
    return tuple(state.to_numpy().tobytes() for state in result.states)


class TestPolicyIteration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "data/init_npy/gf_mult_Vandaele_wo_ancilla/gf2^4_410.npy"
        cls.matrix = native.Matrix.from_numpy(np.load(path))

    def test_independent_threaded_replay(self):
        def run(seed):
            config = native.PolicyConfig()
            config.selection = native.ActionSelection(6, "softmax", 1)
            config.todd.buckets = native.ZBucketSearch(12, 12, 0.35, 0.1, 12)
            result = native.policy_iteration(self.matrix, config, seed, 0)
            self.assertEqual(result.stats.z_researched, 12)
            return fingerprint(result)

        seeds = list(range(8))
        serial = list(map(run, seeds))
        self.assertGreater(len(set(serial)), 1)
        with ThreadPoolExecutor(max_workers=6) as workers:
            self.assertEqual(list(workers.map(run, seeds * 3)), serial * 3)

    def test_mode_switch_retains_permission_to_build_todd(self):
        config = native.PolicyConfig()
        config.todd.buckets.limit_bucket = 8
        data = native.MatrixWithData(self.matrix, True, 20)
        switched = native.policy_iteration(data, config, 37, 0)
        fresh = native.policy_iteration(self.matrix, config, 37, 0)
        self.assertGreater(switched.stats.z_researched, 0)
        self.assertEqual(fingerprint(switched), fingerprint(fresh))

    def test_schedule_and_pickle_preserve_generation_settings(self):
        mode = ModeDao.from_dict({
            "tohpe": {"target_min_red": 3, "target_max_red": 5},
            "todd": {"buckets": {"limit_bucket": 8, "temperature": 0.35, "random_fraction": 0.1}},
        })
        config = native.PolicyConfig(**pickle.loads(pickle.dumps(mode)).policy_kwargs(depth=10))
        config = pickle.loads(pickle.dumps(config))
        self.assertFalse(hasattr(config, "tohpeprefix"))
        self.assertFalse(hasattr(config.todd, "tohpe_sampling"))
        self.assertEqual((config.tohpe.target_min_red, config.tohpe.target_max_red), (3, 5))
        self.assertEqual(config.todd.buckets.limit_bucket, 8)
        self.assertAlmostEqual(config.todd.buckets.temperature, 0.35)
        self.assertAlmostEqual(config.todd.buckets.random_fraction, 0.1)

    def test_legacy_disabled_source_only(self):
        legacy = native.TohpePrefixSearch()
        native.PolicyConfig(tohpeprefix=legacy)
        legacy.pool.keep = 1
        with self.assertRaises(ValueError):
            native.PolicyConfig(tohpeprefix=legacy)

    def test_invalid_score_count_survives_pickle(self):
        config = native.PolicyConfig()
        config.todd.buckets.limit_bucket = 8
        # exp(100) overflows a 32-bit float.
        config.scores.exploration = native.PolicyProgram([1, 12], [0, 0], [100], 0, 0)
        result = native.policy_iteration(self.matrix, config, 37, 0)
        stats = pickle.loads(pickle.dumps(result.stats))
        self.assertGreater(stats.accepted, 0)
        self.assertEqual(stats.nonfinite_score_count, stats.accepted)
        self.assertTrue(np.isfinite(stats.mean_score))
