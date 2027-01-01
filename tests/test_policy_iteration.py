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

    def test_todd_filter_schedule_and_legacy_pickle(self):
        from helper import _to_todd_search
        self.assertTrue(_to_todd_search({"skip_tohpe_only": True}).skip_tohpe_only)
        mode = ModeDao.from_dict({"todd": {"skip_tohpe_only": True}})
        config = native.PolicyConfig(**pickle.loads(pickle.dumps(mode)).policy_kwargs(depth=10))
        self.assertTrue(pickle.loads(pickle.dumps(config)).todd.skip_tohpe_only)
        original = native.ToddSearch().__getstate__()
        self.assertEqual(len(original), 4)
        for state in (original, original + (native.SamplingBudget(),)):
            search = native.ToddSearch.__new__(native.ToddSearch)
            search.__setstate__(state)
            self.assertFalse(search.skip_tohpe_only)

    def test_todd_filter_preserves_mixed_buckets_and_hard_cap(self):
        path = ROOT / "data/init_npy/gf_mult_Vandaele_wo_ancilla/gf2^5_520.npy"
        m = native.Matrix.from_numpy(np.load(path))
        cfg = native.PolicyConfig()
        cfg.todd.buckets = native.ZBucketSearch(128, 128, 0, 0, 128)
        base = native.policy_iteration(m, cfg, 71)
        self.assertEqual(base.stats.todd_skipped, 0)
        cfg.todd.skip_tohpe_only = True
        filtered = native.policy_iteration(m, cfg, 71)
        self.assertEqual(filtered.stats.z_researched, 128)
        self.assertGreater(filtered.stats.todd_skipped, 0)
        self.assertGreater(filtered.stats.accepted_todd, 0)
        self.assertLess(filtered.stats.evaluated, base.stats.evaluated)
        self.assertEqual(filtered.stats.accepted_tohpe, base.stats.accepted_tohpe)
        self.assertEqual(filtered.stats.mean_basis, base.stats.mean_basis)
        self.assertEqual(filtered.stats.todd_screened, 0)  # small width, full solve
        for state in filtered.states:
            np.testing.assert_array_equal(native.Tensor3D(m).to_numpy(), native.Tensor3D(state).to_numpy())

    def test_threaded_screen_and_filter(self):
        def run(job):
            n, skip = job
            arr = np.random.default_rng(710).integers(0, 2, size=(26, n), dtype=np.uint8)
            arr[:7] = 0
            arr[:7, :3] = (np.arange(1, 8)[:, None] >> np.arange(3)) & 1
            matrix = native.Matrix.from_numpy(arr)
            config = native.PolicyConfig()
            config.todd = native.ToddSearch(
                buckets=native.ZBucketSearch(256, 256, 0.3, 0.3, 256),
                skip_tohpe_only=skip,
            )
            result = native.policy_iteration(matrix, config, 71)
            stats = pickle.loads(pickle.dumps(result.stats))
            self.assertGreater(stats.todd_screened, 0)
            self.assertEqual(stats.z_researched, 256)
            self.assertEqual(stats.todd_skipped, 256 if skip else 0)
            self.assertEqual(stats.accepted_todd == 0, skip)
            self.assertGreater(stats.accepted_tohpe, 0)
            return stats.todd_screened, fingerprint(result)

        jobs = [(n, skip) for n in (30, 96) for skip in (False, True)]
        expected = list(map(run, jobs))
        with ThreadPoolExecutor(4) as workers:
            self.assertEqual(list(workers.map(run, jobs * 5)), expected * 5)

    def test_legacy_disabled_source_only(self):
        legacy = native.TohpePrefixSearch()
        native.PolicyConfig(tohpeprefix=legacy)
        legacy.pool.keep = 1
        with self.assertRaises(ValueError):
            native.PolicyConfig(tohpeprefix=legacy)

    def test_legacy_grouped_policy_and_profile(self):
        import mcts_dao
        from scripts.optimization_core import mcts_dao as core_dao

        disabled = {"pool": {"keep": 0, "reserve": 0}}
        for dao in (mcts_dao, core_dao):
            with self.subTest(runner=dao.__name__):
                for source in (disabled, [(100, native.TohpePrefixSearch()), (50, disabled)]):
                    mode = dao.ModeDao.from_dict({"tohpeprefix": source})
                    self.assertNotIn("tohpeprefix", mode.policy_kwargs(depth=10))
                for pool in ({"keep": 1}, {"keep": 0, "reserve": 1}):
                    with self.assertRaisesRegex(ValueError, "removed TOHPEprefix"):
                        dao.ModeDao.from_dict({"tohpeprefix": [(100, disabled), (50, {"pool": pool})]})
                profile = dao.Path._format_policy_profile("legacy", (), [], [])
                self.assertIn("target_red:1..any", profile)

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

    def test_randomize_tohpe_ties_is_seeded_and_preserves_reduction(self):
        config = native.PolicyConfig()
        config.todd.pool.keep = 0
        config.tohpe.sampling = native.SamplingBudget(-1, 0, 0, 2)
        config.tohpe.z_choices = 1
        for mode in (0, 1, 4, 20):
            def run(seed):
                result = native.policy_iteration(self.matrix, config, seed, 0, mode)
                return fingerprint(result), result.chosen[0].reduction

            config.tohpe.randomize_ties = False
            original = [run(i) for i in range(10)]
            self.assertEqual(len(set(original)), 1)
            config.tohpe.randomize_ties = True
            randomized = [run(i) for i in range(10)]
            self.assertGreater(len(set(randomized)), 1)
            self.assertEqual({r for _, r in randomized}, {original[0][1]})
            with ThreadPoolExecutor(4) as workers:
                self.assertEqual(list(workers.map(run, range(10))), randomized)

    @staticmethod
    def plateau():
        path = ROOT / "data/init_npy/gf_mult_Vandaele_wo_ancilla/gf2^5_520.npy"
        m = native.Matrix.from_numpy(np.load(path))
        c = native.PolicyConfig()
        c.todd.buckets = native.ZBucketSearch(64, 64, 0, 0, 64)
        for _ in range(3):
            m = native.policy_iteration(m, c, 37, 0).states[0]
        c.todd.buckets = native.ZBucketSearch(4, 4, 0, 0, 4)
        return m, c

    def test_escape_only_on_failure_and_best_rank_first(self):
        m, c = self.plateau()
        self.assertFalse(native.policy_iteration(m, c, 35, 0).states)
        c.pool.neutral_trials = 6
        failed = native.policy_iteration(m, c, 3, 0)
        self.assertEqual(failed.neutral_trials, 6)
        self.assertFalse(failed.states)
        self.assertFalse(failed.neutral_states)
        c.selection.count = 5
        result = native.policy_iteration(m, c, 35, 0)
        self.assertEqual([x.rows for x in result.states], [71, 72])
        self.assertEqual(result.stats.z_researched, 4 + result.neutral_z_researched)
        self.assertLessEqual(result.neutral_trials, 6)
        self.assertEqual(result.neutral_trials, 1)
        self.assertEqual(len(result.neutral_states), 1)
        for state, action in zip(result.states, result.chosen):
            self.assertEqual(action.reduction, m.rows - state.rows)
            np.testing.assert_array_equal(native.Tensor3D(m).to_numpy(), native.Tensor3D(state).to_numpy())
        c.selection.count = 1
        self.assertEqual(native.policy_iteration(m, c, 35, 0).states[0], result.states[0])
        c.todd.buckets = native.ZBucketSearch(64, 64, 0, 0, 64)
        direct = native.policy_iteration(m, c, 35, 0)
        self.assertTrue(direct.states)
        self.assertEqual(direct.neutral_trials, 0)
        c.pool.neutral_trials = 0
        self.assertEqual(fingerprint(direct), fingerprint(native.policy_iteration(m, c, 35, 0)))

    def test_sequential_escape_depth_and_history(self):
        m, c = self.plateau()
        c.pool = native.ActionPool(neutral_trials=3, neutral_pool=16)
        short = native.policy_iteration(m, c, 63, 0)
        self.assertEqual(short.neutral_trials, 3)
        self.assertFalse(short.states)
        c.pool.neutral_trials = 4
        result = native.policy_iteration(m, c, 63, 0)
        self.assertEqual(result.neutral_trials, 4)
        self.assertGreater(result.neutral_revisits, 0)
        self.assertEqual(result.neutral_z_researched, 4 * 4)
        self.assertEqual(result.stats.z_researched, 5 * 4)
        self.assertEqual([x.rows for x in result.states], [71])
        self.assertEqual(len(result.neutral_states), 4)
        self.assertEqual([a.reduction for a in result.neutral_actions], [0] * 4)
        path = [m] + result.neutral_states
        self.assertEqual(len({tuple(sorted(map(bytes, x.to_numpy()))) for x in path}), len(path))
        for mid in result.neutral_states:
            self.assertEqual(mid.rows, m.rows)
            np.testing.assert_array_equal(native.Tensor3D(m).to_numpy(), native.Tensor3D(mid).to_numpy())
        # Extra budget should never change an already successful walk.
        c.pool.neutral_trials = 8
        longer = native.policy_iteration(m, c, 63, 0)
        self.assertEqual(longer.neutral_states, result.neutral_states)
        self.assertEqual(longer.states, result.states)
        self.assertEqual(longer.neutral_trials, 4)

    def test_one_slot_can_continue_or_stop_on_inverse(self):
        m, c = self.plateau()
        c.pool = native.ActionPool(neutral_trials=4, neutral_pool=1)
        result = native.policy_iteration(m, c, 86, 0)
        self.assertEqual(result.neutral_trials, 4)
        self.assertTrue(result.states)
        blocked = native.policy_iteration(m, c, 17, 0)
        self.assertEqual(blocked.neutral_trials, 1)
        self.assertEqual(blocked.neutral_revisits, 1)
        self.assertFalse(blocked.states)

    def test_neutral_scoring_and_schedule(self):
        m, c = self.plateau()
        c.pool = native.ActionPool(neutral_trials=6)
        c.scores.exploration = native.PolicyProgram([0], [native.policy_knob_names().index("dim")], [], 0, 1)
        c.scores.final = native.PolicyProgram([0], [native.policy_knob_names().index("pool_size")], [], 0, 2)
        result = native.policy_iteration(m, pickle.loads(pickle.dumps(c)), 13, 0)
        self.assertEqual(len(result.neutral_actions), 3)
        for action in result.neutral_actions:
            self.assertEqual(action.reduction, 0)
            self.assertEqual(action.pool_score, action.basis_dim)
            self.assertEqual(action.final_score, action.pool_size)
        with self.assertRaises(ValueError):
            native.ActionPool(neutral_trials=-1)
        mode = ModeDao.from_dict({
            "pool": {"neutral_trials": 3, "neutral_pool": 8},
            "tohpe": {"randomize_ties": True},
        })
        cfg = native.PolicyConfig(**pickle.loads(pickle.dumps(mode)).policy_kwargs(depth=1207))
        self.assertTrue(cfg.tohpe.randomize_ties)
        self.assertEqual((cfg.pool.neutral_trials, cfg.pool.neutral_pool), (3, 8))
        self.assertEqual(native.ActionPool().__getstate__(), (16,))
        self.assertEqual(len(native.TohpeSearch().__getstate__()), 5)

    def test_threaded_neutral_replay_and_schedule(self):
        from helper import BaseEvaluator, Dao
        evaluator = BaseEvaluator.__new__(BaseEvaluator)
        evaluator.dao = Dao()
        evaluator.set_action_pool([100, 80], [native.ActionPool(24), native.ActionPool(16)])
        evaluator.set_neutral_escape(trials=3, pool=8)
        for rank, size in [(90, 24), (75, 16)]:
            pool = evaluator.dao.policy_config_at(rank).pool
            self.assertEqual((pool.final_size, pool.neutral_trials, pool.neutral_pool), (size, 3, 8))
        m, c = self.plateau()
        c.pool = evaluator.dao.policy_config_at(m.rows).pool

        def run(seed):
            r = native.policy_iteration(m, c, seed, 0)
            self.assertLessEqual(r.neutral_trials, 3)
            return r.neutral_trials, fingerprint(r)

        seeds = [1, 2, 35, 37, 52, 62]
        reference = list(map(run, seeds))
        self.assertTrue(any(states for _, states in reference))
        with ThreadPoolExecutor(4) as workers:
            self.assertEqual(list(workers.map(run, seeds * 3)), reference * 3)
