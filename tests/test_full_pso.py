import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts.base_search import full_optimizer_common as common, full_pso
from scripts.optimization_core.mcts_dao import Path as OptimizationPath


class _Optimizer:
    def __init__(self, **unused):
        pass

    def optimize(self, objective, **unused):
        costs = objective(np.asarray([[0.25]], dtype=float))
        return float(costs[0]), np.asarray([0.75], dtype=float)


class _Evaluator:
    def __init__(self):
        self.merged = []
        self.active_params = [0]

    def extract_active(self):
        return np.asarray([0.0], dtype=float)

    def merge_run_state_from(self, other):
        self.merged.append(other)


class FullPsoTests(unittest.TestCase):
    def test_path_band_reports_two_source_acceptance_and_pool_counts(self):
        group = {
            "start_rank": 10,
            "end_rank": 9,
            "steps": 1,
            "profile_id": "P1",
            "split_reasons": [],
            "red": [1.0],
            "red_max": [1.0],
            "basis_dim": [2.0],
            "accepted_tohpe": [3.0],
            "accepted_todd": [7.0],
            "researched_z": [11.0],
            "pool_size": [4.0],
            "pool_tohpe_size": [1.0],
            "pool_todd_size": [3.0],
        }

        text = OptimizationPath._format_band([group], 1)

        self.assertIn("src=H:3/T:7", text)
        self.assertIn("pool:4(H1/T3)", text)

    def test_robust_rank_cost_uses_best_rank_and_spread_penalty(self):
        ranks = [20, 20, 20, 20, 20, 40]

        self.assertAlmostEqual(
            common.robust_rank_cost(ranks),
            20.0 + 0.3 * np.std(ranks),
        )

    def test_evaluator_default_scoring_uses_four_seeds(self):
        self.assertEqual(len(full_pso.Evaluator.seeds), 4)

    def test_z_bucket_ranges_are_ordered_at_opposing_budget_extremes(self):
        for z_budget, z_research_budget, z_limit_budget in ((0.0, 1.0, 1.0), (1.0, 0.0, 0.0)):
            minimum, maximum, limit = common.z_bucket_ranges(
                z_budget, z_research_budget, z_limit_budget, buckets_space=1_000
            )

            self.assertLessEqual(minimum, maximum)
            self.assertLessEqual(maximum, limit)
            self.assertLessEqual(limit, 1_000)

    def test_z_bucket_ranges_cap_large_searches(self):
        minimum, maximum, limit = common.z_bucket_ranges(
            1.0, 1.0, 1.0, buckets_space=1_000_000
        )

        self.assertEqual(
            (minimum, maximum, limit),
            (
                common.Z_MIN_CAP,
                common.Z_MIN_CAP + common.Z_MAX_BUCKET_CAP - 1,
                common.Z_LIMIT_BUCKET_CAP,
            ),
        )

    def test_run_opt_uses_heavy_swarm_settings(self):
        captured = {}

        class CapturingOptimizer:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def optimize(self, objective, **unused):
                costs = objective(np.asarray([[0.25]], dtype=float))
                return float(costs[0]), np.asarray([0.75], dtype=float)

        evaluator = _Evaluator()
        local_evaluator = SimpleNamespace(x0=[-0.5], active_params=[0])
        archive = common.EliteArchive()
        with patch.object(full_pso.ps.single, "LocalBestPSO", CapturingOptimizer), \
             patch.object(common, "_score_position", return_value=(3.0, local_evaluator)):
            full_pso.run_opt(evaluator, 48, archive, phase=0)

        self.assertEqual(captured["n_particles"], 48)
        self.assertEqual(captured["options"], full_pso.PSO_OPTIONS)
        self.assertEqual(captured["velocity_clamp"], (-0.20, 0.20))
        self.assertEqual(captured["init_pos"].shape, (48, 1))
        self.assertEqual(len(archive), 1)

    def test_entrypoint_uses_heavy_restart_budget(self):
        calls = []
        path = SimpleNamespace(final_node=SimpleNamespace(state=SimpleNamespace(rows=80)))

        class EntrypointEvaluator:
            init_rank = 100
            best_paths = [path]

            def set_up_new_init(self, *unused, **unused_kw):
                return object()

            def get_best(self):
                return "best"

        def fake_run_opt(fun, num_eval, archive, label):
            calls.append((num_eval, label))
            return np.asarray([0.0], dtype=float)

        with patch.object(full_pso, "Evaluator", return_value=EntrypointEvaluator()), \
             patch.object(full_pso, "run_opt", side_effect=fake_run_opt):
            self.assertEqual(full_pso.entrypoint(object()), "best")

        self.assertEqual(calls, [(3600, 0), (3600, 1), (3600, 2)])

    def test_evaluator_call_retains_its_seed_set(self):
        evaluator = full_pso.Evaluator.__new__(full_pso.Evaluator)
        evaluator.evaluate = Mock(return_value=3.0)

        self.assertEqual(evaluator(np.asarray([0.0], dtype=float)), 3.0)
        evaluator.evaluate.assert_called_once_with(
            np.asarray([0.0], dtype=float),
            max_workers=1,
            seeds=evaluator.validation_seeds,
        )

    def test_run_opt_returns_pso_best_without_validation_candidates(self):
        evaluator = _Evaluator()
        local_evaluator = SimpleNamespace(x0=[-0.5], active_params=[0])
        with patch.object(full_pso.ps.single, "LocalBestPSO", _Optimizer), \
             patch.object(common, "_score_position", return_value=(3.0, local_evaluator)) as score:
            result = full_pso.run_opt(evaluator, 48, common.EliteArchive(), phase=0)

        self.assertEqual(score.call_count, 1)
        np.testing.assert_array_equal(result, np.asarray([0.75], dtype=float))
        self.assertEqual(evaluator.merged, [local_evaluator])


if __name__ == "__main__":
    unittest.main()
