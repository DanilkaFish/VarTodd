"""High-Z TODD search adapted from GigaEvo’s expensive GF starter."""

from collections.abc import Iterable

import numpy as np
from helper import (
    INITIAL_RANK, TARGET_FINAL_RANK, ActionPool, ActionSelection, BaseEvaluator,
    PolicyScores, SamplingBudget, SourcePool, ToddSearch, TohpeSearch,
    ZBucketSearch, policy,
)
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.algorithms.soo.nonconvex.pattern import PatternSearch
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize

SOURCE_REGIME = "todd"
OPTIMIZER_FAMILY = "pymoo_de_pattern_high_z_todd"
# Every active TODD step explores at least this many buckets, subject to the hard cap.
Z_MIN_BUCKETS = 64
# Budget shape. TODD is scheduled from the upper third (TODD_ONSET_RANK),
# so every evaluation pays its setup and bucket research -- far more than the
# TOHPE-only starters. Fewer, heavier evaluations, with the larger share spent
# in the reopened tail where the deeper z research decides the final rank.
SCOUT_EVALS = 100
RESTART_EVALS = 90
N_RESTARTS = 2
SEEDS = (71, 73)
RANK_SPAN = max(1, INITIAL_RANK - TARGET_FINAL_RANK)
# TODD earns its setup cost above the frontier, so it is scheduled from
# the upper third of the descent instead of being gated behind the scout.
TODD_ONSET_RANK = INITIAL_RANK - round(0.30 * RANK_SPAN)
REOPEN_MARGIN = max(6, round(0.1 * RANK_SPAN))
MAX_DEPTH = max(500, RANK_SPAN + 64)


@policy.exploration
def explore_score(k, p, fn):
    return fn.log(1.0 + k.bucket / 10.0) * p.w(0) + (k.red / 6.0) * p.w(1) + k.ndim * p.w(2) + k.nyw * p.w(3)


@policy.final
def final_score(k, p, fn):
    return (k.red / 3.0) * p.w(0) + k.f_todd * p.w(1) + k.ntohpe * p.w(2) + (1.0 - k.nrank_red) * p.w(3)


def disabled_todd():
    return ToddSearch(SamplingBudget(0, 0, 0, 0), SourcePool(0, 0), 0, ZBucketSearch(0, 0, 0))


class Evaluator(BaseEvaluator):
    def real(self, lo, hi, group):
        return self.map_par(lambda x: lo + (hi - lo) * np.clip((float(x) + 1) / 2, 0, 1), group=group)

    def integer(self, lo, hi, group):
        return self.map_par(lambda x: int(round(lo + (hi - lo) * np.clip((float(x) + 1) / 2, 0, 1))), group=group)

    def policy_mapping(self):
        self.set_scores(PolicyScores(
            exploration=explore_score.bind([self.real(-3, 4.2, "scores") for _ in range(explore_score.n_params)]),
            final=final_score.bind([self.real(-3, 4.2, "scores") for _ in range(final_score.n_params)]),
        ))
        self.set_tohpe_search(TohpeSearch(
            SamplingBudget(self.integer(8, 40, "sampling"), self.integer(0, 20, "sampling"), 0, 2),
            SourcePool(self.integer(10, 26, "pool"), 2),
            z_choices=self.integer(4, 8, "z"),
            target_min_red=2, target_max_red=8))
        # limit_bucket is the hard per-step z cap; max_buckets the soft reserve
        # target; min_buckets a small guaranteed floor so easy early steps do not
        # pay for deep research. All three are distinct values.
        limit_bucket = self.integer(1000, 30000, "zcaps")
        max_buckets = self.integer(1000, 30000, "zcaps")
        todd = ToddSearch(
            SamplingBudget(self.integer(8, 32, "sampling_todd"), self.integer(0, 12, "sampling_todd"), 0, 2),
            SourcePool(self.integer(4, 12, "todd"), self.integer(1, 4, "todd")),
            self.integer(3, 7, "todd"),
            ZBucketSearch(Z_MIN_BUCKETS, max_buckets, limit_bucket=limit_bucket))
        self.set_todd_search(
            ranks=[INITIAL_RANK, TODD_ONSET_RANK],
            values=[disabled_todd(), todd],
        )
        self.set_action_pool(ActionPool(self.integer(16, 42, "pool")))
        self.set_action_selection(ActionSelection(self.integer(1, 2, "beam"), "softmax", self.real(0.05, 0.22, "beam")))

    def __call__(self, params: Iterable[float]) -> float:
        # Two seeds with a variance penalty: rewards a policy that is good AND
        # stable, so a single lucky descent cannot win the optimization.
        values = np.asarray(self.run(params, SEEDS), dtype=float)
        return float(values.min() + 0.02 * values.std())


class Problem(ElementwiseProblem):
    def __init__(self, evaluator):
        super().__init__(n_var=len(evaluator.extract_active()), n_obj=1, xl=-1.0, xu=1.0)
        self.evaluator = evaluator

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = self.evaluator(np.asarray(x, dtype=float))


def optimize(evaluator, algorithm, evaluations, seed):
    minimize(Problem(evaluator), algorithm,
             termination=("n_eval", evaluations), seed=seed, verbose=False)
    return np.asarray(evaluator.extract_active(), dtype=float)


def entrypoint():
    evaluator = Evaluator(path_name="init", fin_rank=TARGET_FINAL_RANK, max_depth=MAX_DEPTH)
    evaluator.select_parameter_groups("scores", "pool", "z", "sampling", "beam")
    xopt = optimize(evaluator, DE(pop_size=10, variant="DE/target-to-best/1/bin", CR=0.82, F=0.65), SCOUT_EVALS, 71)
    for i in range(N_RESTARTS):
        params = evaluator.set_up_new_init(0, rank_thr=evaluator.best_rank + REOPEN_MARGIN, xopt=xopt)
        if params is None:
            break
        evaluator.select_parameter_groups("scores", "todd", "zcaps", "sampling_todd", "beam")
        tail_x0 = np.clip(evaluator.extract_active(), -1, 1)
        xopt = optimize(evaluator, PatternSearch(x0=tail_x0, init_delta=0.16), RESTART_EVALS, 71 + 1 + i)
    return evaluator.get_best()


AUX_DESCRIPTION = "Two-seed DE scout with up to two PatternSearch restarts. Both TODD bucket caps range from 1,000 to 30,000."
