# Standalone GF runner

The source of truth is `gigaevo-core-vartodd/problems/vartodd_evo_gf`.
This directory is a standalone snapshot. Update shared behavior in GigaEvo first
and bring the corresponding changes here.

| Local files | GigaEvo source |
| --- | --- |
| `helper.py`, `mcts_dao.py`, `node.py`, `path_store.py`, `policy_expr/`, `validate.py` | Same relative paths |
| `todd.py` | Same beam search and deadline logic, without queue progress or checkpoint hooks |
| `initial_programs/todd_high_z_pattern.py` | `initial_programs_expensive/todd_high_z_pattern.py` |
| `initial_programs/wide_z_two_stage_descent.py` | `initial_programs_ultra_expensive/two_stage_wide_z.py` |
| Other initial programs | `initial_programs_sota375/` |

Keep `variant.py` local. It resolves `VARTODD_MATRIX_PATH`,
`VARTODD_TARGET_FINAL_RANK` and `VARTODD_DATA_PATH` without a launcher overlay.
Use a Python environment with NumPy, pymoo and the built VarTodd extension.
Add this directory to `PYTHONPATH` when importing the examples.

When checking parity, use the same matrix, rank target, parameters, depth and
seeds in both runners. Compare the per-seed ranks, winning seed and winning
matrix. Equal ranks alone can hide different search trajectories.

## Optional diversification and plateau escape

Existing programs keep deterministic TOHPE ties and zero escape trials.
Pass `randomize_ties=True` to an existing `TohpeSearch` to break equal
reduction ties using the matrix and run seed. The target band and score
priorities still apply.

For local escape only, call `self.set_neutral_escape(trials=4, pool=8)`
after `set_action_pool`. This preserves the current final-size schedule.
For rank-dependent budgets, use a scheduled
`ActionPool(final_size=42, neutral_trials=4, neutral_pool=8)`.
The local reservoir defaults to the trial count. Zero trials disable escape.

Only an empty positive search triggers escape. With `trials=4, pool=16`,
each stalled matrix supplies up to 16 sampled neutral moves. The engine
rejects every matrix already visited in this walk, including the starting
matrix, and deduplicates the remaining proposals. It scores them separately
with `red=0` and follows one move by final score, then exploration score,
then a seeded tie break.

After each move it searches the new matrix under the same generation limits.
It stops at the first improvement, when no fresh neutral move remains, or
after searching the fourth neutral successor. Only strict improvements
return, lowest row count first, with the usual beam width cap. The next
plateau starts with a fresh budget.

`Result.neutral_states` and `neutral_actions` contain the successful walk
in order, shared by all returned successors. They are empty for direct moves
and failed walks. `chosen` describes the final positive actions.
`neutral_trials` counts actual neutral steps even on failure and
`neutral_revisits` counts rejected proposals returning to a visited matrix.
`stats.z_researched` includes `neutral_z_researched`. The runner records
the successful walk and reduction as one `neutral_escape` edge.

## TODD bucket filtering

Use `ToddSearch(..., skip_tohpe_only=True)` to sample only buckets that add
at least one independent direction beyond the transformed TOHPE basis.
The default is `False`. A qualifying bucket still uses the full basis, so
combinations with TOHPE remain available. The test considers all possible
TOHPE actions even when the TOHPE sampler is disabled or has a small budget.
Skipping can remove useful reductions and neutral moves. Set a finite
`limit_bucket` since the soft stop can take longer to reach.

`stats.z_researched` includes every visited bucket. `stats.todd_screened`
counts buckets where a compact rank test proved the full solve unnecessary.
This exact optimization runs in either mode. `stats.todd_skipped` counts
buckets omitted by the optional filter after either the test or a full solve.
The counters can overlap.
