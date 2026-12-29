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
