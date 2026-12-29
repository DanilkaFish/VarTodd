# Ancilla-free binary-field multipliers

From the VarTodd root, specify all nonzero exponents in descending order.
For example, these commands check and generate the multiplier for x⁵ + x² + 1.

```sh
python scripts/verify_gf.py --powers 5 2 0 --pair 0x05 0x17
python scripts/gf_vandaele_wo_anc_generation/gf2_decomposition.py 5 2 0
python scripts/verify_gf.py 'gf2^5_520.npy' --powers 5 2 0
```

Generation requires NumPy. Verification also requires SymPy.
The first command tests the Boolean circuit before conversion. The second
writes the parity matrix in the current directory. The last checks its
signature against the verified circuit.

See [the verification notes](../../tests/data/gf_multipliers.md) for the
basis-pair argument and the benchmark suite. The recursive construction
follows [Vandaele et al.](https://quantum-journal.org/papers/q-2025-09-16-1860/).
