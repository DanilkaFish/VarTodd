# Ancilla-free binary-field multipliers

Run the Boolean circuit tests from the VarTodd root with NumPy and SymPy.

```sh
python scripts/gf_vandaele_wo_anc_generation/test_gf2.py -v
```

The tests use the raw `ccz_list` from `gf_mult_synt`. Each triple contains
two control masks and a target mask. In the Toffoli interpretation the
target is XORed into C when both controls are odd. For inputs $x^i$ and
$x^j$, the controls are just `left[i]` and `right[j]`. The test compares the
output with $x^{i+j}$ reduced by SymPy. Bilinearity makes these basis pairs
sufficient for all inputs. No saved matrices or parity conversion are needed.

## Check one polynomial or a saved matrix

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
