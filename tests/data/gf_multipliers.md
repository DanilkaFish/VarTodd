# Exact binary-field multiplier checks

Run `python tests/test_gf_multipliers.py -v` from the VarTodd root with
Python 3.10+, NumPy and SymPy. The tests require no network, native build, optimizer
or model access.

## Check a polynomial or matrix

Run these commands from the VarTodd root. The polynomial is specified by
its nonzero exponents, including both the leading term and the constant.
For example, `--powers 5 2 0` means $x^5+x^2+1$.

```sh
python scripts/verify_gf.py --powers 5 2 0 --pair 0x05 0x17

python scripts/verify_gf.py \
  "data/init_npy/gf_mult_Vandaele_wo_ancillas corrected/gf2^5_520.npy" \
  --powers 5 2 0

python scripts/verify_gf.py tests/data/gf_multipliers.npz \
  --key evolved_520 --powers 5 2 0 --pair 0x05 0x17
```

## Check the Boolean circuit first

SymPy checks irreducibility. The generator then returns Toffoli terms.
Each term reads a parity of A and a parity of B. If both are one, it
XORs its target mask into C. The simulator starts with C equal to zero.
For example, the five-bit command above gives `0x05 * 0x17 = 0x1`.

For every pair of bit positions i and j, the simulator multiplies inputs
`1 << i` and `1 << j`. SymPy independently computes the remainder of
$x^{i+j}$ modulo the supplied polynomial. Each control is linear in its
own operand, so the XOR of all gate contributions is bilinear. Agreement
on these $n^2$ pairs proves agreement for all operands. The gates only
XOR into C, so a nonzero initial target is preserved by XOR with the product.

The suite also regenerates all 20 corrected inputs and compares them
row for row with the stored matrices. Passing a matrix to the command
enables the additional check below, which also works for optimized outputs.

## Check a saved parity matrix

Each row of the binary matrix specifies a parity on the concatenated
registers A, B, C. Bit 0 is the constant coefficient of a polynomial.
Take one positive T phase per parity, with the parity computation uncomputed.
The test constructs diagonal Clifford corrections for this convention.

Let $w_i$, $w_{ij}$ and $w_{ijk}$ count the rows containing all the indexed
wires. In units of $\pi/4$, expanding each XOR as an integer polynomial gives

$$
F(x) = \sum_i w_i x_i - 2\sum_{i<j}w_{ij}x_ix_j
       + 4\sum_{i<j<k}w_{ijk}x_ix_jx_k \pmod 8.
$$

Terms of degree four and above vanish because their coefficients are
multiples of eight. The signature is $w_{ijk}\bmod 2$, including repeated
indices. The test checks every triple by fixing its smallest index and
computing the remaining slice with packed XORs. Permuting indices cannot
change the intersection count.

The verified circuit output bit k for basis pair i,j supplies the expected
signature for $(a_i,b_j,c_k)$ and its permutations. All other entries must
vanish. Primitivity is unnecessary.

The repeated-index checks imply even $w_i$ and $w_{ij}$. Applying
$S_i^{-w_i/2}$ and $CZ_{ij}^{w_{ij}/2}$ cancels the first two sums modulo
eight. The remaining phase is exactly $(-1)^{c\cdot(ab\bmod p)}$ on every
basis state. Conjugating the target register by Hadamards therefore gives
$|a,b,c\rangle \mapsto |a,b,c\oplus(ab\bmod p)\rangle$, including for nonzero
targets. Linearity extends the result to superpositions.

The returned S exponents are modulo four and the upper triangle contains the
CZ bits. This establishes a circuit construction from a parity matrix. A
separate gate list must still implement the stated register convention,
linear uncomputation and corrections. A matrix alone cannot certify that
those gates were actually applied.

## Data and coverage

The compressed archive contains binary arrays, one parity per row. Keys
use the exponent strings in the CASES table in `tests/test_gf_multipliers.py`. Matrix counts are
asserted separately from algebraic correctness.

- The test loads 19 corrected field inputs directly from
  `data/init_npy/gf_mult_Vandaele_wo_ancillas corrected`, checks each against its
  `input_*` fixture and verifies the installed matrix algebraically. The
  historical GF32 basis `3228320` is checked from its archived fixture.
  The fixtures come from the evolution workspace
  under `npy/gf2^*_vandaele_corrected.npy`. Source hashes were checked against
  `npy/vandaele_corrected_sources.json` at packaging. Twenty field inputs span
  degrees 3–16, 32, 64, 128 and 256, with two bases at degrees 3 and 32.
  The fix branch also includes `94320`, `3226310` and `3228310`. Their
  polynomials are reducible. Tests reject all three as field benchmarks.
- `fast_*` contains 16 saved FastTODD results. `evolved_*` contains 15
  VarTODD results including the degree-3 initial tuner. Each is the terminal
  matrix of path 0 in the selected run. The degree-32 FastTODD and VarTODD
  results use different moduli and are verified in their own bases.
- The eight Khoruzhii inputs are loaded directly from
  `data/init_npy/gf_mult_Khoruzhii_best`. The four `khor_*` outputs come from
  `docs/circuits/outputs` in the evolution workspace (8–10) and the first
  59-row state of `f59_flat0.txt` in the degree-5 broad beam run (low bit first).
- `legacy_*` contains the 16 faulty original inputs. Each must fail the full
  signature check and reproduce the referee's zero product. The corrected
  matrices are checked against the actual polynomial products.
- Coverage is limited to the arrays present. Published reference counts
  without matrix files are not certificates.

## Saved VarTODD paths

The first eight characters of each program identifier locate its saved
path in the evolution workspace. The corresponding fixture is selected by
the exponent string.

| Exponents | Program | Rows |
|---|---|---:|
| 310 | 35a331e8 | 29 |
| 520 | 43fa3dbe | 61 |
| 610 | 81d4c1bb | 79 |
| 710 | cf34aaf1 | 105 |
| 84320 | cc6b827a | 125 |
| 940 | 2beb7955 | 165 |
| 1030 | b44d99ea | 189 |
| 1120 | 1974d2b9 | 215 |
| 126410 | b3e8b51b | 241 |
| 134310 | 790cb537 | 293 |
| 148610 | b90d1536 | 323 |
| 1510 | 88645bcc | 357 |
| 1612310 | 71b2e8dc | 379 |
| 3228320 | 03dcbb0e | 1123 |
| 644310 | 483aec00 | 3409 |
