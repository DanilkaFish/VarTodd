"""Verify generated Boolean Toffoli circuits before converting them to parities.

    python scripts/verify_gf.py --powers 5 2 0 --pair 0x05 0x17
    python scripts/verify_gf.py matrix.npy --powers 5 2 0

Requires NumPy and SymPy. Bit i represents the coefficient of x^i.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import sympy as sp

if __package__:
    from .gf_vandaele_wo_anc_generation import gf2_decomposition as generator
else:
    from gf_vandaele_wo_anc_generation import gf2_decomposition as generator


def check_polynomial(powers):
    """Build the independent reference polynomial over GF(2)."""
    if not powers or powers[0] < 2 or powers[-1] != 0:
        raise ValueError("expected degree at least two and constant term 1")
    if any(a <= b for a, b in zip(powers, powers[1:])):
        raise ValueError("list each exponent once, in descending order")
    x = sp.Symbol("x")
    modulus = sp.Poly(sum(x**i for i in powers), x, modulus=2)
    if not modulus.is_irreducible:
        raise ValueError(f"reducible polynomial: {modulus.as_expr()}")
    return modulus


def mask(bits):
    return int.from_bytes(np.packbits(bits, bitorder="little"), "little")


def simulate(gates, a, b, c=0):
    """Each gate has two parity controls and an XOR mask on the target."""
    for left, right, target in gates:
        control_a = (a & left).bit_count() % 2
        control_b = (b & right).bit_count() % 2
        if control_a and control_b:
            c ^= target
    return c


def check_gates(gates, modulus):
    """Check all n² basis pairs. Bilinearity then covers arbitrary a and b."""
    n = modulus.degree()
    # Basis inputs x^i and x^j have product x^(i+j). Only 2n-1 distinct
    # remainders are needed. SymPy performs the polynomial division.
    expected = []
    for degree in range(2 * n - 1):
        monomial = sp.Poly.from_list([1] + [0] * degree, modulus.gen, modulus=2)
        remainder = monomial % modulus
        expected.append(sum(1 << k for (k,), bit in remainder.terms() if bit))

    products = np.empty((n, n, n), dtype=np.uint8)
    for i in range(n):
        a = 1 << i
        # Gates with a false first control cannot affect any b.
        active = [gate for gate in gates if gate[0] & a]
        for j in range(n):
            b = 1 << j
            actual = simulate(active, a, b)
            if actual != expected[i + j]:
                raise AssertionError(
                    f"Toffoli circuit: {a:#x} * {b:#x} gave {actual:#x}, "
                    f"expected {expected[i + j]:#x}"
                )
            products[i, j] = [(actual >> k) & 1 for k in range(n)]
    return products


@lru_cache(maxsize=1)
def verified_circuit(powers):
    """Generate first, simulate the Boolean circuit, then allow parity checks."""
    modulus = check_polynomial(powers)
    n = modulus.degree()
    coefficients = [int(i in powers) for i in range(n + 1)]
    terms = generator.gf_mult_synt(coefficients)
    gates = [(mask(left), mask(right), mask(target)) for left, right, target in terms]
    products = check_gates(gates, modulus)
    return gates, products, terms


def generated_parities(terms):
    rows = generator.toffoli_to_parity(terms)
    return np.array(generator.keep_odd_frequency_vectors(rows), dtype=bool)


def expected_slice(i, n, basis):
    """Expected S[i,j,k] for j,k >= i, with wires ordered A, B, C."""
    expected = np.zeros((3 * n, 3 * n), dtype=np.uint8)
    if i < n:
        # With A_i fixed, entry (B_j, C_k) is [x^k](x^(i+j) mod p).
        B = slice(n, 2 * n)
        C = slice(2 * n, 3 * n)
        products = basis[i]
        expected[B, C] = products
        expected[C, B] = products.T
    # If i is in B or C, no remaining triple can contain an A wire.
    return expected[i:, i:]


def observed_slice(rows, packed, i):
    """Compute S[i,j,k] = sum_r M[r,i] M[r,j] M[r,k] mod 2."""
    contains_i = rows[:, i]
    selected = rows[contains_i, i:]
    masks = packed[contains_i]
    # Keep integer counts for the Clifford corrections before reducing mod 2.
    overlaps = selected.sum(axis=0)
    # For each j, XOR rows containing i and j to compute every k at once.
    # Packing simply lets one XOR process eight wires at a time.
    result = np.empty((selected.shape[1], packed.shape[1]), dtype=np.uint8)
    for j, contains_j in enumerate(selected.T):
        result[j] = np.bitwise_xor.reduce(masks[contains_j], axis=0)
    return np.unpackbits(result, axis=1)[:, i:rows.shape[1]], overlaps


def clifford_corrections(overlaps):
    """Cancel the linear and quadratic phase coefficients modulo eight."""
    # A parity contributes +1 per wire and -2 per pair in units of pi/4.
    # Repeated signature indices guarantee even weights and pair counts.
    weights = overlaps.diagonal()
    s_powers = -(weights // 2) % 4       # S adds 2
    cz_pairs = np.triu((overlaps // 2) % 2, k=1)  # CZ adds 4
    return s_powers, cz_pairs


def verify(matrix, powers):
    """Check every signature entry and return the required S and CZ corrections."""
    _, basis, _ = verified_circuit(tuple(powers))
    n = powers[0]
    if matrix.ndim != 2 or matrix.shape[1] != 3 * n or not len(matrix):
        raise ValueError(f"expected a nonempty matrix with {3*n} columns")
    if not np.array_equal(matrix, matrix.astype(bool)):
        raise ValueError("matrix entries must be zero or one")
    rows = matrix.astype(bool, copy=False)
    packed = np.packbits(rows, axis=1)
    overlaps = np.zeros((3 * n, 3 * n), dtype=np.int64)

    # The signature is symmetric. Fix the smallest index i of each triple.
    for i in range(3 * n):
        expected = expected_slice(i, n, basis)
        actual, pair_counts = observed_slice(rows, packed, i)
        overlaps[i, i:] = pair_counts
        if not np.array_equal(actual, expected):
            j, k = np.argwhere(actual != expected)[0]
            wires = (i, i + j, i + k)
            labels = ", ".join(f"{'abc'[w // n]}{w % n}" for w in wires)
            raise AssertionError(
                f"signature[{labels}] = {actual[j, k]}, expected {expected[j, k]}"
            )
    return clifford_corrections(overlaps)


def coefficients(value, width):
    """Bit i is the coefficient of x^i. For example, 5 represents 1 + x²."""
    return [(value >> i) & 1 for i in range(width)]


def product(matrix, a, b):
    """Compute Cᵀ ((A a) ⊙ (B b)) over GF(2) directly from parity rows."""
    A, B, C = np.hsplit(matrix, 3)
    n = A.shape[1]
    parity_a = (A @ coefficients(a, n)) % 2
    parity_b = (B @ coefficients(b, n)) % 2

    # Each row contributes its C mask exactly when both parities are odd.
    selected = (parity_a == 1) & (parity_b == 1)
    output = np.bitwise_xor.reduce(C[selected], axis=0)
    return sum(int(bit) << i for i, bit in enumerate(output))


def check_three_bit_phases(matrix, s_powers, cz_pairs):
    """Compare every corrected phase with (-1)^(c dot (ab)) on 9 wires."""
    gates, _, _ = verified_circuit((3, 1, 0))
    for state in range(512):
        a = state & 7
        b = (state >> 3) & 7
        c = (state >> 6) & 7
        bits = (state >> np.arange(9)) & 1

        t_phase = ((matrix @ bits) % 2).sum()
        s_phase = 2 * (s_powers @ bits)
        cz_phase = 4 * (bits @ cz_pairs @ bits)
        actual = (t_phase + s_phase + cz_phase) % 8

        product = simulate(gates, a, b)
        expected = 4 * ((product & c).bit_count() % 2)
        if actual != expected:
            raise AssertionError(f"phase at ({a}, {b}, {c}) = {actual}, expected {expected}")


# Command-line interface


def load_matrix(args):
    if args.matrix.suffix == ".npz":
        if not args.key:
            raise ValueError("specify --key for an .npz archive")
        with np.load(args.matrix, allow_pickle=False) as archive:
            return archive[args.key]
    if args.key:
        raise ValueError("--key is only valid for an .npz archive")
    return np.load(args.matrix, allow_pickle=False)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("matrix", type=Path, nargs="?", help="optional .npy or .npz file")
    parser.add_argument("--powers", type=int, nargs="+", required=True,
                        help="nonzero exponents, e.g. 5 2 0 for x^5 + x^2 + 1")
    parser.add_argument("--key", help="matrix name inside an .npz archive")
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"), type=lambda s: int(s, 0))
    args = parser.parse_args(argv)
    if args.key and not args.matrix:
        parser.error("--key requires a matrix archive")

    powers = tuple(args.powers)
    n = powers[0]
    try:
        gates, _, _ = verified_circuit(powers)
        print(f"GF(2^{n}): {len(gates)} Toffoli terms passed all {n*n} basis pairs.")
        if args.pair:
            a, b = args.pair
            if not (0 <= a < 2**n and 0 <= b < 2**n):
                parser.error(f"operands must fit in {n} bits")
            print(f"{a:#x} * {b:#x} = {simulate(gates, a, b):#x}")
        if args.matrix:
            matrix = load_matrix(args)
            verify(matrix, powers)
            print(f"All {len(matrix)} parity rows together match the circuit up to Clifford corrections.")
    except (ValueError, AssertionError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
