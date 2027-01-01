"""Test the raw CCZ triples returned by gf_mult_synt, before parity conversion."""
from pathlib import Path
import sys
import unittest

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gf2_decomposition import gf_mult_synt


# Nonzero exponents of the benchmark polynomials, including both GF32 bases.
POLYNOMIALS = [
    (3, 1, 0), (3, 2, 0), (4, 1, 0), (5, 2, 0), (6, 1, 0), (7, 1, 0),
    (8, 4, 3, 2, 0), (9, 4, 0), (10, 3, 0), (11, 2, 0), (12, 6, 4, 1, 0),
    (13, 4, 3, 1, 0), (14, 8, 6, 1, 0), (15, 1, 0), (16, 12, 3, 1, 0),
    (32, 22, 2, 1, 0), (32, 28, 3, 2, 0), (64, 4, 3, 1, 0),
    (128, 7, 2, 1, 0), (256, 10, 5, 2, 0),
]


def run_toffoli(ccz_list, a, b, c):
    """Apply the two parity controls of each term to the target register."""
    out = c.copy()
    for left, right, target in ccz_list:
        if (left @ a) % 2 and (right @ b) % 2:
            out ^= target
    return out


def check_basis_products(ccz_list, polynomial):
    """Check x^i times x^j. Both maps are bilinear, so these pairs suffice."""
    n = polynomial.degree()
    for index, term in enumerate(ccz_list):
        masks = np.asarray(term)
        if masks.shape != (3, n) or not np.array_equal(masks, masks.astype(bool)):
            raise AssertionError(f"term {index} should contain three binary masks of length {n}")

    x = polynomial.gen
    # Only 2n-1 different powers occur. Let SymPy reduce each one once.
    expected = []
    for degree in range(2 * n - 1):
        remainder = sp.Poly(x**degree, x, modulus=2) % polynomial
        expected.append([int(remainder.nth(k)) for k in range(n)])

    for i in range(n):
        # For a = x^i the first control is simply left[i].
        active = [(right, target) for left, right, target in ccz_list if left[i]]
        for j in range(n):
            out = np.zeros(n, dtype=np.uint8)
            for right, target in active:
                if right[j]:
                    out ^= target
            if not np.array_equal(out, expected[i + j]):
                raise AssertionError(
                    f"x^{i} * x^{j} modulo {polynomial.as_expr()}: "
                    f"got {out.tolist()}, expected {expected[i + j]}"
                )


class TestToffoliCircuit(unittest.TestCase):
    def test_referee_example(self):
        # Coefficients are low bit first. Modulo x^5 + x^2 + 1, 5 * 23 = 1.
        ccz_list = gf_mult_synt([1, 0, 1, 0, 0, 1])
        a = np.array([1, 0, 1, 0, 0])  # 0x05
        b = np.array([1, 1, 1, 0, 1])  # 0x17
        c = np.zeros(5, dtype=np.uint8)
        np.testing.assert_array_equal(run_toffoli(ccz_list, a, b, c), [1, 0, 0, 0, 0])

    def test_xor_into_nonzero_target(self):
        # x^2 * x = x + 1 modulo x^3 + x + 1. XOR this into x + x^2.
        ccz_list = gf_mult_synt([1, 1, 0, 1])
        c = np.array([0, 1, 1], dtype=np.uint8)
        out = run_toffoli(ccz_list, [0, 0, 1], [0, 1, 0], c)
        np.testing.assert_array_equal(out, [1, 0, 1])

    def test_all_benchmark_polynomials(self):
        x = sp.Symbol("x")
        for powers in POLYNOMIALS:
            with self.subTest(powers=powers):
                polynomial = sp.Poly(sum(x**k for k in powers), x, modulus=2)
                self.assertTrue(polynomial.is_irreducible)
                coefficients = [int(k in powers) for k in range(powers[0] + 1)]
                ccz_list = gf_mult_synt(coefficients)
                check_basis_products(ccz_list, polynomial)

    def test_missing_term_is_detected(self):
        x = sp.Symbol("x")
        polynomial = sp.Poly(x**5 + x**2 + 1, x, modulus=2)
        ccz_list = gf_mult_synt([1, 0, 1, 0, 0, 1])
        with self.assertRaisesRegex(AssertionError, "modulo"):
            check_basis_products(ccz_list[1:], polynomial)


if __name__ == "__main__":
    if "--powers" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from verify_gf import main
        main()
    else:
        unittest.main()
