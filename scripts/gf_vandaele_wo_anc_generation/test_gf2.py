import itertools
import unittest

import numpy as np

from gf2_decomposition import gf_mult_synt, keep_odd_frequency_vectors, toffoli_to_parity


class TestFieldMultiplication(unittest.TestCase):
    def test_parity_signature_matches_polynomial_remainders(self):
        for powers in [(3, 2, 0), (3, 1, 0), (4, 1, 0), (5, 2, 0), (8, 4, 3, 2, 0)]:
            with self.subTest(powers=powers):
                m = powers[0]
                modulus = sum(1 << k for k in powers)
                coeffs = [int(k in powers) for k in range(m + 1)]
                terms = gf_mult_synt(coeffs)
                rows = np.array(keep_odd_frequency_vectors(toffoli_to_parity(terms)), dtype=int)
                signature = np.einsum('ri,rj,rk->ijk', rows, rows, rows) % 2
                expected = np.zeros_like(signature)
                for i, j in itertools.product(range(m), repeat=2):
                    remainder = 1 << (i + j)
                    while remainder.bit_length() > m:
                        remainder ^= modulus << (remainder.bit_length() - m - 1)
                    for k in range(m):
                        if remainder & (1 << k):
                            for indices in itertools.permutations((i, m + j, 2 * m + k)):
                                expected[indices] = 1
                np.testing.assert_array_equal(signature, expected)


if __name__ == '__main__':
    import sys
    if "--powers" in sys.argv:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from verify_gf import main
        main()
    else:
        unittest.main()
