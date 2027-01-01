"""Run the GF benchmark suite with python tests/test_gf_multipliers.py -v."""
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scripts.verify_gf import (
    check_gates, check_polynomial, check_three_bit_phases, generated_parities,
    product, simulate, verified_circuit, verify,
)

INPUTS = HERE.parent / "data/init_npy"
CORRECTED = INPUTS / "gf_mult_Vandaele_wo_ancillas corrected"
ARCHIVE = HERE / "data/gf_multipliers.npz"

# Explicit exponents, independent of the generator and of ambiguous file names.
# Each row lists the expected counts (initial, FastTODD, VarTODD).
CASES = {
    (3, 1, 0): (40, 29, 29),
    (3, 2, 0): (40, 31, None),
    (4, 1, 0): (63, 45, None),
    (5, 2, 0): (102, 71, 61),
    (6, 1, 0): (130, 95, 79),
    (7, 1, 0): (162, 121, 105),
    (8, 4, 3, 2, 0): (189, 141, 125),
    (9, 4, 0): (324, 197, 165),
    (10, 3, 0): (332, 215, 189),
    (11, 2, 0): (372, 251, 215),
    (12, 6, 4, 1, 0): (396, 287, 241),
    (13, 4, 3, 1, 0): (460, 323, 293),
    (14, 8, 6, 1, 0): (492, 357, 323),
    (15, 1, 0): (534, 391, 357),
    (16, 12, 3, 1, 0): (567, 423, 379),
    (32, 22, 2, 1, 0): (1701, 1275, None),
    (32, 28, 3, 2, 0): (1701, None, 1123),
    (64, 4, 3, 1, 0): (5103, None, 3409),
    (128, 7, 2, 1, 0): (15309, None, None),
    (256, 10, 5, 2, 0): (45927, None, None),
}
# The historical 1123-row result uses the archived nonprimitive GF32 basis.
ARCHIVED_GF32 = (32, 28, 3, 2, 0)
# These moduli from the fix branch define quotient rings with zero divisors.
REDUCIBLE = {(9, 4, 3, 2, 0), (32, 26, 3, 1, 0), (32, 28, 3, 1, 0)}
KHOR_OUTPUTS = {5: 59, 8: 123, 9: 139, 10: 157}


# Referee examples in the original polynomial bases: (a, b, correct product).
WITNESSES = {
    "320": (0x2, 0x7, 0x3),
    "410": (0x8, 0xf, 0x1),
    "520": (0x5, 0x17, 0x1),
    "610": (0x20, 0x3f, 0x1),
    "710": (0x40, 0x7f, 0x1),
    "84320": (0x2, 0x8e, 0x1),
    "940": (0x5, 0x15f, 0x1),
    "1030": (0x23, 0x2fd, 0x1),
    "1120": (0x200, 0x7ff, 0x3),
    "126410": (0x2, 0x829, 0x1),
    "134310": (0x43, 0x1bb9, 0x1),
    "148610": (0x3, 0x3f3d, 0x4),
    "1510": (0x4000, 0x7fff, 0x1),
    "1612310": (0x2, 0x888d, 0x111),
    "3222210": (0xb, 0x2e572cb9, 0x1004),
    "644310": (0x200000000000000, 0xe38e38e38e38e388, 0x1),
}


def code_for(powers):
    return "".join(map(str, powers))


# Khoruzhii uses x³+x+1 at degree 3. The other degree-3 basis is Vandaele only.
KHOR_POWERS = {p for p in CASES if p[0] <= 10 and p != (3, 2, 0)}


def input_path(powers):
    return CORRECTED / f"gf2^{powers[0]}_{code_for(powers)}.npy"


def matrices_for(powers, archive):
    """Yield (name, matrix, expected row count) for one polynomial basis."""
    n = powers[0]
    code = code_for(powers)
    initial, fast, evolved = CASES[powers]
    matrix = (archive[f"input_{code}"] if powers == ARCHIVED_GF32
              else np.load(input_path(powers), allow_pickle=False))
    yield f"input_{code}", matrix, initial
    if fast is not None:
        yield f"fast_{code}", archive[f"fast_{code}"], fast
    if evolved is not None:
        yield f"evolved_{code}", archive[f"evolved_{code}"], evolved

    if powers in KHOR_POWERS:
        path = INPUTS / "gf_mult_Khoruzhii_best" / f"gf2^{n}.npy"
        yield f"khor_input_{n}", np.load(path, allow_pickle=False), None
        if n in KHOR_OUTPUTS:
            yield f"khor_{n}", archive[f"khor_{n}"], KHOR_OUTPUTS[n]


def archived_names():
    names = {"input_94320"} | {f"legacy_{code}" for code in WITNESSES}
    for powers, counts in CASES.items():
        for kind, count in zip(("input", "fast", "evolved"), counts):
            if count is not None:
                names.add(f"{kind}_{code_for(powers)}")
    return names | {f"khor_{n}" for n in KHOR_OUTPUTS}


def spurious_terms(support):
    """All nonempty parities on these wires isolate one unwanted signature term."""
    masks = np.arange(1, 2 ** len(support))
    extra = np.zeros((len(masks), 9), dtype=bool)
    for bit, wire in enumerate(support):
        extra[:, wire] = (masks >> bit) & 1
    return extra


class TestMultipliers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = np.load(ARCHIVE, allow_pickle=False)
        cls.addClassCleanup(cls.data.close)

    def test_inventory(self):
        self.assertEqual(set(self.data.files), archived_names())
        expected = {input_path(powers) for powers in CASES if powers != ARCHIVED_GF32}
        expected.add(input_path((9, 4, 3, 2, 0)))
        self.assertEqual(set(CORRECTED.glob("*.npy")), expected)

    def test_missing_gate(self):
        powers = (5, 2, 0)
        gates, _, _ = verified_circuit(powers)
        with self.assertRaisesRegex(AssertionError, "Toffoli circuit"):
            check_gates(gates[1:], check_polynomial(powers))

    def test_generated_circuits_and_saved_matrices(self):
        for powers in CASES:
            with self.subTest(powers=powers):
                gates, _, terms = verified_circuit(powers)
                np.testing.assert_array_equal(generated_parities(terms), self.data[f"input_{code_for(powers)}"])
                code = code_for(powers)
                if code in WITNESSES:
                    a, b, expected = WITNESSES[code]
                    self.assertEqual(simulate(gates, a, b), expected)
                    self.assertEqual(simulate(gates, a, b, 3), expected ^ 3)
                    self.assertEqual(product(self.data[f"legacy_{code}"], a, b), 0)
            for name, matrix, count in matrices_for(powers, self.data):
                with self.subTest(matrix=name):
                    if name.startswith("input_"):
                        np.testing.assert_array_equal(matrix, self.data[name])
                    if count is not None:
                        self.assertEqual(len(matrix), count)
                    verify(matrix, powers)

    def test_polynomial(self):
        self.assertEqual(check_polynomial([5, 2, 0]).degree(), 5)
        for powers in ([], [5, 0, 2], [5, 2, 2, 0], [5, 2]):
            with self.subTest(powers=powers), self.assertRaises(ValueError):
                check_polynomial(powers)

    def test_reducible_polynomial(self):
        for powers in REDUCIBLE:
            with self.subTest(powers=powers), self.assertRaisesRegex(ValueError, "reducible"):
                check_polynomial(powers)
        np.testing.assert_array_equal(self.data["input_94320"], np.load(input_path((9, 4, 3, 2, 0))))

    def test_reject_original_matrices(self):
        for powers in CASES:
            code = code_for(powers)
            if code in WITNESSES:
                with self.subTest(code=code), self.assertRaisesRegex(AssertionError, "signature"):
                    verify(self.data[f"legacy_{code}"], powers)

    def test_wrong_basis_and_spurious_terms(self):
        matrix = self.data["input_310"]
        with self.assertRaisesRegex(AssertionError, "signature"):
            verify(matrix, (3, 2, 0))
        for support in ([0], [0, 1], [0, 1, 2]):
            altered = np.vstack((matrix, spurious_terms(support)))
            with self.subTest(support=support), self.assertRaisesRegex(AssertionError, "signature"):
                verify(altered, (3, 1, 0))

    def test_exact_phase_on_all_three_bit_registers(self):
        for name in ("input_310", "fast_310", "evolved_310"):
            with self.subTest(matrix=name):
                matrix = self.data[name]
                s_powers, cz_pairs = verify(matrix, (3, 1, 0))
                check_three_bit_phases(matrix, s_powers, cz_pairs)


if __name__ == "__main__":
    unittest.main()
