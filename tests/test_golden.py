"""Golden tests: every change must reproduce the stored reference results.

The references in tests/golden/ were created with tests/make_golden.py on a release whose
results are known to be correct. By default the numbers must agree to 1e-12 (relative), which
tolerates last-digit differences between numpy versions and platforms. For refactorings, run
with CAUSING_GOLDEN_EXACT=1 to require bit-identical results in the same environment.
"""

import json
import os
import unittest
from pathlib import Path

import numpy as np

from tests.golden_cases import CASES
from tests.make_golden import compute_case, compute_recalc

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
EXACT = os.environ.get("CAUSING_GOLDEN_EXACT") == "1"


def canonical(dots):
    """DOT text with lines sorted.

    The order of nodes and edges in the DOT text depends on Python's hash seed, because the
    model graph is built from SymPy's ``free_symbols`` (a set). The content must be identical;
    the order is not compared. (Making the order deterministic is planned for 2.6.0.)
    """
    return [sorted(d.splitlines()) for d in dots]


class TestGolden(unittest.TestCase):
    maxDiff = None
    dots: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.dots = json.loads((GOLDEN_DIR / "dot.json").read_text(encoding="utf-8"))

    def check_arrays(self, name, arrays):
        with np.load(GOLDEN_DIR / f"{name}.npz") as ref:
            self.assertEqual(sorted(ref.files), sorted(arrays))
            for key in ref.files:
                with self.subTest(case=name, array=key):
                    expected, actual = ref[key], arrays[key]
                    self.assertEqual(expected.shape, actual.shape)
                    if EXACT:
                        np.testing.assert_array_equal(actual, expected)
                    else:
                        np.testing.assert_allclose(
                            actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True
                        )

    def test_cases(self):
        for name in CASES:
            with self.subTest(case=name):
                arrays, dots = compute_case(name)
                self.check_arrays(name, arrays)
                self.assertEqual(canonical(dots), canonical(self.dots[name]))

    def test_remove_node_and_recalc_graphs(self):
        self.assertEqual(
            canonical(compute_recalc()), canonical(self.dots["education_recalc"])
        )


if __name__ == "__main__":
    unittest.main()
