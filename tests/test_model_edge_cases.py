"""Edge cases of the model: input checks and documented known issues."""

import re
import unittest
from pathlib import Path

import numpy as np
from sympy import symbols

from causing.model import Model

ROOT = Path(__file__).resolve().parent.parent


class TestEffectsBasics(unittest.TestCase):
    def test_effects_of_linear_chain(self):
        X1, Y1, Y2 = symbols(["X1", "Y1", "Y2"])
        m = Model(xvars=[X1], yvars=[Y1, Y2], equations=(3 * X1, Y1 + 1), final_var=Y2)
        xdat = np.array([[0.0, 1.0, 2.0]])
        e = m.calc_effects(xdat)
        np.testing.assert_allclose(e["xnodeeffects"][0], [-3.0, 0.0, 3.0])
        np.testing.assert_allclose(e["ynodeeffects"][1], [-3.0, 0.0, 3.0])

    def test_variable_without_path_to_final_var_has_no_effect(self):
        X1, X2, Y1, Y2 = symbols(["X1", "X2", "Y1", "Y2"])
        m = Model(xvars=[X1, X2], yvars=[Y1, Y2], equations=(X1, 2 * X2), final_var=Y1)
        e = m.calc_effects(np.array([[1.0, 2.0], [3.0, 4.0]]))
        self.assertTrue(np.all(np.isnan(e["xnodeeffects"][1])))

    def test_benchmark_against_given_means(self):
        X1, Y1 = symbols(["X1", "Y1"])
        m = Model(xvars=[X1], yvars=[Y1], equations=(2 * X1,), final_var=Y1)
        e = m.calc_effects(
            np.array([[5.0]]), xdat_mean=np.array([4.0]), yhat_mean=np.array([8.0])
        )
        np.testing.assert_allclose(e["xnodeeffects"][0], [2.0])

    def test_nan_input_gives_nan_effects_for_that_observation(self):
        X1, Y1 = symbols(["X1", "Y1"])
        m = Model(xvars=[X1], yvars=[Y1], equations=(2 * X1,), final_var=Y1)
        e = m.calc_effects(
            np.array([[1.0, np.nan, 3.0]]),
            xdat_mean=np.array([2.0]),
            yhat_mean=np.array([4.0]),
        )
        self.assertTrue(np.isnan(e["xnodeeffects"][0][1]))
        self.assertAlmostEqual(e["xnodeeffects"][0][2], 2.0)


class TestInputChecks(unittest.TestCase):
    """Inconsistent model definitions raise a clear ValueError (since 2.6.0)."""

    def test_fewer_equations_than_yvars_raises(self):
        X1, Y1, Y2 = symbols(["X1", "Y1", "Y2"])
        with self.assertRaises(ValueError):
            Model(xvars=[X1], yvars=[Y1, Y2], equations=(X1,), final_var=Y2)

    def test_equations_not_in_topological_order_raise(self):
        X1, Y1, Y2 = symbols(["X1", "Y1", "Y2"])
        with self.assertRaises(ValueError):
            m = Model(xvars=[X1], yvars=[Y1, Y2], equations=(Y2 + 1, X1), final_var=Y1)
            m.compute(np.array([[1.0, 2.0]]))

    def test_unknown_symbol_raises(self):
        X1, Y1, Z = symbols(["X1", "Y1", "Z"])
        with self.assertRaisesRegex(ValueError, "unknown symbols"):
            Model(xvars=[X1], yvars=[Y1], equations=(X1 + Z,), final_var=Y1)

    def test_final_var_must_be_yvar(self):
        X1, Y1 = symbols(["X1", "Y1"])
        with self.assertRaisesRegex(ValueError, "final_var"):
            Model(xvars=[X1], yvars=[Y1], equations=(X1,), final_var=X1)

    def test_unknown_parameter_override_raises(self):
        X1, Y1, a = symbols(["X1", "Y1", "a"])
        m = Model(
            xvars=[X1],
            yvars=[Y1],
            equations=(a * X1,),
            final_var=Y1,
            parameters={"a": 2.0},
        )
        np.testing.assert_allclose(
            m.compute(np.array([[1.0]]), parameters={"a": 3.0}), [[3.0]]
        )
        with self.assertRaisesRegex(ValueError, "unknown parameters"):
            m.compute(np.array([[1.0]]), parameters={"b": 1.0})

    def test_constant_equation_as_python_number(self):
        X1, Y1, Y2 = symbols(["X1", "Y1", "Y2"])
        m = Model(xvars=[X1], yvars=[Y1, Y2], equations=(5, Y1 + X1), final_var=Y2)
        np.testing.assert_allclose(
            m.compute(np.array([[1.0, 2.0]])), [[5.0, 5.0], [6.0, 7.0]]
        )

    def test_parameter_named_like_variable_raises(self):
        X1, Y1 = symbols(["X1", "Y1"])
        with self.assertRaisesRegex(ValueError, "also used as variables"):
            Model(
                xvars=[X1],
                yvars=[Y1],
                equations=(X1 + 1,),
                final_var=Y1,
                parameters={"X1": 1.0},
            )

    def test_parameter_order_change_after_compute_keeps_binding(self):
        # Values are bound by name, not by the current order of the dict
        # (until 2.6.0 reordering silently swapped a and b).
        X1, Y1, a, b = symbols(["X1", "Y1", "a", "b"])
        m = Model(
            xvars=[X1],
            yvars=[Y1],
            equations=(a * X1 - b,),
            final_var=Y1,
            parameters={"a": 2.0, "b": 10.0},
        )
        xdat = np.array([[1.0]])
        np.testing.assert_allclose(m.compute(xdat), [[-8.0]])
        m.parameters["a"] = m.parameters.pop("a")  # now ordered b, a
        np.testing.assert_allclose(m.compute(xdat), [[-8.0]])
        np.testing.assert_allclose(m.compute(xdat, parameters={"b": 0.0}), [[2.0]])

    def test_parameter_removed_after_compute_raises(self):
        X1, Y1, a, b = symbols(["X1", "Y1", "a", "b"])
        m = Model(
            xvars=[X1],
            yvars=[Y1],
            equations=(a * X1 - b,),
            final_var=Y1,
            parameters={"a": 2.0, "b": 10.0},
        )
        m.compute(np.array([[1.0]]))
        del m.parameters["b"]
        with self.assertRaisesRegex(ValueError, "missing values"):
            m.compute(np.array([[1.0]]))


class TestReadmeQuickstart(unittest.TestCase):
    """The quickstart in README.md must run (with the data file of the repository)."""

    def test_quickstart_runs(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        match = re.search(r"## Quickstart.*?```python\n(.*?)```", readme, re.S)
        assert match is not None, "no python quickstart block found in README.md"
        code = match.group(1)
        local_csv = (
            ROOT / "causing" / "examples" / "input" / "education.csv"
        ).as_posix()
        code = re.sub(r'url = "[^"]*"', f'url = "{local_csv}"', code)
        # do not write graph files in the test
        code = code.replace("causing.graph.create_graphs(", "list(")
        code = re.sub(r', Path\("output"\)\)', ")", code)
        namespace: dict = {}
        exec(compile(code, "README quickstart", "exec"), namespace)
        effects = namespace["effects"]
        # observation no. 164 as described below the quickstart
        self.assertAlmostEqual(effects["xnodeeffects"][0][164], 0.529, places=3)
        self.assertAlmostEqual(effects["xnodeeffects"][1][164], -0.992, places=3)
        self.assertAlmostEqual(effects["ynodeeffects"][1][164], -0.463, places=3)


if __name__ == "__main__":
    unittest.main()
