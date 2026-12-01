"""Unit tests for causing.graph (drawing the Individual Mediation Effects graphs)."""

import re
import shutil
import tempfile
import unittest
from pathlib import Path

import networkx
import numpy as np
from sympy import symbols

import causing.graph as cg
from causing.model import Model

HAS_DOT = shutil.which("dot") is not None


def simple_model():
    X1, X2, Y1, Y2 = symbols(["X1", "X2", "Y1", "Y2"])
    m = Model(xvars=[X1, X2], yvars=[Y1, Y2], equations=(2 * X1, Y1 - X2), final_var=Y2)
    xdat = np.array([[1.0, 2.0, 3.0, 6.0], [0.0, 1.0, 1.0, 2.0]])
    return m, xdat


class TestColor(unittest.TestCase):
    def test_palette_ends_and_middle(self):
        palette = ["red", "salmon", "grey", "lightgreen", "green"]
        self.assertEqual(cg.color(-10, 10, palette), "red")
        self.assertEqual(cg.color(10, 10, palette), "green")
        self.assertEqual(cg.color(0, 10, palette), "grey")

    def test_values_beyond_max_are_clipped(self):
        palette = ["a", "b", "c"]
        self.assertEqual(cg.color(-99, 10, palette), "a")
        self.assertEqual(cg.color(99, 10, palette), "c")


class TestAnnotatedGraphs(unittest.TestCase):
    def test_one_graph_per_observation_with_effects(self):
        m, xdat = simple_model()
        effects = m.calc_effects(xdat)
        graphs = list(cg.annotated_graphs(m, effects))
        self.assertEqual(len(graphs), xdat.shape[1])
        g = graphs[0]
        self.assertEqual(g.graph["id"], "1")
        # observation 0: X1 = 1 is 2 below its mean 3, so Y2 = 2*X1 - X2 changes by -4
        self.assertAlmostEqual(g.nodes["X1"]["effect"], -4.0)
        self.assertAlmostEqual(g.edges["X1", "Y1"]["effect"], -4.0)
        self.assertAlmostEqual(g.nodes["Y2"]["effect"], effects["ynodeeffects"][1][0])

    def test_node_labels(self):
        m, xdat = simple_model()
        effects = m.calc_effects(xdat)
        g = next(
            iter(
                cg.annotated_graphs(m, effects, ids=["a"], node_labels={"X1": "Income"})
            )
        )
        self.assertEqual(g.graph["id"], "a")
        self.assertIn('label = "Income\\n', cg.graph_to_dot(g))


class TestGraphToDot(unittest.TestCase):
    def dot(self, **kwargs):
        m, xdat = simple_model()
        effects = m.calc_effects(xdat)
        g = next(iter(cg.annotated_graphs(m, effects)))
        return cg.graph_to_dot(g, **kwargs)

    def test_structure(self):
        dot = self.dot()
        self.assertTrue(dot.startswith("digraph {"))
        self.assertTrue(dot.endswith("}"))
        self.assertEqual(len(re.findall(r" -> ", dot)), 3)  # X1->Y1, Y1->Y2, X2->Y2
        self.assertIn('fillcolor="#ff7973"', dot)  # negative effects are red

    def test_percent_format(self):
        self.assertIn("%", self.dot(in_percent=True))

    def test_invisible_edges(self):
        dot = self.dot(invisible_edges={("X1", "X2")})
        self.assertIn('"X1" -> "X2" [style = "invisible", arrowhead="none"]', dot)

    def test_custom_options(self):
        dot = self.dot(graph_options_str='\n    node [fontname="Helvetica"]\n')
        self.assertIn('fontname="Helvetica"', dot)
        self.assertNotIn("ratio=", dot)


class TestRemoveNodeKeepEdges(unittest.TestCase):
    def test_transitive_edge(self):
        g = networkx.DiGraph()
        g.add_edge("A", "B", effect=2.0)
        g.add_edge("B", "C", effect=3.0)
        cg.remove_node_keep_edges(g, "B")
        self.assertEqual(list(g.edges(data="effect")), [("A", "C", 2.0)])

    def test_split_over_outgoing_edges(self):
        g = networkx.DiGraph()
        g.add_edge("A", "B", effect=4.0)
        g.add_edge("B", "C", effect=1.0)
        g.add_edge("B", "D", effect=3.0)
        cg.remove_node_keep_edges(g, "B")
        self.assertAlmostEqual(g["A"]["C"]["effect"], 1.0)
        self.assertAlmostEqual(g["A"]["D"]["effect"], 3.0)

    def test_zero_outgoing_effect_is_split_evenly(self):
        g = networkx.DiGraph()
        g.add_edge("A", "B", effect=4.0)
        g.add_edge("B", "C", effect=0.0)
        g.add_edge("B", "D", effect=0.0)
        cg.remove_node_keep_edges(g, "B")
        self.assertAlmostEqual(g["A"]["C"]["effect"], 2.0)
        self.assertAlmostEqual(g["A"]["D"]["effect"], 2.0)


@unittest.skipUnless(HAS_DOT, "Graphviz 'dot' not installed")
class TestCreateGraphs(unittest.TestCase):
    def test_accepts_str_path(self):
        m, xdat = simple_model()
        with tempfile.TemporaryDirectory() as tmp:
            cg.create_graphs(
                cg.annotated_graphs(m, m.calc_effects(xdat), ids=["0"]), tmp + "/graphs"
            )
            self.assertTrue((Path(tmp) / "graphs" / "IME_0.svg").exists())

    def test_writes_svg_and_dot(self):
        m, xdat = simple_model()
        effects = m.calc_effects(xdat)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "graphs"
            cg.create_graphs(cg.annotated_graphs(m, effects, ids=["0", "1"]), out)
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["IME_0.dot", "IME_0.svg", "IME_1.dot", "IME_1.svg"],
            )
            self.assertIn("<svg", (out / "IME_0.svg").read_text())


class TestRobustness(unittest.TestCase):
    """Cases that crashed before 2.6.0."""

    def test_graph_with_all_effects_zero(self):
        # an observation exactly at the mean has only zero effects
        m, _ = simple_model()
        xdat = np.array([[3.0, 3.0], [1.0, 1.0]])
        g = next(iter(cg.annotated_graphs(m, m.calc_effects(xdat))))
        self.assertIn('fillcolor="#EEEEEE"', cg.graph_to_dot(g))

    def test_empty_graph(self):
        g = networkx.DiGraph()
        self.assertEqual(cg.graph_to_dot(g, graph_options_str=""), "digraph {}")

    @unittest.skipUnless(HAS_DOT, "Graphviz 'dot' not installed")
    def test_quotes_in_labels_give_valid_dot(self):
        m, xdat = simple_model()
        effects = m.calc_effects(xdat)
        g = next(
            iter(cg.annotated_graphs(m, effects, node_labels={"X1": 'Income "net"'}))
        )
        with tempfile.TemporaryDirectory() as tmp:
            cg.save_graph(Path(tmp) / "g.svg", cg.graph_to_dot(g))
            self.assertIn("Income", (Path(tmp) / "g.svg").read_text())


class TestDeterministicOrder(unittest.TestCase):
    def test_dot_text_does_not_depend_on_hash_seed(self):
        import subprocess
        import sys

        code = (
            "import causing.graph as cg; from causing.examples import models; "
            "m, x = models.example(); e = m.calc_effects(x); "
            "print(cg.graph_to_dot(next(iter(cg.annotated_graphs(m, e)))))"
        )
        outputs = {
            subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
                env={**__import__("os").environ, "PYTHONHASHSEED": seed},
            ).stdout
            for seed in ("1", "2", "3")
        }
        self.assertEqual(len(outputs), 1)


if __name__ == "__main__":
    unittest.main()
