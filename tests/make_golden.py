"""Create the golden reference files in tests/golden/ from the CURRENT code.

Run this only on a commit whose results are known to be correct (e.g. the last release):

    python -m tests.make_golden

The golden tests (tests/test_golden.py) then check that every later change reproduces
these results. See docs/contributing.md.
"""

import json
from pathlib import Path

import numpy as np

import causing.graph
from tests.golden_cases import CASES, DOT_IDS

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
KEYS = ("yhat", "xnodeeffects", "ynodeeffects", "xedgeeffects", "yedgeeffects")
# observation axis of each array; large cases are stored for the first MAX_OBS observations only
# (the effects are still computed on all observations, so the means are those of the full data)
OBS_AXIS = {
    "yhat": 1,
    "xnodeeffects": 1,
    "ynodeeffects": 1,
    "xedgeeffects": 0,
    "yedgeeffects": 0,
}
MAX_OBS = 300


def compute_case(name):
    m, xdat = CASES[name]()
    effects = m.calc_effects(xdat)
    arrays = {
        k: np.take(
            np.asarray(effects[k], dtype=float),
            range(min(MAX_OBS, xdat.shape[1])),
            axis=OBS_AXIS[k],
        )
        for k in KEYS
    }
    if m.parameters:
        override = {k: v * 2 for k, v in m.parameters.items()}
        arrays["yhat_parameter_override"] = np.asarray(
            m.compute(xdat, parameters=override), dtype=float
        )[:, :MAX_OBS]
    ids = [str(i) for i in range(min(DOT_IDS, xdat.shape[1]))]
    dots = [
        causing.graph.graph_to_dot(g)
        for g in causing.graph.annotated_graphs(m, effects, ids=ids)
    ]
    return arrays, dots


def compute_recalc():
    """remove_node_keep_edges + recalc_graphs on the education example."""
    m, xdat = CASES["education"]()
    xdat = xdat[:, :5]
    effects = m.calc_effects(xdat)
    graphs = list(causing.graph.annotated_graphs(m, effects))
    approx = []
    for g in graphs:
        causing.graph.remove_node_keep_edges(g, "POTEXPER")
        approx.append(causing.graph.graph_to_dot(g))
    exact = [
        causing.graph.graph_to_dot(g)
        for g in causing.graph.recalc_graphs(graphs, m, xdat)
    ]
    return approx + exact


def main():
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    dots = {}
    for name in CASES:
        arrays, case_dots = compute_case(name)
        np.savez_compressed(GOLDEN_DIR / f"{name}.npz", **arrays)
        dots[name] = case_dots
        print("golden:", name)
    dots["education_recalc"] = compute_recalc()
    (GOLDEN_DIR / "dot.json").write_text(
        json.dumps(dots, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
