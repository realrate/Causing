# -*- coding: utf-8 -*-
"""Create direct, total and mediation Graphviz graph from dot_str"""
import logging
import re
import subprocess
from typing import Iterable, Optional, Union
from itertools import chain
from pathlib import Path
from functools import cache

import numpy as np
import networkx

from causing.model import Model
from causing import utils


DOT_COMMAND = "dot"

logger = logging.getLogger(__name__)


@cache
def dot_version() -> list[int]:
    full_output = subprocess.check_output(
        [DOT_COMMAND, "-V"], encoding="utf-8", stderr=subprocess.STDOUT
    )
    match = re.search(r"(\d+[.])+\d+", full_output)
    assert match
    version = match.group(0)
    return [int(x) for x in version.split(".")]


def fix_svg_scale(svg_code):
    """Work around graphviz SVG generation bug

    Graphviz before version 3 divides the numbers in the viewBox attribute by the
    scale instead of multiplying them. We work around it by multiplying with the
    scale twice. See https://gitlab.com/graphviz/graphviz/-/issues/1406
    Not used by Causing itself any more; kept for backwards compatibility.
    """
    # find scaling factor
    scale_match = re.search(r"scale\(([0-9.]+)", svg_code)
    assert scale_match
    factor = float(scale_match.group(1)) ** 2

    # edit SVG tag
    orig_svg_tag = next(re.finditer(r"<svg.*?>", svg_code, flags=re.DOTALL)).group(0)
    attrs = {
        match.group(1): match.group(2)
        for match in re.finditer(r'(\w+)="(.*?)"', orig_svg_tag)
    }
    new_svg_tag = "<svg "
    for attr, val in attrs.items():
        if attr == "viewBox":
            val = " ".join(str(float(x) * factor) for x in val.split(" "))
        new_svg_tag += f'{attr}="{val}" '
    new_svg_tag += ">"

    # return with changed SVG tag
    return svg_code.replace(orig_svg_tag, new_svg_tag)


def save_graph(path: Union[Path, str], graph_dot: str) -> None:
    """Render the Graphviz DOT text `graph_dot` as SVG file at `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    svg_code = subprocess.check_output(
        [DOT_COMMAND, "-Tsvg"], input=graph_dot, encoding="utf-8"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg_code)


def annotated_graphs(
    m: Model,
    graph_json,
    ids: Optional[Iterable[str]] = None,
    node_labels: Optional[dict[str, str]] = None,
) -> Iterable[networkx.DiGraph]:
    """Return one DiGraph per observation with all information to draw IME graphs.

    `graph_json` is the result of `Model.calc_effects`. `ids` names the graphs
    (default: "1", "2", ...); graphs are only created for as many ids as given.
    `node_labels` maps variable names to display labels.
    """
    node_labels = node_labels or {}
    if ids is None:
        ids = [str(i + 1) for i in range(len(graph_json["xedgeeffects"]))]
    for graph_id, exj, eyj, eyx, eyy in zip(
        ids,
        np.array(graph_json["xnodeeffects"]).T,
        np.array(graph_json["ynodeeffects"]).T,
        graph_json["xedgeeffects"],
        graph_json["yedgeeffects"],
    ):
        g = m.graph.copy()
        g.graph["id"] = graph_id

        # nodes
        for var, effect in chain(zip(m.xvars, exj), zip(m.yvars, eyj)):
            if np.isnan(effect):
                g.remove_node(var)
                continue
            data = g.nodes[var]
            data["effect"] = effect
            data["label"] = node_labels.get(var, var)

        # edges
        for to_node, x_effects, y_effects in zip(m.yvars, eyx, eyy):
            for from_node, eff in chain(
                zip(m.xvars, x_effects), zip(m.yvars, y_effects)
            ):
                if not np.isnan(eff):
                    g[from_node][to_node]["effect"] = eff

        yield g


NODE_PALETTE = "#ff7973 #FFC7AD #EEEEEE #BDE7BD #75cf73".split(" ")
EDGE_PALETTE = "#ff7973 #FFC7AD #BBBBBB #aad3aa #75cf73".split(" ")
PEN_WIDTH_PALETTE = [12, 8, 4, 8, 12]


def color(val, max_val, palette):
    """Choose element of palette based on `val`

    val == -max_val will return palette[0]
    val == +max_val will return palette[-1]
    """
    if max_val == 0:
        # all effects are zero (e.g. an observation exactly at the average)
        return palette[len(palette) // 2]
    zero_one_scale = (val + max_val) / (2 * max_val)
    ind = round(zero_one_scale * len(palette) - 0.5)
    clipped_ind = np.clip(round(ind), 0, len(palette) - 1)
    return palette[clipped_ind]


GRAPH_OPTIONS_STR = """
    node [style="filled,rounded"]
    node [shape=box]
    node [color="#444444"]
    node [fontname="Helvetica"]
    edge [fontname="Helvetica" fontcolor="#333333"]
    ratio="compress"
    size="8,10"
"""


def _quote(text: str) -> str:
    """Escape double quotes for use inside a quoted Graphviz string."""
    return str(text).replace('"', '\\"')


def graph_to_dot(
    g: networkx.DiGraph,
    invisible_edges: Iterable[tuple[str, str]] = (),
    node_palette=NODE_PALETTE,
    edge_palette=EDGE_PALETTE,
    pen_width_palette=PEN_WIDTH_PALETTE,
    graph_options_str=GRAPH_OPTIONS_STR,
    in_percent=False,
    min_sig_figures=3,
    cutoff=0.0001,
) -> str:
    """Return the Graphviz DOT text of an IME graph created by `annotated_graphs`."""
    dot_str = "digraph {" + graph_options_str
    max_val = max(
        [abs(data["effect"]) for _, data in g.nodes(data=True)]
        + [abs(data["effect"]) for _, _, data in g.edges(data=True)],
        default=0,
    )

    for node, data in g.nodes(data=True):
        eff_str = utils.fmt_min_sig(
            data["effect"] if abs(data["effect"]) > cutoff else 0,
            min_sig_figures,
            percent=in_percent,
        )
        label = _quote(data.get("label", node)).replace("\n", r"\n") + r"\n" + eff_str
        col_str = color(data["effect"], max_val, palette=node_palette)
        dot_str += f'    "{_quote(node)}"[label = "{label}" fillcolor="{col_str}"]\n'

    for from_node, to_node, data in g.edges(data=True):
        eff_str = utils.fmt_min_sig(
            data["effect"] if abs(data["effect"]) > cutoff else 0,
            min_sig_figures,
            percent=in_percent,
        )
        col_str = color(data["effect"], max_val, palette=edge_palette)
        penwidth = color(data["effect"], max_val, palette=pen_width_palette)
        dot_str += (
            f'    "{_quote(from_node)}" -> "{_quote(to_node)}" '
            f'[label=" {eff_str}" color="{col_str}" penwidth="{penwidth}", '
            f"arrowsize=0.5]\n"
        )

    for from_node, to_node in invisible_edges:
        dot_str += f'    "{_quote(from_node)}" -> "{_quote(to_node)}" [style = "invisible", arrowhead="none"]\n'

    dot_str += "}"
    return dot_str


def create_graphs(
    graphs: Iterable[networkx.DiGraph], output_dir: Union[Path, str], **kwargs
) -> None:
    """Write IME_<id>.svg and IME_<id>.dot for each graph into `output_dir`.

    Keyword arguments are passed to `graph_to_dot`.
    """
    output_dir = Path(output_dir)
    for g in graphs:
        filename = f"IME_{g.graph['id']}.svg"
        logger.info("Create %s", filename)
        dot_str = graph_to_dot(g, **kwargs)
        save_graph(output_dir / filename, dot_str)
        dot_path = output_dir / f"IME_{g.graph['id']}.dot"
        with open(dot_path, "w", encoding="utf-8") as f:
            f.write(dot_str)


def remove_node_keep_edges(graph, node):
    """Keep transitive connections when removing node.

    Removing B from A->B->C will result in A->C.

    WARNING: This function only approximates the edge effects. To get accurate
    results, you must shrink the model and recalculate the effects, instead.
    """

    total_out_effect = sum(
        out_data["effect"] for _, _, out_data in graph.out_edges(node, data=True)
    )
    num_out_edges = len(graph.out_edges(node))
    for a, _, in_data in graph.in_edges(node, data=True):
        for _, b, out_data in graph.out_edges(node, data=True):
            if total_out_effect == 0:
                # If all outgoing edges have no effect, distribute the incoming effects
                # evenly across all outgoing edges.
                new_edge_effect = in_data["effect"] / num_out_edges
            else:
                new_edge_effect = (
                    in_data["effect"] * out_data["effect"] / total_out_effect
                )
            if graph.has_edge(a, b):
                graph[a][b]["effect"] += new_edge_effect
            else:
                graph.add_edge(a, b, effect=new_edge_effect)

    graph.remove_node(node)


def recalc_graphs(graphs, model, xdat) -> Iterable[networkx.DiGraph]:
    """Recalculate node and edge effects in graph.

    Do this after modifying the graphs (typically with `remove_node_keep_edges`)
    to calculate exact effects.
    `graphs` must be in the format generated by `annotated_graphs` and in the
    same order as individuals within `xdat`.
    """
    yhat = model.compute(xdat)
    yhat_mean = np.mean(yhat, axis=1)
    xdat_mean = np.mean(xdat, axis=1)

    for i, approx_graph in enumerate(graphs):
        individual_xdat = xdat[:, i : i + 1]
        removed_nodes = set(model.graph.nodes) - set(approx_graph.nodes)

        # Calc effects on shrunken model
        individual_model = model.shrink(removed_nodes)
        effects = individual_model.calc_effects(
            individual_xdat,
            xdat_mean=xdat_mean,
            yhat_mean=yhat_mean[[yvar not in removed_nodes for yvar in model.yvars]],
        )

        # Get graph for shrunken model
        [g] = annotated_graphs(
            individual_model,
            effects,
            node_labels={
                n: data["label"]
                for n, data in approx_graph.nodes(data=True)
                if "label" in data
            },
        )
        for xvar in set(model.xvars) & removed_nodes & g.nodes():
            g.remove_node(xvar)

        # Preserve graph attributes
        g.graph = approx_graph.graph
        yield g
