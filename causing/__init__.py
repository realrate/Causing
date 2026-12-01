# -*- coding: utf-8 -*-
"""causing - causal interpretation using graphs."""

# flake8: noqa

from importlib.metadata import PackageNotFoundError, version

# public Causing API
from causing.model import Model

try:
    __version__ = version("causing")
except PackageNotFoundError:  # running from a source checkout without installation
    __version__ = "unknown"


def create_indiv(m: Model, xdat, show_nr_indiv: int) -> dict:
    """Calculate effects and limit result set to `show_nr_indiv`

    This is mostly to for backwards compatability and to shrink the amount of
    data for tests cases. Otherwise, use `Model.calc_effects` directly.
    """
    eff = m.calc_effects(xdat)
    for key in ["xnodeeffects", "ynodeeffects", "xedgeeffects", "yedgeeffects"]:
        if key in ["xnodeeffects", "ynodeeffects"]:
            eff[key] = eff[key][:, :show_nr_indiv]
        else:
            eff[key] = eff[key][:show_nr_indiv]
    return eff
