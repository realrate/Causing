from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
from functools import cached_property, reduce
import networkx

import sympy
import numpy as np


def _vectorized_max(*args):
    """Elementwise maximum over any number of scalars/arrays (sympy.Max)."""
    return reduce(np.maximum, args)


class NumericModelError(Exception):
    pass


@dataclass
class Model:

    xvars: list[str]
    yvars: list[str]
    equations: Sequence[sympy.Expr]
    final_var: str
    parameters: dict[str, float] = field(default_factory=dict)

    ndim: int = field(init=False)
    mdim: int = field(init=False)
    graph: networkx.DiGraph = field(init=False)
    # parameter order used when compiling _model_lam
    _lam_parameter_names: list[str] = field(
        init=False, default_factory=list, repr=False, compare=False
    )

    def __post_init__(self):
        # If sympy.Symbols are passed in, convert to string
        self.xvars = [str(var) for var in self.xvars]
        self.yvars = [str(var) for var in self.yvars]
        self.final_var = str(self.final_var)

        self.mdim = len(self.xvars)
        self.ndim = len(self.yvars)
        # plain numbers are allowed as constant equations
        self.equations = tuple(
            sympy.sympify(eq) if isinstance(eq, (int, float)) else eq
            for eq in self.equations
        )
        self._check_inputs()

        # Build the graph in a fixed order (equation by equation, inputs sorted by
        # their position in vars), so that the generated graphs do not depend on
        # Python's hash randomization.
        position = {var: i for i, var in enumerate(self.vars)}
        self.graph = networkx.DiGraph()
        for yvar, eq in zip(self.yvars, self.equations):
            names = {str(sym) for sym in eq.free_symbols} - set(self.parameters)
            for name in sorted(
                names, key=lambda n: (position.get(n, len(position)), n)
            ):
                self.graph.add_edge(name, yvar)
        for var in self.vars:
            self.graph.add_node(var)
        self.trans_graph = networkx.transitive_closure(self.graph, reflexive=True)

    def _check_inputs(self) -> None:
        """Raise ValueError for inconsistent model definitions."""
        if len(self.equations) != len(self.yvars):
            raise ValueError(
                f"{len(self.equations)} equations given for {len(self.yvars)} yvars, "
                "provide exactly one equation per y variable"
            )
        for label, var_list in (("xvars", self.xvars), ("yvars", self.yvars)):
            if len(set(var_list)) != len(var_list):
                raise ValueError(f"duplicate variable names in {label}")
        if set(self.xvars) & set(self.yvars):
            raise ValueError(
                f"variables used as xvar and yvar: {sorted(set(self.xvars) & set(self.yvars))}"
            )
        clashes = set(self.parameters) & (set(self.xvars) | set(self.yvars))
        if clashes:
            raise ValueError(
                f"parameter names also used as variables: {sorted(clashes)}"
            )
        if self.final_var not in self.yvars:
            raise ValueError(f"final_var {self.final_var!r} must be one of the yvars")
        known = set(self.xvars) | set(self.yvars) | set(self.parameters)
        computed: set[str] = set()
        for yvar, eq in zip(self.yvars, self.equations):
            symbols_used: set[str] = {str(sym) for sym in eq.free_symbols}
            unknown = symbols_used - known
            if unknown:
                raise ValueError(
                    f"equation for {yvar} uses unknown symbols {sorted(unknown)}, "
                    "declare them as xvars, yvars or parameters"
                )
            later = (symbols_used & set(self.yvars)) - computed
            if later:
                raise ValueError(
                    f"equation for {yvar} uses {sorted(later)} before they are computed, "
                    "give the equations in topological order (order of computation)"
                )
            computed.add(yvar)

    @np.errstate(all="raise", under="ignore")
    def compute(
        self,
        xdat: np.ndarray,
        fixed_yval: Optional[np.ndarray] = None,
        fixed_yind: Optional[int] = None,
        fixed_from_ind: Optional[int] = None,
        fixed_to_yind: Optional[int] = None,
        fixed_vals: Optional[np.ndarray] = None,
        parameters: Optional[dict[str, float]] = None,
    ) -> np.ndarray:
        """Compute the y values for the given x values.

        xdat: m rows (one per x variable), tau columns (one per observation)
        returns: n rows (one per y variable), tau columns

        `parameters` overrides the default parameter values of the model.
        The `fixed_*` arguments are used internally to hold single variables fixed.
        """
        assert xdat.ndim == 2, f"xdat must be m*tau (is {xdat.ndim}-dimensional)"
        assert xdat.shape[0] == self.mdim, f"xdat must be m*tau (is {xdat.shape})"
        tau = xdat.shape[1]
        unknown_parameters = set(parameters or {}) - set(self.parameters)
        if unknown_parameters:
            raise ValueError(
                f"unknown parameters {sorted(unknown_parameters)}, "
                f"the model has {sorted(self.parameters)}"
            )
        parameters = self.parameters | (parameters or {})
        model_lam = self._model_lam
        # Pass the values in the order the equations were compiled with, not in
        # the (possibly changed) order of self.parameters.
        missing = [n for n in self._lam_parameter_names if n not in parameters]
        if missing:
            raise ValueError(f"missing values for parameters {missing}")
        parameter_values = [parameters[n] for n in self._lam_parameter_names]

        yhat = np.full((self.ndim, tau), np.nan)
        # Inputs of all equations: x rows followed by y rows. y rows are filled in
        # as they are computed; rows not yet computed stay NaN.
        inputs = np.vstack([xdat, yhat])

        for i, eq in enumerate(model_lam):
            if fixed_yind == i:
                yhat[i, :] = fixed_yval
                inputs[self.mdim + i, :] = yhat[i, :]
                continue

            if fixed_to_yind == i:
                # hold one input fixed for this equation only
                saved_row = inputs[fixed_from_ind, :].copy()
                inputs[fixed_from_ind, :] = fixed_vals
            try:
                yhat[i, :] = eq(*inputs, *parameter_values)
            except Exception as e:
                raise NumericModelError(
                    f"Failed to compute model value for yvar {self.yvars[i]}: {e}"
                ) from e
            finally:
                if fixed_to_yind == i:
                    inputs[fixed_from_ind, :] = saved_row
            inputs[self.mdim + i, :] = yhat[i, :]

        return yhat

    def calc_effects(self, xdat: np.array, xdat_mean=None, yhat_mean=None):
        """Calculate node and edge effects for the given input

        Pass mean values only if you compute effects for a subset of the
        individuals you want to use as a benchmark.
        """
        yhat = self.compute(xdat)
        if yhat_mean is None:
            yhat_mean = np.mean(yhat, axis=1)
        if xdat_mean is None:
            xdat_mean = np.mean(xdat, axis=1)
        xdat_dtype = np.result_type(xdat, np.asarray(xdat_mean))
        tau = xdat.shape[1]
        exj = np.full([len(self.xvars), tau], float("NaN"))
        eyx = np.full([tau, len(self.yvars), len(self.xvars)], float("NaN"))
        for xind, xvar in enumerate(self.xvars):
            if not self.trans_graph.has_edge(xvar, self.final_var):
                # Without path to final_var, there is no effect on final_var
                continue

            fixed_xdat = xdat.astype(xdat_dtype, copy=True)
            fixed_xdat[xind, :] = xdat_mean[xind]
            fixed_yhat = self.compute(fixed_xdat)
            exj[xind, :] = yhat[self.final_ind] - fixed_yhat[self.final_ind]

            for yind, yvar in enumerate(self.yvars):
                if not self.graph.has_edge(xvar, yvar):
                    # Without edge, there is no mediated effect for that edge
                    continue
                if not self.trans_graph.has_edge(yvar, self.final_var):
                    # Without path to final_var, there is no effect on final_var
                    continue

                fixed_vals = fixed_xdat.T[:, xind]
                eyx[:, yind, xind] = (
                    yhat[self.final_ind]
                    - self.compute(
                        xdat,
                        fixed_from_ind=xind,
                        fixed_to_yind=yind,
                        fixed_vals=fixed_vals,
                    )[self.final_ind]
                )

        eyj = np.full([len(self.yvars), tau], float("NaN"))
        eyy = np.full([tau, len(self.yvars), len(self.yvars)], float("NaN"))
        for yind, yvar in enumerate(self.yvars):
            if not self.trans_graph.has_edge(yvar, self.final_var):
                # Without path to final_var, there is no effect on final_var
                continue

            fixed_yval = yhat_mean[yind]
            fixed_yhat = self.compute(xdat, fixed_yind=yind, fixed_yval=fixed_yval)
            eyj[yind, :] = yhat[self.final_ind] - fixed_yhat[self.final_ind]

            for yind2, yvar2 in enumerate(self.yvars):
                if not self.graph.has_edge(yvar, yvar2):
                    # Without edge, there is no mediated effect for that edge
                    continue
                if not self.trans_graph.has_edge(yvar2, self.final_var):
                    # Without path to final_var, there is no effect on final_var
                    continue

                fixed_vals = fixed_yhat.T[:, yind]
                eyy[:, yind2, yind] = (
                    yhat[self.final_ind]
                    - self.compute(
                        xdat,
                        fixed_from_ind=len(self.xvars) + yind,
                        fixed_to_yind=yind2,
                        fixed_vals=fixed_vals,
                    )[self.final_ind]
                )

        return {
            # model results
            "yhat": yhat,
            # nodes
            "xnodeeffects": exj,
            "ynodeeffects": eyj,
            # edges
            "xedgeeffects": eyx,
            "yedgeeffects": eyy,
        }

    @cached_property
    def _model_lam(self) -> Sequence[Callable]:
        """Create lambdified equations with NumPy-compatible functions."""
        lambdas = []
        self._lam_parameter_names = list(self.parameters.keys())
        ordered_vars = self.vars + self._lam_parameter_names

        # Define placeholder for vectorized max function
        vectorized_max = sympy.Function("vectorized_max")

        # Define custom translation mapping. sympy.Max takes any number of
        # arguments, np.maximum only two: a third positional argument is its
        # `out` array, so Max(a, b, c) silently became max(a, b) (and overwrote
        # c). Reduce pairwise over all arguments instead.
        # "scipy" (before "numpy") supplies vectorized special functions such as
        # erf (used by the Bachelier / normal-CDF LLPO nodes); numpy has no erf and
        # falls back to a scalar that crashes in the vectorized compute.
        custom_modules = [{"vectorized_max": _vectorized_max}, "scipy", "numpy"]

        for i, eq in enumerate(self.equations):
            # Replace sympy.Max with our placeholder
            fixed_eq = eq.subs(sympy.Max, vectorized_max)

            # Lambdify with custom NumPy mapping
            lam = sympy.lambdify(ordered_vars, fixed_eq, modules=custom_modules)
            lambdas.append(lam)

        return lambdas

    @cached_property
    def final_ind(self):
        "Index of final variable"
        return self.yvars.index(self.final_var)

    @property
    def vars(self) -> list[str]:
        return self.xvars + self.yvars

    def shrink(m: Model, remove_nodes) -> Model:  # noqa
        """Create a model  without `remove_nodes`"""
        yvars = []
        equations = []
        substitutions: list[tuple] = []
        for yvar, eq in zip(m.yvars, m.equations):
            if yvar in remove_nodes:
                substitutions.insert(0, (yvar, eq))
            else:
                yvars.append(yvar)
                equations.append(eq.subs(substitutions))

        new_model = Model(m.xvars, yvars, equations, m.final_var, m.parameters)
        return new_model
