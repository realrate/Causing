"""Reference cases for the golden tests (see tests/make_golden.py and tests/test_golden.py).

Each case returns a model and its input data. The cases cover the shipped examples plus
patterns that occur in real-world models: Max/Min with many arguments, the normal CDF via
erf (Bachelier formula), piecewise functions, parameters, long chains of latent variables,
integer input data, and a larger synthetic model.
"""

import numpy as np
import sympy
from sympy import symbols

from causing.examples import models
from causing.model import Model


def max_min_many_args():
    X1, X2, X3, Y1, Y2, Y3 = symbols(["X1", "X2", "X3", "Y1", "Y2", "Y3"])
    m = Model(
        xvars=[X1, X2, X3],
        yvars=[Y1, Y2, Y3],
        equations=(
            sympy.Max(X1, X2, 0),
            sympy.Min(X2, X3, Y1, 1),
            Y1 + 2 * Y2 + sympy.Max(X1 - X3, 0, Y2),
        ),
        final_var=Y3,
    )
    rng = np.random.default_rng(1)
    return m, rng.normal(size=(3, 50))


def erf_bachelier():
    """Bachelier-type node r * Phi(r / s) + s * phi(r / s) with Phi, phi via erf/exp."""
    R, S, Y1, Y2 = symbols(["R", "S", "Y1", "Y2"])
    z = R / S
    Phi = (1 + sympy.erf(z / sympy.sqrt(2))) / 2
    phi = sympy.exp(-(z**2) / 2) / sympy.sqrt(2 * sympy.pi)
    m = Model(
        xvars=[R, S],
        yvars=[Y1, Y2],
        equations=(R * Phi + S * phi, 100 + 3 * Y1 - R),
        final_var=Y2,
    )
    rng = np.random.default_rng(2)
    xdat = np.vstack([rng.normal(0, 2, 60), rng.uniform(0.5, 3, 60)])
    return m, xdat


def piecewise():
    X1, X2, Y1, Y2 = symbols(["X1", "X2", "Y1", "Y2"])
    m = Model(
        xvars=[X1, X2],
        yvars=[Y1, Y2],
        equations=(
            sympy.Piecewise((X1**2, X1 > 0), (X1 / 2, True)),
            Y1 + sympy.Abs(X2),
        ),
        final_var=Y2,
    )
    rng = np.random.default_rng(3)
    return m, rng.normal(size=(2, 40))


def with_parameters():
    X1, X2, Y1, Y2, a, b = symbols(["X1", "X2", "Y1", "Y2", "a", "b"])
    m = Model(
        xvars=[X1, X2],
        yvars=[Y1, Y2],
        equations=(a * X1 + X2, b * Y1**2 - X2),
        final_var=Y2,
        parameters={"a": 1.5, "b": 0.25},
    )
    rng = np.random.default_rng(4)
    return m, rng.normal(1, 1, size=(2, 30))


def latent_chain():
    n = 8
    X = symbols(["X1", "X2"])
    Y = symbols([f"Y{i}" for i in range(1, n + 1)])
    eqs = [X[0] + 0.5 * X[1]]
    for i in range(1, n):
        prev = Y[i - 1]
        eqs.append(sympy.log(1 + sympy.exp(prev)) + 0.1 * X[i % 2] * prev)
    m = Model(xvars=list(X), yvars=list(Y), equations=tuple(eqs), final_var=Y[-1])
    rng = np.random.default_rng(5)
    return m, rng.normal(size=(2, 40))


def integer_xdat():
    X1, Y1 = symbols(["X1", "Y1"])
    m = Model(xvars=[X1], yvars=[Y1], equations=(X1,), final_var=Y1)
    return m, np.array([[0, 1, 2, 7]])


def synthetic_large():
    """30 endogenous variables, each depending on up to three earlier variables."""
    rng = np.random.default_rng(6)
    nx, ny = 6, 30
    X = list(symbols([f"X{i}" for i in range(1, nx + 1)]))
    Y = list(symbols([f"Y{i}" for i in range(1, ny + 1)]))
    eqs = []
    for i in range(ny):
        pool = X + Y[:i]
        idx = rng.choice(len(pool), size=min(3, len(pool)), replace=False)
        parents = [pool[j] for j in idx]
        w = rng.uniform(-1, 1, size=len(parents)).round(2)
        kind = i % 4
        lin = sum(float(wi) * p for wi, p in zip(w, parents))
        if kind == 0:
            eq = lin
        elif kind == 1:
            eq = sympy.Max(lin, 0) + 0.1 * parents[0]
        elif kind == 2:
            eq = sympy.tanh(lin) * 2
        else:
            eq = lin + 0.05 * parents[0] * parents[-1]
        eqs.append(eq)
    m = Model(xvars=X, yvars=Y, equations=tuple(eqs), final_var=Y[-1])
    return m, rng.normal(size=(nx, 80))


CASES = {
    "example": models.example,
    "example2": models.example2,
    "example3": models.example3,
    "education": models.education,
    "heaviside": models.heaviside,
    "max_min_many_args": max_min_many_args,
    "erf_bachelier": erf_bachelier,
    "piecewise": piecewise,
    "with_parameters": with_parameters,
    "latent_chain": latent_chain,
    "integer_xdat": integer_xdat,
    "synthetic_large": synthetic_large,
}

# graphs whose DOT text is stored as reference (first observations of each case)
DOT_IDS = 3
