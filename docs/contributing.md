<p align="center">
  <a href="https://github.com/realrate/Causing"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/realrate/Causing/raw/develop/images_readme/causing_logo_dark.svg">
    <img src="https://github.com/realrate/Causing/raw/develop/images_readme/causing_logo.svg" alt="Causing" width="360">
  </picture></a>
</p>

# Contributing to Causing

[← Back to Causing](https://github.com/realrate/Causing#contributing)

Contributions are welcome — bug reports, ideas, and pull requests alike. Please open an
[issue](https://github.com/realrate/Causing/issues) to discuss larger changes first. Every pull request
runs the linters and checks that the example outputs stay exactly the same.

## Development setup

All commands are executed in the repository's root directory. It is recommended to use a virtual
environment:

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # causing plus pre-commit
```

The tests and examples draw graphs, so [Graphviz](https://graphviz.org/download/) must be installed as
well (e.g. `apt install graphviz`, `brew install graphviz` or `conda install graphviz`).

## Everyday commands

| Task | Command |
| --- | --- |
| Run the unit tests | `make test` |
| Run all examples and check that their outputs are unchanged | `make verify-output` |
| Run the linters on changed files | `make lint` |
| Run the linters on all files | `make lint-all` |
| Run a single example | `python -m causing.examples education` |

The examples are `example`, `example2`, `example3`, `education` and `heaviside`
(see [causing/examples/models.py](https://github.com/realrate/Causing/blob/develop/causing/examples/models.py)).
Their results are written to the `output` folder; `make verify-output` fails if any number changes.

## Golden tests

`tests/test_golden.py` checks that every change reproduces the stored reference results in
`tests/golden/` — the effects of all examples plus further cases (Max/Min with many arguments, erf,
piecewise functions, parameters, long latent chains, a larger synthetic model) and the generated DOT
text. By default the numbers must agree to a relative tolerance of 1e-12. For refactorings, require
bit-identical results:

```sh
CAUSING_GOLDEN_EXACT=1 python -m unittest tests.test_golden
```

Only if a change is *meant* to alter the results, regenerate the references with
`python -m tests.make_golden` and explain the differences in the pull request.

## Linting and hooks

This repository uses [pre-commit](https://pre-commit.com) to manage linting and pre-commit hooks. The
configured linters are listed in
[.pre-commit-config.yaml](https://github.com/realrate/Causing/blob/develop/.pre-commit-config.yaml).
To prevent committing files that violate the linting rules, install the git hook once after cloning:

```sh
pre-commit install
```

## Pull requests

1. Fork the repository and create a branch from `develop`.
2. Add a test for your change — ideally one that fails without it.
3. Make sure `make test`, `make verify-output` and `make lint-all` pass.
4. Open a pull request against `develop` with a short description of the problem and the fix.

[← Back to Causing](https://github.com/realrate/Causing#contributing)
