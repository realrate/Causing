<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/realrate/Causing/raw/develop/images_readme/causing_logo_dark.svg">
    <img src="https://github.com/realrate/Causing/raw/develop/images_readme/causing_logo.svg" alt="Causing: CAUSal INterpretation using Graphs" width="600">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/causing/"><img src="https://img.shields.io/pypi/v/causing.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/causing/"><img src="https://img.shields.io/pypi/pyversions/causing.svg" alt="Python versions"></a>
  <a href="https://pepy.tech/project/causing"><img src="https://static.pepy.tech/badge/causing" alt="Total downloads"></a>
  <a href="https://pepy.tech/project/causing"><img src="https://static.pepy.tech/badge/causing/month" alt="Downloads per month"></a>
  <a href="https://github.com/realrate/Causing/stargazers"><img src="https://img.shields.io/github/stars/realrate/Causing" alt="GitHub stars"></a>
  <a href="https://github.com/realrate/Causing/blob/develop/LICENSE.md"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#installation"><b>Installation</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#examples"><b>Examples</b></a> ·
  <a href="https://youtu.be/GJLsjSZOk2w"><b>Video</b></a> ·
  <a href="#publications"><b>Publications</b></a> ·
  <a href="#citation"><b>Citation</b></a>
</p>

<h3 align="center">Explain why each observation differs from the average — as a colored causal graph.</h3>

<p align="center">
  <img src="https://github.com/realrate/Causing/raw/develop/images_readme/causing_hero.svg" alt="Step 1: write your model as two equations (education depends on the father's education, the wage on education and ability) and add data of 17,919 young U.S. workers. Step 2: Causing draws a colored graph explaining why one worker earns less than average." width="100%">
</p>

<p align="center"><b>Why does this worker earn less than average? A low test score outweighs a well-educated father.</b></p>

**Causing is a multivariate graphical analysis tool for Python that explains the causal effects of a given
equation system.** For every single observation it shows how much each variable contributes to the outcome
— and through which paths. You get one colored graph of total and mediation effects per observation, even
for highly nonlinear systems.

- **Input:** a dataset and an equation system in the form of SymPy equations. The variables on the
  left-hand side are caused by the variables on the right-hand side — you provide the causal structure as a
  directed acyclic graph (DAG).
- **Output:** a colored graph of quantified effects between the model variables: green pushes the result
  up, red pushes it down, grey means a small effect, and the thickness shows how strongly.

## Why Causing?

<table>
<tr>
<td width="50%" valign="top">
<h3>🎯 Individual effects</h3>
<p>Not just averages: every observation gets its own explanation — a company, a customer, a patient.</p>
</td>
<td width="50%" valign="top">
<h3>🔀 Total and mediation effects</h3>
<p>One graph shows the overall effect of each variable <em>and</em> how it flows through the intermediate variables to the outcome.</p>
</td>
</tr>
<tr>
<td valign="top">
<h3>🧮 Nonlinear and latent</h3>
<p>Works with any equation system SymPy can express — including <code>Max</code>, <code>Min</code>, <code>exp</code> or <code>erf</code> — and with unobserved variables.</p>
</td>
<td valign="top">
<h3>🔍 Transparent by construction</h3>
<p>A white-box structural model instead of a black box: explainable AI (XAI) that is easy to communicate to decision makers and regulators.</p>
</td>
</tr>
<tr>
<td valign="top">
<h3>⚡ Lightweight</h3>
<p>Built on the standard scientific Python stack (NumPy, SciPy, SymPy), graphs via Graphviz. No deep-learning framework, no GPU.</p>
</td>
<td valign="top">
<h3>🏭 Proven in practice</h3>
<p>The engine behind RealRate's AI-based financial strength ratings of insurance companies, published in a peer-reviewed journal and a Springer volume (see <a href="#publications">Publications</a>).</p>
</td>
</tr>
</table>

<p align="center"><b>🏆 3rd place, Responsible AI Development Tools — Global PyTorch Summer Hackathon 2020</b> (see <a href="#award">Award</a>)</p>

## Installation

```sh
pip install causing        # or: uv add causing
```

Causing requires Python 3.9 or newer. To draw the graphs, [Graphviz](https://graphviz.org/download/) must be
installed (e.g. `apt install graphviz`, `brew install graphviz` or `conda install graphviz`).

## Quickstart

This reproduces the graph at the top of this page — a simplified version of the
[education example](https://github.com/realrate/Causing/blob/develop/docs/education.md) with real data:

```python
from pathlib import Path

import numpy as np
from sympy import symbols

import causing.graph
from causing import Model

# 1. Your model: the equations in order of computation
FatherEdu, Ability, Education, Wage = symbols(["FatherEdu", "Ability", "Education", "Wage"])
m = Model(
    xvars=[FatherEdu, Ability],          # observed causes
    yvars=[Education, Wage],             # caused variables, in order of computation
    equations=(
        11.8 + 0.1 * FatherEdu,          # Education in years of schooling
        Education + Ability - 5,         # Wage in dollars per hour
    ),
    final_var=Wage,                      # the result to explain
)

# 2. Your data: 17,919 observations of young U.S. workers (NLSY), one column per observation
url = "https://raw.githubusercontent.com/realrate/Causing/develop/causing/examples/input/education.csv"
data = np.loadtxt(url, delimiter=",").reshape(-1, 10).T
xdat = data[[7, 5]]                      # father's education, ability (test score)

# 3. Your answer: the effects for every observation, the graph for observation no. 164
effects = m.calc_effects(xdat)
graphs = causing.graph.annotated_graphs(m, effects, ids=[str(i) for i in range(xdat.shape[1])])
causing.graph.create_graphs([g for g in graphs if g.graph["id"] == "164"], Path("output"))
```

The graph is written as SVG file `output/IME_164.svg`. Worker no. 164 has a father with 17 years of
schooling (average: 11.7), which adds **+0.53 $/h** via his own education, but a low test score costs
**−0.99 $/h** — in total he earns **0.46 $/h less** than the average.

## How it works

For each observation, Causing sets one variable at a time to its average value and recomputes the whole
equation system — all downstream variables adjust. The resulting change of the final variable is the
**total effect** of that variable for this observation. This is an intervention in the sense of Pearl's
do-calculus; for small changes it corresponds to the total derivative used in the
[2020 paper](https://doi.org/10.13140/RG.2.2.31524.83848).

- **Node values** show the total effect of a variable on the final variable of interest.
- **Edge values** split this total effect over the outgoing edges: these are the **mediation effects**.
  Outgoing edges sum up to the node value; incoming edges do not.
- All effects are measured relative to the average of all observations, so every observation can be
  benchmarked against the average.

The graph combining total and mediation effects is called the **Individual Mediation Effects (IME)** graph.

| Causing is | Causing is NOT |
| --- | --- |
| ✅ causal model given | ❌ causal search / discovery |
| ✅ DAG — directed acyclic graph | ❌ cyclic, undirected, or bidirected graph |
| ✅ structural model | ❌ reduced model |
| ✅ small and big data | ❌ big data requirement |

The most important restriction is that you need to specify the causal model, i.e. the causal ordering.
Exogenous variables are assumed to be observed and deterministic; many endogenous variables may be
unobserved.

## Examples

The wage model at the top of this page is a simplified version of the education example (two of its three
equations, same coefficients). All examples are in
[causing/examples/models.py](https://github.com/realrate/Causing/blob/develop/causing/examples/models.py).
After cloning the repository, run any of them with `python -m causing.examples <name>`; the graphs are
written as SVG files to the `output` folder.

| Example | What it shows | Name |
| --- | --- | --- |
| [Simple model](https://github.com/realrate/Causing/blob/develop/causing/examples/models.py#L16-L36) | latent variables, nonlinear mediation chain (below) | `example` |
| [Education and wages](https://github.com/realrate/Causing/blob/develop/docs/education.md) | real-world data: wages of young American workers | `education` |
| [Direct observation](https://github.com/realrate/Causing/blob/develop/causing/examples/models.py#L39-L55) | single equation, no latent variables | `example2` |
| [Opposing effects](https://github.com/realrate/Causing/blob/develop/causing/examples/models.py#L58-L76) | a positive and a negative path that partly cancel | `example3` |
| [Kink at zero](https://github.com/realrate/Causing/blob/develop/causing/examples/models.py#L163-L175) | `Max(X, 0)` — non-smooth functions | `heaviside` |

### Example 1: a simple model

```text
Y1 = X1
Y2 = X2 + 2 · Y1²
Y3 = Y1 + Y2          (final variable of interest)
```

The data consists of 200 observations with mean(X<sub>1</sub>) = 3 and mean(X<sub>2</sub>) = 2.
Y<sub>1</sub> and Y<sub>2</sub> are latent (unobserved), Y<sub>3</sub> is observed.

The graph below shows observation no. 1. There is one green path from X<sub>1</sub>
through Y<sub>1</sub> and Y<sub>2</sub> to Y<sub>3</sub>: X<sub>1</sub> is the main cause for
Y<sub>3</sub> being above average, with an effect of **+29.8**. This is slightly reduced by X<sub>2</sub>
(−0.968). In total, Y<sub>3</sub> is **+27.1** above average. (In nonlinear models the effects need not
add up exactly — here because of the Y<sub>1</sub>² term.) You understand at one glance why.

<p align="center">
  <img src="https://github.com/realrate/Causing/raw/develop/images_readme/IME_1.svg" alt="Individual Mediation Effects graph for observation no. 1 of the simple example" width="420">
</p>

### Example 2: education and wages

A real-world example from social sciences: how the wage earned by young American workers is determined
by their educational attainment, family characteristics, and test scores. The data are from Koop and
Tobias (2004) — 17,919 observations of 2,178 individuals from the National Longitudinal Survey of Youth
(NLSY). The graph below explains the wage of observation no. 32: an above-average father's education
raises his own education and thus the wage, while the age-driven potential experience lowers it.

<p align="center">
  <img src="https://github.com/realrate/Causing/raw/develop/images_education/IME_32.svg" alt="Individual Mediation Effects graph for observation no. 32 in the education example" width="640">
</p>

- 🎬 5-minute introductory video: [Causing Introduction Video](https://youtu.be/GJLsjSZOk2w)
- 📄 Detailed analysis: [Example: Education and Wages](https://github.com/realrate/Causing/blob/develop/docs/education.md)

### Example 3: insurance ratings

RealRate uses Causing to rate the financial strength of insurance companies and to explain each rating —
which balance sheet and income figures drive a company's rating up or down. The method is introduced in
Bartel (2020), where the equation system is represented as a sparse *structural neural network* whose
nodes are the model variables and whose edge weights are the effects; see the
[publications](#publications).

## Award

<p align="center">
  <a href="https://pytorch.org/blog/announcing-the-winners-of-the-2020-global-pytorch-summer-hackathon/">
    <img src="https://github.com/realrate/Causing/raw/develop/images_readme/causing_award_pytorch_hackathon_2020.svg" alt="3rd place, Responsible AI Development Tools, Global PyTorch Summer Hackathon 2020" width="100%">
  </a>
</p>

Causing won **3rd place in the category Responsible AI Development Tools** at the **Global PyTorch Summer
Hackathon 2020** — among more than 2,500 participants from 114 countries
([announcement](https://pytorch.org/blog/announcing-the-winners-of-the-2020-global-pytorch-summer-hackathon/),
[project page](https://devpost.com/software/realrate-explainable-ai-for-company-ratings)). The
prize-winning version was written single-handedly by Holger Bartel — an economist and data scientist, not
a professional software developer, and in the days before AI coding assistants.

At that time, Causing used PyTorch to estimate the model parameters. Since 2022, parameter estimation is
part of RealRate's rating engine, and the open-source library concentrates on what makes Causing unique:
the causal interpretation of a given model. This needs only the standard scientific Python stack, so
Causing stays small and easy to install — and you can plug in parameters estimated with PyTorch or any
other tool.

## Publications

Publications on Causing and its application to insurance ratings:

- Bartel, H. (2020). *Causal Analysis — With an Application to Insurance Ratings.*
  DOI: [10.13140/RG.2.2.31524.83848](https://doi.org/10.13140/RG.2.2.31524.83848) ·
  [ResearchGate](https://www.researchgate.net/publication/339091133)
- Bartel, H. (2020). *Explainable Artificial Intelligence (XAI) in Ratings.* Talk, KI Community Meetup.
  [ResearchGate](https://www.researchgate.net/publication/344992217)
- Bartel, H., Kraft, M., & Leidner, J. L. (2023). Erklärbare Künstliche Intelligenz am Beispiel von
  Ratings deutscher Lebensversicherungsunternehmen [in German]. *Zeitschrift für die gesamte
  Versicherungswissenschaft*, 112, 3–32. DOI: [10.3790/zverswiss.2023.04.Bartel.etal](https://doi.org/10.3790/zverswiss.2023.04.Bartel.etal)
- Bartel, H., Kraft, M., & Leidner, J. L. (2023). Erklärbare Künstliche Intelligenz und Geschäftsmodell
  am Beispiel von Unternehmensratings [in German]. In L. Heim & S. Gerth (Eds.), *Entrepreneurship der
  Zukunft*. Springer Gabler. DOI: [10.1007/978-3-658-42060-4_8](https://doi.org/10.1007/978-3-658-42060-4_8)

More publications: [realrate.ai/scientific-publications](https://realrate.ai/scientific-publications)

### Further reading

Causing builds on the classical literature on path analysis, structural equation models, and causal
mediation analysis:

- Wright, S. (1921). Correlation and Causation. *Journal of Agricultural Research*, 20(7), 557–585.
- Wright, S. (1934). The Method of Path Coefficients. *Annals of Mathematical Statistics*, 5(3), 161–215.
  DOI: [10.1214/aoms/1177732676](https://doi.org/10.1214/aoms/1177732676)
- Baron, R. M., & Kenny, D. A. (1986). The Moderator–Mediator Variable Distinction in Social
  Psychological Research. *Journal of Personality and Social Psychology*, 51(6), 1173–1182.
  DOI: [10.1037/0022-3514.51.6.1173](https://doi.org/10.1037/0022-3514.51.6.1173)
- Bollen, K. A. (1989). *Structural Equations with Latent Variables.* Wiley.
  DOI: [10.1002/9781118619179](https://doi.org/10.1002/9781118619179)
- Robins, J. M., & Greenland, S. (1992). Identifiability and Exchangeability for Direct and Indirect
  Effects. *Epidemiology*, 3(2), 143–155. DOI: [10.1097/00001648-199203000-00013](https://doi.org/10.1097/00001648-199203000-00013)
- Pearl, J. (2001). Direct and Indirect Effects. *Proceedings of the 17th Conference on Uncertainty in
  Artificial Intelligence (UAI)*, 411–420.
- Koop, G., & Tobias, J. L. (2004). Learning about Heterogeneity in Returns to Schooling. *Journal of
  Applied Econometrics*, 19(7), 827–849. DOI: [10.1002/jae.744](https://doi.org/10.1002/jae.744)
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
  DOI: [10.1017/CBO9780511803161](https://doi.org/10.1017/CBO9780511803161)
- Imai, K., Keele, L., & Tingley, D. (2010). A General Approach to Causal Mediation Analysis.
  *Psychological Methods*, 15(4), 309–334. DOI: [10.1037/a0020761](https://doi.org/10.1037/a0020761)
- VanderWeele, T. J. (2015). *Explanation in Causal Inference: Methods for Mediation and Interaction.*
  Oxford University Press.

## Citation

If you use Causing in your research, please cite:

```bibtex
@techreport{bartel2020causal,
  author = {Bartel, Holger},
  title  = {Causal Analysis -- With an Application to Insurance Ratings},
  year   = {2020},
  doi    = {10.13140/RG.2.2.31524.83848}
}
```

## Contributing

Contributions are welcome! Please open an [issue](https://github.com/realrate/Causing/issues) or a pull
request. See [docs/contributing.md](https://github.com/realrate/Causing/blob/develop/docs/contributing.md)
for the development setup, and the [releases](https://github.com/realrate/Causing/releases) for the change
history.

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=realrate/Causing&type=Date)](https://www.star-history.com/#realrate/Causing&Date)

## License and contact

Causing is free software written in Python 3 and available under the
[MIT license](https://github.com/realrate/Causing/blob/develop/LICENSE.md). It is developed by
[RealRate](https://realrate.ai), an AI rating agency aiming to re-invent the rating market by using AI,
interpretability, and avoiding any conflict of interest.

Dr. Holger Bartel — [holger.bartel@realrate.ai](mailto:holger.bartel@realrate.ai?subject=[Causing]) —
[drbartel.com](https://drbartel.com)
