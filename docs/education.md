<p align="center">
  <a href="https://github.com/realrate/Causing"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/realrate/Causing/raw/develop/images_readme/causing_logo_dark.svg">
    <img src="https://github.com/realrate/Causing/raw/develop/images_readme/causing_logo.svg" alt="Causing" width="360">
  </picture></a>
</p>

# Example: education and wages

[← Back to Causing](https://github.com/realrate/Causing#examples)

How is the wage earned by young American workers determined by their educational attainment, family
characteristics, and test scores? This real-world example shows how Causing explains the wage of a
single worker — and along which paths each cause acts.

| At a glance | |
| --- | --- |
| **Data** | National Longitudinal Survey of Youth (NLSY), 1979–1993 |
| **Observations** | 17,919 observations of 2,178 young men in the U.S. |
| **Model** | 3 equations, 6 exogenous variables, no latent variables |
| **Final variable** | hourly wage (WAGE) |
| **Run it** | `python -m causing.examples education` |
| **Video** | [5-minute introduction](https://youtu.be/GJLsjSZOk2w) |

## Results


This is the Individual Mediation Effects (IME) graph for observation no. 32. The total effects of a
variable on WAGE are shown in the nodes. They are split up over the outgoing edges, yielding the
mediation effects shown on the edges. Only EDUC has more than one outgoing edge to be interpreted in this
way.

<p align="center">
  <img src="https://github.com/realrate/Causing/raw/develop/images_education/IME_32.svg" alt="Individual Mediation Effects (IME) for observation no. 32" width="640">
</p>

This worker is aged 25 and his strongest disadvantage is being so young and having low potential
experience, reducing his wage by 52 cents. However, he showed high ability in his test scores
(+39 cents). And due to his father's long schooling (16 years instead of the average of 12 years), his
education is also above average (13.2 years instead of 12.6 years in the median). In total, this worker
earns 20 cents per hour above average.

The total effect of education is decomposed into two antagonistic direct effects. The positive effect is
passed directly to the wage, the negative effect is passed to potential experience — longer education
means shorter potential experience. In total, the net effect is positive, increasing wages by 34 cents
per hour. The graph allows us to distinguish between the different antagonistic causes.

The observed exogenous and predicted endogenous variables for observation no. 32, sorted by their total
effect on WAGE (effects are measured relative to the mean; the median is shown for orientation):

| Variable | Observation no. 32 | Median (for orientation) | Total effect on WAGE |
| --- | ---: | ---: | ---: |
| ABILITY | 0.44 | 0.21 | +0.39 |
| EDUC | 13.20 | 12.60 | +0.34 |
| FATHERED | 16.00 | 12.00 | +0.21 |
| WAGE | 12.04 | 11.88 | +0.20 |
| SIBLINGS | 2.00 | 3.00 | +0.06 |
| BRKNHOME | 0.00 | 0.00 | +0.04 |
| MOTHERED | 12.00 | 12.00 | +0.03 |
| AGE | 25.00 | 26.00 | −0.52 |
| POTEXPER | 6.80 | 8.50 | −0.86 |

## Takeaway

With one graph per worker, Causing shows not only *that* a wage is above or below average, but *why* —
and through which intermediate variables each cause acts, even when effects work in opposite directions.

## The data

This case study is based on research and data from Gary Koop and Justin L. Tobias, "Learning about
Heterogeneity in Returns to Schooling", *Journal of Applied Econometrics*, 19(7), 2004, pp. 827–849
([DOI 10.1002/jae.744](https://doi.org/10.1002/jae.744),
[working paper](https://www.economics.uci.edu/files/docs/workingpapers/2001-02/Tobias-07.pdf)).
It is from the empirical education literature.

This panel data set consists of 17,919 observations from N = 2,178 individuals. It contains the wage
earnings history for young workers in the U.S. from 1979 until 1993. The data are taken from the
National Longitudinal Survey of Youth (NLSY)
([Koop, Tobias (2004) Labor Market Experience Data](http://people.stern.nyu.edu/wgreene/Econometrics/PanelDataSets.htm)).

The NLSY is a rich panel study of 12,686 individuals in total ranging in age from 14–22 as of the first
interview date in 1979. It contains detailed information on the earnings and wages, educational
attainment, family characteristics, and test scores of the sampled individuals.

Koop and Tobias (2004) use a version of the NLSY which allows one to obtain an earnings history until
1993. To abstract from selection issues in employment, and to remain consistent with the majority of the
literature, they focus on the outcomes of white males in the NLSY. They restrict attention to those
individuals who are active in the labor force for a good portion of each year, being at least 16 years
of age in the given year, who reported working at least 30 weeks a year and at least 800 hours per year.
They also deleted observations when the reported hourly wage is less than $1 or greater than $100 per
hour, when education decreases across time for an individual, or when the reported change in years of
schooling over time is not consistent with the change in time from consecutive interviews. As such, they
are careful to delete individuals whose education is clearly mismeasured.

| # | Variable | Meaning | Used |
| --- | --- | --- | --- |
| 0 | PERSONID | person id (1 to 2,178) | no |
| 1 | EDUC | education (years of schooling) | yes |
| 2 | LOGWAGE | log of the hourly wage at the most recent job, in 1993 dollars | as WAGE (not logged) |
| 3 | POTEXPER | potential experience (= AGE − EDUC − 5) | yes |
| 4 | TIMETRND | time trend (1 in 1979, incrementing by year) | no |
| 5 | ABILITY | cognitive ability measured by test score | yes |
| 6 | MOTHERED | mother's education (highest grade completed, in years) | yes |
| 7 | FATHERED | father's education (highest grade completed, in years) | yes |
| 8 | BRKNHOME | dummy for residence in a broken home at age 14 | yes |
| 9 | SIBLINGS | number of siblings | yes |

Variables 0 to 4 vary over time, variables 5 to 9 are time-invariant. The standardized test score is
constructed from the 10 component tests of the Armed Services Vocational Aptitude Battery (ASVAB)
administered to the NLSY participants in 1980. Since individuals varied in age, each of the 10 tests is
first residualized on age, and the test score is defined as the first principal component of the
standardized residuals.

Koop and Tobias (2004) analyze the reduced form since heterogeneity in the reduced form will be of the
identical form as that in the structural form. In contrast, we are interested in structural causal
relations. Since heterogeneity across individuals is not in our focus, we ignore the person's id.
Further, we do not use the time dimension and therefore ignore the time trend. We reconstruct the AGE
variable from the definition POTEXPER = AGE − EDUC − 5 and use it as an exogenous variable.

## The model

The model comprises just three equations. There are six exogenous variables (FATHERED, MOTHERED,
SIBLINGS, BRKNHOME, ABILITY, AGE). All variables are observed, there are no latent variables. Our final
variable of interest is the hourly wage. The parameter signs are based on domain knowledge and their
values are set to be roughly consistent with the data.

```text
EDUC     = 13 + 0.1 · (FATHERED − 12) + 0.1 · (MOTHERED − 12) − 0.1 · SIBLINGS − 0.5 · BRKNHOME
POTEXPER = Max(AGE − EDUC − 5, 0)
WAGE     = 7 + 1 · (EDUC − 12) + 0.5 · POTEXPER + 1 · ABILITY
```

1. **Education** is a constant plus a positive effect for parents having been schooled for more than
   12 years. Negative effects are expected in the case of siblings or a broken home: education increases
   by 0.1 years if the father's (or mother's) education increases by one year, each sibling reduces it by
   0.1 years, and a broken home by half a year on average.
2. **Potential experience** is simply the number of years after schooling as defined by Koop and Tobias (2004).
   It is never negative, therefore `Max(…, 0)` — note that in SymPy some operators are special, e.g.
   `Max()` instead of `max()`.
3. **Wages** are a base constant plus positive effects from education, potential experience, and ability.

The equation constants only model the levels; they do not affect the effects, which compare each
individual with the average.

See the [full model source code](https://github.com/realrate/Causing/blob/develop/causing/examples/models.py#L79-L160).

[← Back to Causing](https://github.com/realrate/Causing#examples)
