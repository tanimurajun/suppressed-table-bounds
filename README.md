# Bounds for inequality metrics from tabular data with suppressed counts

[![PyPI version](https://img.shields.io/pypi/v/suppressed-table-bounds)](https://pypi.org/project/suppressed-table-bounds/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/suppressed-table-bounds/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-green)](https://github.com/tanimurajun/suppressed-table-bounds/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/github/1493187473.svg)](https://doi.org/10.5281/zenodo.25731157)

Public statistical tables may contain suppressed cells. When those cells affect a summary statistic, it can be useful to report the range of values consistent with the published data.

This project calculates bounds for four measures of inequality and dispersion: the Gini coefficient, P90/P10, the coefficient of variation, and the upper-to-lower quintile ratio.

## Input assumptions

- The table contains published counts, suppressed counts, and a published total equal to the sum of both sets of counts.
- Each suppressed count is a positive integer. Published zeros remain zero.
- The table may use "secondary suppression". When only one count falls below the reporting threshold, the next smallest count is also suppressed to prevent the small count from being recovered from the published total.
- The table must contain at least one published count. Some NDB Open Data tables publish only the total and suppress every component count. Those tables are outside the supported input scope.

## Algorithm

1. Subtract the sum of the published counts from the published total. The difference is the combined count in the suppressed cells.
2. List every case in which the suppressed counts are positive integers and add up to the remaining count.
3. Evaluate the statistic on each completed table. The minimum and maximum over all cases are the bounds.

Note that secondary suppression can hide counts at or above the reporting threshold. The calculation therefore uses only two constraints on the suppressed counts: they are positive integers and, together with the published counts, they add up to the published total.

## Example: Gini bounds

Consider event counts for six fictional areas. In this example, positive counts of 5 or less are suppressed and zero counts are published.

![Figure 1. The published counts for areas A–D sum to 39, out of 44 in total. The remaining five events give four possible pairs for areas E and F.](https://raw.githubusercontent.com/tanimurajun/suppressed-table-bounds/main/figures/suppressed-rate-bounds.png)

In Figure 1, the published counts sum to 39, leaving 5 events across areas E and F. The possible pairs are (1, 4), (2, 3), (3, 2), and (4, 1). The pair (1, 1) adds up to 2 and is therefore incompatible with the published total.

In this example, we calculate the Gini coefficient of the area-level rates, giving each area equal weight. The lowest Gini is **0.116**, from (2, 3), and the highest is **0.243**, from (4, 1), both rounded. These are called **sharp bounds** because at least one case consistent with the published table attains each endpoint. The Python function `rate_metrics` computes the Gini coefficient. [Implementation](https://github.com/tanimurajun/suppressed-table-bounds/blob/main/suppressed_table_bounds.py)

## Other measures

The same cases can be evaluated with other measures (Figure 2).

![Figure 2. The same four cases give bounds of 0.116–0.243 for Gini, 1.57–2.80 for P90/P10, 0.211–0.446 for the coefficient of variation, and 2.00–8.00 for the upper-to-lower quintile ratio.](https://raw.githubusercontent.com/tanimurajun/suppressed-table-bounds/main/figures/metric-comparison.png)

- **P90/P10** divides the 90th percentile of the rates by the 10th percentile.
- **Coefficient of variation** divides the population standard deviation by the mean.
- **Upper-to-lower quintile ratio** divides the sum of rates in the top fifth by that in the bottom fifth. The number of areas in each fifth is rounded to the nearest whole number, with a minimum of one.

## Installation

The package requires Python 3.10 or later and NumPy 1.22 or later. Pip installs NumPy if needed. [Package requirements](https://github.com/tanimurajun/suppressed-table-bounds/blob/main/pyproject.toml)

Install the package from [PyPI](https://pypi.org/project/suppressed-table-bounds/) with the following command.

```sh
python -m pip install suppressed-table-bounds
```

To install from a local copy of the repository, run `python -m pip install .` in the directory containing `pyproject.toml`.

## Usage

`rate_bounds` calculates bounds for the Gini coefficient, P90/P10, the coefficient of variation, and the upper-to-lower quintile ratio of regional rates.

```python
from suppressed_table_bounds import rate_bounds

result = rate_bounds(
    [10, 8, 12, 9, None, None],
    population=[100_000, 100_000, 100_000, 100_000, 25_000, 50_000],
    total=44,
    suppressed=[False, False, False, False, True, True],
)
result.bounds["p90_p10"]  # about (1.57, 2.80)
```

### Custom statistics

`allocation_bounds` accepts a function that receives one completed table per row and returns one value per row for each named statistic. For example, the following code bounds the difference between the largest and smallest counts.

```python
import numpy as np
from suppressed_table_bounds import allocation_bounds

result = allocation_bounds(
    [None, 3, None],
    total=9,
    suppressed=[True, False, True],
    evaluate=lambda tables: {"count_range": np.ptp(tables, axis=1)},
)
result.bounds["count_range"]  # (0.0, 4.0)
```

Both functions report the number of possible cases, the bounds for each statistic, and the number of cases for which each statistic is undefined.

### Using PySAL’s Gini

`rate_bounds` computes the Gini coefficient directly using NumPy. Users can also combine `allocation_bounds` with the established [`Gini`](https://pysal.org/inequality/stable/generated/inequality.gini.Gini.html) implementation in PySAL’s `inequality` package.

```python
import numpy as np
from inequality.gini import Gini
from suppressed_table_bounds import allocation_bounds

population = np.array([100_000, 100_000, 100_000, 100_000, 25_000, 50_000])


def evaluate_gini(tables):
    rates = tables / population
    return {"gini": [Gini(row).g for row in rates]}


result = allocation_bounds(
    [10, 8, 12, 9, None, None],
    total=44,
    suppressed=[False, False, False, False, True, True],
    evaluate=evaluate_gini,
)
lower, upper = result.bounds["gini"]
print(f"{lower:.3f} to {upper:.3f}")  # 0.116 to 0.243
```

Here, `allocation_bounds` passes the completed tables to `evaluate_gini`, which computes the regional rates for each table and passes them to PySAL’s `Gini`.

The resulting bounds (0.116–0.243) agree with those obtained using `rate_bounds`.

## Computational cost

Suppose the counts in *c* suppressed cells (*c* ≥ 1) sum to *R*. The number of possible tables is

*K* = <sub>R−1</sub>C<sub>c−1</sub> = (*R* − 1)! / [(*c* − 1)! (*R* − *c*)!].

For *n* areas, `rate_bounds` evaluates all *K* tables in O(*K n* log *n*) time on average. It stops before enumeration if *K* exceeds 5,000,000.

If only the upper bound of the Gini coefficient is of interest, at most *c* tables need to be evaluated ([PySAL PR #128](https://github.com/pysal/inequality/pull/128#issuecomment-7818011276)). Each table assigns *R* − *c* + 1 counts to a different suppressed cell and one count to each of the others. This reduces the average computation time to O(*c n* log *n*).

For the lower bound, an even split (up to a difference of one count) suffices when the suppressed areas have equal populations. This need not hold when populations differ.

Extending the lower-bound method to unequal populations requires further work. Neither refinement has been implemented.

## Related software

We thank the PySAL developers for the `inequality` package. Its implementation of the Gini coefficient served as a reference for this project.

[PySAL repository](https://github.com/pysal/pysal) · [PySAL `inequality` repository](https://github.com/pysal/inequality)

Rey, S. J., & Anselin, L. (2010, first published online in 2009). PySAL: A Python Library of Spatial Analytical Methods. In M. M. Fischer & A. Getis (Eds.), *Handbook of Applied Spatial Analysis* (pp. 175–193). Springer. [Chapter DOI](https://doi.org/10.1007/978-3-642-03647-7_11)

## Related application and code

We used this approach to describe the geographic distribution of health insurance billing rates from tables with suppressed counts in Japan's NDB Open Data. The study is described in the preprint, and the analysis code is archived in Harvard Dataverse. [Study preprint](https://doi.org/10.64898/2026.09.14.26362780) · [Archived study code and data](https://doi.org/10.7910/DVN/FJNBCK)

## Citation

If you use this package in your research, please consider citing the version you used or acknowledging the software. See [CITATION.cff](https://github.com/tanimurajun/suppressed-table-bounds/blob/main/CITATION.cff) for citation details.

Tanimura, J. (2026). *suppressed-table-bounds* (v0.1.1) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25731158](https://doi.org/10.5281/zenodo.25731158)

## License

[BSD 3-Clause License](https://github.com/tanimurajun/suppressed-table-bounds/blob/main/LICENSE) © 2026 Jun Tanimura.

## AI assistance

The initial implementation of the bounds calculation was drafted with Anthropic's Claude Opus 5 and revised in Grok Build (version 3.33.23) with OpenAI's GPT-6.2 Sol model enabled. OpenAI Codex assisted with adapting the code for PySAL and preparing the tests and documentation.
