# Add Gini bounds for rates with suppressed counts

Public administrative tables may suppress regional counts while still reporting a total. This proposal adds `GiniBounds` to calculate the range of Gini coefficients for regional rates that is consistent with the published table. The calculation uses each region's population and requires at least one published count.

```python
from inequality import GiniBounds

bounds = GiniBounds(
    [10, 8, 12, 9, None, None],
    population=[100_000, 100_000, 100_000, 100_000, 25_000, 50_000],
    total=44,
    suppressed=[False, False, False, False, True, True],
)
round(bounds.lower, 3), round(bounds.upper, 3)  # (0.116, 0.243)
```

The method subtracts the sum of published counts from the total. It then lists the cases in which the suppressed counts are positive integers and sum to the remainder. The existing Gini calculation is applied to the rates for each case. With complete counts, both bounds equal `Gini(counts / population).g`. Tests cover this agreement, the worked example, DataFrame columns, invalid inputs, and the limit on the number of cases.

Banks, Glinnan, and Komarova study bounds for inequality measures under a broader range of constraints. This PR focuses on suppressed counts that are positive integers and share a known total. A related application to public Japanese claims data is described in our preprint and archived with its analysis code. [Related statistical work](https://arxiv.org/abs/2512.07709v3) · [Study preprint](https://doi.org/10.64898/2026.09.14.26362780) · [Archived study code and data](https://doi.org/10.7910/DVN/FJNBCK)

The local test suite passed all 105 tests and doctests.

The initial implementation of the bounds calculation was drafted with Anthropic's Claude Opus 5 and revised in Grok Build (version 3.33.23) with OpenAI's GPT-6.2 Sol model enabled. OpenAI Codex assisted with adapting the code for PySAL and preparing the tests and documentation.

Feedback on whether this belongs beside `Gini`, and on the input API, would be welcome.
