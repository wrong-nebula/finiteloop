# Report 15: `scipy.stats.ecdf` `.cdf.evaluate(NaN)` Returns `1.0` and `.sf.evaluate(NaN)` Returns `0.0` (and Confidence Intervals Return `[1.0, 1.0]`)

- **Package & Version:** `scipy 1.18.1` (verified still present on `scipy/scipy` `main`, `scipy/stats/_survival.py`)
- **Affected Functions:** `scipy.stats.ecdf(...).cdf.evaluate`, `.sf.evaluate`, and `.confidence_interval().low/high.evaluate` (plus underlying `scipy.interpolate.interp1d(..., kind='previous'/'next'/'nearest')`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/scipy` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed zero matching issues/PRs.

## Summary

Evaluating an empirical distribution function returned by `scipy.stats.ecdf` at `np.nan` silently returns **`1.0`** for the CDF, **`0.0`** for the SF, and **`[1.0, 1.0]`** for the confidence interval bounds instead of propagating `NaN` (unlike every other distribution in `scipy.stats`, e.g., `norm.cdf(np.nan) == nan`, `rv_histogram(...).cdf(np.nan) == nan`):

```python
e = scipy.stats.ecdf([1.0, 2.0, 3.0])
e.cdf.evaluate([0.0, np.nan, 2.0])                 # array([0.        , 1.        , 0.66666667])
e.sf.evaluate([0.0, np.nan, 2.0])                  # array([1.        , 0.        , 0.33333333])
e.cdf.confidence_interval().low.evaluate(np.nan)   # array(1.)
e.cdf.confidence_interval().high.evaluate(np.nan)  # array(1.)
```

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/15_scipy_stats_ecdf_evaluate_nan/repro.py).

## Root Cause

In `scipy/stats/_survival.py` (`EmpiricalDistributionFunction.__init__` and `evaluate`):

```python
        x = np.insert(q, [0, len(q)], [-np.inf, np.inf])
        y = np.insert(p, [0, len(p)], [f0, f1])
        self._f = interpolate.interp1d(x, y, kind='previous',
                                       assume_sorted=True)

    def evaluate(self, x):
        return self._f(x)
```

`interpolate.interp1d(..., kind='previous')` uses `np.searchsorted(self.x, x_new, side='right') - 1`. Because `np.searchsorted` places `NaN` past the end of the sorted `x` array (returning `len(x)`), `x_new = np.nan` silently indexes `y[-1] = f1` (`1.0` for CDF, `0.0` for SF).

## Proposed Minimal Patch & Regression Test

In `EmpiricalDistributionFunction.evaluate(self, x)`, propagate `NaN` entries in `x` explicitly (`np.where(np.isnan(x), np.nan, self._f(x))`, preserving array/scalar shape and fixing `.cdf`, `.sf`, and `.confidence_interval().low/high` simultaneously).

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/15_scipy_stats_ecdf_evaluate_nan/fix.patch).
