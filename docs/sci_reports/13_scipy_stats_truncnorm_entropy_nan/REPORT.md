# Report 13: `scipy.stats.truncnorm.entropy(a, b)` Returns `NaN` for All One-Sided Truncations (`(0, inf)`) and Moderate Tails (`a >= 8.3`)

- **Package & Version:** `scipy 1.18.1` (verified still present on `scipy/scipy` `main`, `scipy/stats/_continuous_distns.py:10457–10464`)
- **Affected Function:** `scipy.stats.truncnorm.entropy` (`truncnorm_gen._entropy`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/scipy` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed zero matching issues/PRs (`#17874` originally added the formula 3 years ago).

## Summary

`scipy.stats.truncnorm.entropy(a, b)` returns **`NaN`** on two major classes of completely valid, normal-scale inputs where `truncnorm.mean`, `.var`, `.pdf`, and `.cdf` all succeed to full precision:

1. **Every one-sided truncation (`a = -np.inf` or `b = np.inf`), including the standard half-normal `truncnorm.entropy(0.0, np.inf)`:**
   Because `b * _norm_pdf(b)` evaluates `inf * 0.0 = NaN`, `truncnorm.entropy(0.0, np.inf)` returns `NaN` instead of `0.7257913526447274` (`halfnorm.entropy()`).
2. **Every positive-tail truncation with `a >= 8.3` (e.g., `truncnorm.entropy(8.5, 9.5)` or `truncnorm.entropy(10.0, 11.0)`):**
   Because `_norm_cdf(a)` rounds to `1.0` in `float64` for `a >= 8.3`, `Z = B - A` underflows to `0.0`, producing `log(0) + (+inf) = -inf + inf = NaN`.

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/13_scipy_stats_truncnorm_entropy_nan/repro.py).

```python
import numpy as np
import scipy.stats as st

print("truncnorm.entropy(0, inf)  =", st.truncnorm.entropy(0.0, np.inf))  # nan (expected 0.725791352645)
print("halfnorm.entropy()         =", st.halfnorm.entropy())               # 0.725791352645
print("truncnorm.entropy(-inf, 0) =", st.truncnorm.entropy(-np.inf, 0.0)) # nan (expected 0.725791352645)
print("truncnorm.entropy(8.5, 9.5)=", st.truncnorm.entropy(8.5, 9.5))     # nan (expected -1.16753524357)
print("truncnorm.entropy(10, 11)  =", st.truncnorm.entropy(10.0, 11.0))   # nan (expected -1.32216885402)
print("truncnorm.mean(10, 11)     =", st.truncnorm.mean(10.0, 11.0))      # 10.098068 (works!)
```

### Actual vs. Expected Output (`SciPy 1.18.1`, verified on `main`, vs. 60-digit `mpmath`)

| `(a, b)` | Actual (`truncnorm.entropy`) | Exact (`mpmath`, 60 dps) | Patched (log-space) | Rel. Error |
|---|---|---|---|---|
| `(-1.0, 1.0)` | `0.682785934289` | `0.682785934289` | `0.682785934289` | `4.88e-16` |
| `(0.0, inf)` | **`nan`** | `0.725791352645` | `0.725791352645` | `0.00e+00` |
| `(-inf, 0.0)` | **`nan`** | `0.725791352645` | `0.725791352645` | `0.00e+00` |
| `(8.5, 9.5)` | **`nan`** | `-1.16753524357` | `-1.16753524357` | `3.48e-13` |
| `(10.0, 11.0)` | **`nan`** | `-1.32216885402` | `-1.32216885402` | `1.29e-13` |
| `(30.0, 31.0)` | **`nan`** | `-2.40341041164` | `-2.40341041162` | `6.51e-12` |
| `(100.0, inf)` | **`nan`** | `-3.60537011104` | `-3.60537011017` | `2.41e-10` |

## Root Cause

In `scipy/stats/_continuous_distns.py:10457–10464` (`main`):

```python
    def _entropy(self, a, b):
        A = _norm_cdf(a)
        B = _norm_cdf(b)
        Z = B - A
        C = np.log(np.sqrt(2 * np.pi * np.e) * Z)
        D = (a * _norm_pdf(a) - b * _norm_pdf(b)) / (2 * Z)
        h = C + D
        return h
```

Both `Z = B - A` (catastrophic cancellation to `0` for `a >= 8.3`) and `a * _norm_pdf(a)` / `b * _norm_pdf(b)` (`±inf * 0 = NaN` for infinite bounds) fail needlessly, even though `_log_gauss_mass(a, b)` already exists in `_continuous_distns.py` and is used by `truncnorm._pdf`, `_logpdf`, and `_stats`.

## Proposed Minimal Patch & Regression Test

Compute $\ln Z = \text{\_log\_gauss\_mass}(a, b)$, evaluate $C = \frac{1}{2}\ln(2\pi e) + \ln Z$, and compute each boundary term as `0.5 * x * exp(-0.5 * log(2*pi) - 0.5 * x^2 - log_z)` when `x` is finite and `0.0` when `x` is infinite.

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/13_scipy_stats_truncnorm_entropy_nan/fix.patch).
