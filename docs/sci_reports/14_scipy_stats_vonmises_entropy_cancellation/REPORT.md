# Report 14: `scipy.stats.vonmises.entropy(kappa)` Suffers Catastrophic Cancellation and Collapses to `0.0` for Large `kappa`

- **Package & Version:** `scipy 1.18.1` (verified still present on `scipy/scipy` `main`, `scipy/stats/_continuous_distns.py:11355–11365`)
- **Affected Function:** `scipy.stats.vonmises.entropy` (`vonmises_gen._entropy`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/scipy` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed PR `#17485` ("increase range of vonmises entropy") introduced the `i0e`/`i1e` rewrite 4 years ago, leaving behind catastrophic cancellation between `-kappa * i1e/i0e` and `+kappa`.

## Summary

`scipy.stats.vonmises.entropy(kappa)` computes:

```python
return (-kappa * sc.i1e(kappa) / sc.i0e(kappa) +
        np.log(2 * np.pi * sc.i0e(kappa)) + kappa)
```

As $\kappa \to \infty$, $\text{i1e}(\kappa)/\text{i0e}(\kappa) = 1 - \frac{1}{2\kappa} + O(\kappa^{-2})$, so the first term is $-\kappa + 0.5 + O(\kappa^{-1})$ while the last term is $+\kappa$. Adding them suffers severe catastrophic cancellation — and because Python evaluates the `+` left-to-right, `(-kappa + log(2*pi*i0e(kappa))) + kappa` **completely swallows the logarithmic term**, collapsing the entropy to **`0.0`** for all $\kappa \ge 10^{17}$ even though the exact entropy is large and negative ($\approx \frac{1}{2}\ln(2\pi e / \kappa) \to -\infty$):

- `vonmises.entropy(1e12)` returns `-12.396484375` vs exact `-12.3965720248` (loses 11 digits)
- `vonmises.entropy(1e16)` returns **`-18.0`** vs exact `-17.0017422107` (off by **1.0 full nat**)
- `vonmises.entropy(1e20)` returns **`0.0`** vs exact `-21.6069123967`
- `vonmises.entropy(1e200)` returns **`0.0`** vs exact `-228.839570766`

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/14_scipy_stats_vonmises_entropy_cancellation/repro.py).

```python
import numpy as np
import scipy.stats as st

for k in [1e6, 1e12, 1e16, 1e20, 1e100, 1e200]:
    asymp = 0.5 * np.log(2 * np.pi * np.e / k)
    print(f"kappa={k:6.0e}: actual={st.vonmises.entropy(k)!r:22s} exact≈{asymp:.10f}")
```

### Actual vs. Expected Output (`SciPy 1.18.1`, verified on `main`, vs. 60-digit `mpmath`)

| `kappa` | Actual (`vonmises.entropy`) | Exact (`mpmath`, 60 dps) | Patched | Rel. Error |
|---|---|---|---|---|
| `1e4` | `-3.186206651` | `-3.18620665091` | `-3.18620665091` | `4.88e-15` |
| `1e6` | `-5.48881649587` | `-5.48881649578` | `-5.48881649578` | `0.00e+00` |
| `1e12` | `-12.396484375` | `-12.3965720248` | `-12.3965720248` | `0.00e+00` |
| `1e16` | **`-18.0`** | `-17.0017422107` | `-17.0017422107` | `0.00e+00` |
| `1e20` | **`0.0`** | `-21.6069123967` | `-21.6069123967` | `0.00e+00` |
| `1e100` | **`0.0`** | `-113.710316116` | `-113.710316116` | `0.00e+00` |
| `1e200` | **`0.0`** | `-228.839570766` | `-228.839570766` | `0.00e+00` |

## Root Cause & Verified Fix

For $\kappa \ge 10^4$, the exact asymptotic expansion of $h(\kappa) = \ln(2\pi I_0(\kappa)) - \kappa I_1(\kappa)/I_0(\kappa)$ is:

$$h(\kappa) = \frac{1}{2}\ln\left(\frac{2\pi e}{\kappa}\right) + \frac{1}{4\kappa} + \frac{3}{16\kappa^2} + \frac{47}{192\kappa^3} + \frac{61}{128\kappa^4} + O(\kappa^{-5})$$

Because $\kappa^{-5} \le 10^{-20} < \epsilon_{\text{mach}}$ for $\kappa \ge 10^4$, this 4-term Horner polynomial has **zero cancellation** and achieves full IEEE-754 `float64` precision (`0.00e+00` to `4.88e-15` relative error) across `[1e4, 1e308]`. For $\kappa < 10^4$, writing `np.log(2 * np.pi * i0e) + kappa * (1 - i1e / i0e)` also avoids unnecessary cancellation in the intermediate regime.

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/14_scipy_stats_vonmises_entropy_cancellation/fix.patch).
