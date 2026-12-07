# Report 12: `scipy/xsf` `shichi(x)` Prematurely Overflows to `(inf, inf)` for All `|x| in (710.476, 717.049]`

- **Package & Version:** `scipy 1.18.1` / `scipy/xsf` `main` (`022708892681a253b8d80c5f6eb457425a7eee0e`)
- **Affected File:** `include/xsf/cephes/shichi.h:222–234` (`xsf::cephes::shichi`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/xsf` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` on `scipy/xsf` confirmed PR `#584` was about branch-cut signs and PR `#581` was about `exp1`/`expi`; none addressed real `shichi(x)` premature overflow on `(710.476, 717.049]`.

## Summary

`xsf::cephes::shichi(double x, double &si, double &ci)` computes the hyperbolic sine and cosine integrals $\text{Shi}(x)$ and $\text{Chi}(x)$ (exposed as `scipy.special.shichi`). For large $|x|$, $\text{Shi}(x) \sim \text{Chi}(x) \sim \frac{e^{|x|}}{2|x|}$, which remains finite in IEEE-754 `double` up to $|x| \approx 717.049$ (where $\frac{e^x}{2x} \approx 1.797 \times 10^{308} \le \text{DBL\_MAX}$).

However, `include/xsf/cephes/shichi.h:232–233` directly evaluates `cxx::cosh(x) / x` and `cxx::sinh(x) / x`, whose numerators overflow `double` at $|x| \approx \ln(2 \cdot \text{DBL\_MAX}) \approx 710.47586$. Consequently, for the entire interval $|x| \in (710.476, 717.049]$ — **over 6.57 units wide, covering representable outputs from $2.5 \times 10^{305}$ up to $1.795 \times 10^{308}$** — `shichi(x)` prematurely overflows to `(±inf, +inf)`!

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/12_scipy_xsf_shichi_premature_overflow/repro.py).

```python
import mpmath as mp
import scipy.special as sp

mp.mp.dps = 50
for x in [710.0, 710.5, 712.5, 715.0, 717.0, 717.048, 717.05]:
    got = sp.shichi(x)
    es, ec = float(mp.shi(mp.mpf(x))), float(mp.chi(mp.mpf(x)))
    print(f"x={x:7.3f}: actual={got!r}  exact=({es!r}, {ec!r})")
```

### Actual vs. Expected Output (`SciPy 1.18.1` & `scipy/xsf` `main` `02270889`)

| `x` | Actual (`SciPy 1.18.1` & `xsf` `main`) | Exact (`mpmath`, 50 dps) | Patched ULP Error |
|---|---|---|---|
| `710.000` | `(1.5754578441031003e+305, 1.5754578441031003e+305)` | `1.5754578441031007e+305` | `1.0 ULP` |
| `710.500` | **`(inf, inf)`** | `2.595660343353147e+305` | `1.0 ULP` |
| `712.500` | **`(inf, inf)`** | `1.9125566872973194e+306` | **`0.0 ULP`** |
| `715.000` | **`(inf, inf)`** | `2.3218128351852855e+307` | **`0.0 ULP`** |
| `717.000` | **`(inf, inf)`** | `1.7108083299905491e+308` | `1.0 ULP` |
| `717.048` | **`(inf, inf)`** | `1.7948095738098468e+308` | **`0.0 ULP`** |
| `717.050` | `(inf, inf)` | `(inf, inf)` (`> DBL_MAX`) | `0.0 ULP` |

## Root Cause & Verified Fix

For $709 < x \le 718$:
- $e^{-x} < 10^{-307}$, so $\cosh(x) = \sinh(x) = \frac{1}{2} e^x$ to full IEEE-754 `double` precision (their difference $e^{-x}$ is 615 orders of magnitude smaller than $e^x$).
- Since $x \in (709, 718]$ has binary exponent 9, `x - 10.0` is **exact with zero rounding error**, and `cxx::exp(x - 10.0)` never overflows.
- Computing `double scale = cxx::exp(x - 10.0) * (half_exp10 / x); double val = scale * (a + b / x);` achieves `0–1 ULP` accuracy across `(710.476, 717.049]` against 50-digit `mpmath`, preserves odd/even signs for negative `x` (line 235 `if (sign) si = -si;`), preserves `±inf` / `NaN`, and passes strict Clang UBSan (`-O2 -fsanitize=undefined -fno-sanitize-recover=all`) on `xsf` `main`.

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/12_scipy_xsf_shichi_premature_overflow/fix.patch).
