# Report 08: `scipy/xsf` `exprel(x)` Prematurely Overflows to `+inf` for All `x in (709.783, 716.356]`

- **Package & Version:** `scipy 1.18.1` / `scipy/xsf` `main` (`022708892681a253b8d80c5f6eb457425a7eee0e`)
- **Affected File:** `include/xsf/log_exp.h:15–27` (`xsf::exprel`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/xsf` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` on both `scipy/xsf` and `scipy/scipy` confirmed zero matching issues (`scipy/xsf#661` only fixed a 1 ULP error near `-eps/2`).

## Summary

`xsf::exprel(x)` computes $(\exp(x) - 1) / x$ (exposed as `scipy.special.exprel`). The function remains finite in IEEE-754 `float64` up to $x \approx 716.35699$ (where $e^x / x = \text{DBL\_MAX} \approx 1.79769 \times 10^{308}$), and `include/xsf/log_exp.h:22` even contains an explicit overflow guard `if (x > 717) return inf;`.

However, line 26 unconditionally evaluates `std::expm1(x) / x`, whose numerator `std::expm1(x)` overflows to `+inf` at $x \approx \ln(\text{DBL\_MAX}) \approx 709.7827$. Consequently, for the entire interval $x \in (709.783, 716.356]$ — **over 6.57 units wide, covering representable outputs from $2.5 \times 10^{305}$ up to $1.796 \times 10^{308}$** — `exprel(x)` prematurely returns **`+inf`** instead of the true finite value.

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/08_scipy_xsf_exprel_premature_overflow/repro.py).

```python
import mpmath as mp
import scipy.special as sp

mp.mp.dps = 50
for x in [709.78, 710.0, 715.0, 716.356]:
    exact = float(mp.expm1(mp.mpf(x)) / mp.mpf(x))
    print(f"exprel({x}) = {sp.exprel(x)!r}  vs exact = {exact!r}")
```

### Actual vs. Expected Output (`SciPy 1.18.1` & `scipy/xsf` `main` `02270889`)

| `x` | Actual (`SciPy 1.18.1` & `xsf` `main`) | Exact (`mpmath`, 50 dps) | Patched (`exp(x-10) * (exp(10)/x)`) |
|---|---|---|---|
| `709.78` | `2.525885195968491e+305` | `2.5258851959684913e+305` | `2.5258851959684913e+305` |
| `710.0` | **`inf`** | `3.1464715016362125e+305` | `3.1464715016362129e+305` (1 ULP) |
| `715.0` | **`inf`** | `4.637121967338202e+307` | `4.6371219673382021e+307` (0 ULP) |
| `716.356` | **`inf`** | `1.7960936420298844e+308` | `1.7960936420298846e+308` (1 ULP) |
| `716.357` | `inf` | `inf` (`> DBL_MAX`) | `inf` |

## Root Cause

In `include/xsf/log_exp.h:15–27`:

```cpp
inline double exprel(double x) {
    const double eps = std::numeric_limits<double>::epsilon();
    if (std::abs(x) < eps) {
        // exprel(x) = 1 + x/2 + O(x^2) rounds to 1 - eps/2 for x < -eps/2
        return x < -eps / 2 ? 1 - eps / 2 : 1;
    }

    if (x > 717) { // near log(DBL_MAX)
        return std::numeric_limits<double>::infinity();
    }

    return std::expm1(x) / x;
}
```

The guard `x > 717` reflects the true overflow point of $e^x / x$ ($\approx 716.357$), but `std::expm1(x)` overflows earlier at $x \approx 709.783$.

## Correct Behavior & Verification

For $709 < x \le 717$:
- $e^x > 10^{307}$, so the $-1$ in $e^x - 1$ is over 307 orders of magnitude below 1 ULP of $e^x$; thus $(e^x - 1)/x = e^x / x$ to full `float64` precision.
- Since $x \in (709, 717]$ has binary exponent 9 ($\text{ulp}(x) = 2^{-43}$), subtracting the exact integer `10.0` (`x - 10.0`) is **exact with zero rounding error**, and `x - 10.0 <= 707 < 709.78` never overflows `std::exp`.
- Computing `std::exp(x - 10.0) * (exp10 / x)` (where `exp10 = 22026.465794806718`) achieves **max error `2.00 ULP`** across 20,000 points spanning `[709.0, 716.356]` against 50-digit `mpmath`, overflows cleanly at `716.357`, and passes strict Clang UBSan (`-O2 -fsanitize=undefined -fno-sanitize-recover=all`) on `xsf` `main`.

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/08_scipy_xsf_exprel_premature_overflow/fix.patch).
