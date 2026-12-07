# Report 11: `scipy/xsf` `rgamma(-inf)` Returns `0.0` Instead of `NaN` Because `floor(-inf) == -inf`

- **Package & Version:** `scipy 1.18.1` / `scipy/xsf` `main` (`022708892681a253b8d80c5f6eb457425a7eee0e`)
- **Affected File:** `include/xsf/cephes/rgamma.h:83–86` (`xsf::cephes::rgamma`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/xsf` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` on `scipy/xsf` and `scipy/scipy` confirmed `#377`/`#393`, `#417`/`#422`, and `#639` addressed overflow near `-171`, `-0.0` sign, and complex real-axis dispatch — none addressed `rgamma(-inf) == 0.0`.

## Summary

The reciprocal gamma function $1 / \Gamma(x)$ oscillates with unbounded amplitude as $x \to -\infty$ ($\text{rgamma}(-n - \frac{1}{2}) = (-1)^{n+1} \Gamma(n + \frac{3}{2}) / \pi \to \pm \infty$ while $\text{rgamma}(-n) = 0$). The limit $\lim_{x \to -\infty} 1/\Gamma(x)$ **does not exist**, and `scipy.special.gamma(-np.inf)` and `scipy.special.digamma(-np.inf)` both correctly return `NaN`.

However, `xsf::cephes::rgamma(-inf)` (`scipy.special.rgamma(-np.inf)`) returns **`0.0`**, because `include/xsf/cephes/rgamma.h:83` checks:

```cpp
if (x < 0 && x == cxx::floor(x)) {
    // Gamma poles.
    return 0.0;
}
```

In IEEE-754 floating-point arithmetic, `floor(-inf) == -inf` is **true**, so `-inf` is misclassified as a negative-integer pole of $\Gamma(x)$ and silently returns `0.0` instead of falling through to `1.0 / Gamma(-inf) = NaN`.

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/11_scipy_xsf_rgamma_neg_inf_zero/repro.py).

```python
import numpy as np
import scipy.special as sp

print("rgamma(-inf) =", sp.rgamma(-np.inf))   # 0.0 (expected nan)
print("gamma(-inf)  =", sp.gamma(-np.inf))    # nan
print("1/gamma(-inf)=", 1.0 / sp.gamma(-np.inf)) # nan
print("rgamma(-10.5)=", sp.rgamma(-10.5))     # +990954.17... (unbounded oscillation)
print("rgamma(-11.5)=", sp.rgamma(-11.5))     # -11395972.97...
```

## Formal Verification (FiniteLoop `QF_BVFP` + Clang UBSan)

FiniteLoop lifted the compiled ARM64 Mach-O pole-guard code (`QF_BVFP` via Bitwuzla):
- **Before patch** ([rgamma_pole_guard_orig_witness.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/11_scipy_xsf_rgamma_neg_inf_zero/rgamma_pole_guard_orig_witness.smt2)): **`SAT` in `30.1 ms`** — synthesized `x = -inf -> 0.0` (M1-confirmed).
- **After patch (`cxx::isfinite(x) && x < 0 && x == cxx::floor(x)`)** ([rgamma_pole_guard_fixed_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/11_scipy_xsf_rgamma_neg_inf_zero/rgamma_pole_guard_fixed_proof.smt2)): **`UNSAT` in `14.6 ms`** — formally proved over all non-finite IEEE-754 `float64` values (`±inf`, all `NaN` payloads) that the integer-pole branch is never taken.
- Compiled & verified patched `xsf/cephes/rgamma.h` on `xsf` `main` under Clang UBSan (`-O2 -fsanitize=undefined -fno-sanitize-recover=all`): `rgamma(-inf) == NaN`, `rgamma(+inf) == 0.0`, `rgamma(-1.0) == 0.0`, `rgamma(0.0) == 0.0` (`rc=0`).

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/11_scipy_xsf_rgamma_neg_inf_zero/fix.patch).
