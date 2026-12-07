# Report 06: `scipy/xsf` `pseudo_huber` and `huber` Silently Drop `NaN` Inputs (`pseudo_huber(NaN, 0.0) == 0.0`)

- **Package & Version:** `scipy 1.18.1` / `scipy/xsf` `main` (`022708892681a253b8d80c5f6eb457425a7eee0e`)
- **Affected File:** `include/xsf/convex_analysis.h:85–116` (`xsf::huber`, `xsf::pseudo_huber`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/xsf` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` on both `scipy/xsf` and `scipy/scipy` confirmed `scipy/xsf#362` and PR `#518` only fixed overflow/underflow in `kl_div`/`pseudo_huber`; neither addressed `NaN` propagation.

## Summary

In `include/xsf/convex_analysis.h` (translated to C++ in 2026), `entr`, `kl_div`, and `rel_entr` all guard `if (cxx::isnan(...))` on their first line, but **`huber` and `pseudo_huber` omit `NaN` checks entirely**. As a result, `NaN` inputs are silently swallowed into valid numeric values (`0.0` or `+inf`) on completely normal-scale inputs:

- `scipy.special.pseudo_huber(np.nan, 0.0)` returns **`0.0`** (should be `NaN`)
- `scipy.special.pseudo_huber(0.0, np.nan)` returns **`0.0`** (should be `NaN`)
- `scipy.special.pseudo_huber(-1.0, np.nan)` returns **`+inf`** (should be `NaN`)
- `scipy.special.huber(-1.0, np.nan)` returns **`+inf`** (should be `NaN`)

Note also the inconsistency right next to each other: `huber(np.nan, 0.0) == nan` and `huber(0.0, np.nan) == nan`, while `pseudo_huber(np.nan, 0.0) == 0.0` and `pseudo_huber(0.0, np.nan) == 0.0`. In ML/statistical loss evaluation, silently turning a `NaN` residual or `NaN` scale parameter into `0.0` loss masks missing/corrupted data.

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/repro.py).

```python
import numpy as np
import scipy.special as sp

print("pseudo_huber(nan, 0.0) =", sp.pseudo_huber(np.nan, 0.0))   # 0.0 (expected nan)
print("pseudo_huber(0.0, nan) =", sp.pseudo_huber(0.0, np.nan))   # 0.0 (expected nan)
print("pseudo_huber(-1., nan) =", sp.pseudo_huber(-1.0, np.nan))  # inf (expected nan)
print("huber(-1.0, nan)       =", sp.huber(-1.0, np.nan))         # inf (expected nan)
```

### Actual vs. Expected Output (`SciPy 1.18.1` & `scipy/xsf` `main` `02270889`)

| Call | Actual (`SciPy 1.18.1` & `xsf` `main`) | Expected |
|---|---|---|
| `pseudo_huber(nan, 0.0)` | `0.0` | `nan` |
| `pseudo_huber(0.0, nan)` | `0.0` | `nan` |
| `pseudo_huber(-1.0, nan)` | `inf` | `nan` |
| `huber(-1.0, nan)` | `inf` | `nan` |

## Root Cause

In `include/xsf/convex_analysis.h:85–116`:

```cpp
XSF_HOST_DEVICE inline double huber(double delta, double r) {
    if (delta < 0) {
        return cxx::numeric_limits<double>::infinity();
    } ...
}

XSF_HOST_DEVICE inline double pseudo_huber(double delta, double r) {
    if (delta < 0) {
        return cxx::numeric_limits<double>::infinity();
    } else if (delta == 0 || r == 0) {
        return 0;
    } ...
}
```

When either argument is `NaN`:
- `delta < 0` still fires when `delta < 0` and `r` is `NaN`, returning `+inf` in both `huber` and `pseudo_huber`.
- `delta == 0 || r == 0` short-circuits when either argument is `0.0` and the other is `NaN`, returning `0.0` in `pseudo_huber`.

## Formal Verification (FiniteLoop `QF_BVFP` on Compiled ARM64 `.o` + Clang UBSan)

FiniteLoop lifted the actual compiled ARM64 Mach-O object code (`clang++ -O2 -std=c++17`) of `xsf::huber` and `xsf::pseudo_huber` from `xsf` `main`:

- **Before patch (`nan_propagates`):**
  - `xsf::huber`: **`SAT` in `49.0 ms`** (`(-1.0, -nan) -> +inf`, M1-confirmed) — [huber_orig_nan_witness.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/huber_orig_nan_witness.smt2)
  - `xsf::pseudo_huber`: **`SAT` in `208.5 ms`** (`(-inf, -nan) -> +inf`, M1-confirmed) — [pseudo_huber_orig_nan_witness.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/pseudo_huber_orig_nan_witness.smt2)
- **After patch (all 4 specs proved `UNSAT` via Bitwuzla over all $2^{128}$ `float64` pairs):**
  - `huber_fixed | nan_propagates`: **`UNSAT` in `15.5 ms`** — [huber_fixed_nan_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/huber_fixed_nan_proof.smt2)
  - `huber_fixed | nonnegative`: **`UNSAT` in `77.3 ms`** — [huber_fixed_nonneg_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/huber_fixed_nonneg_proof.smt2)
  - `pseudo_huber_fixed | nan_propagates`: **`UNSAT` in `19.1 ms`** — [pseudo_huber_fixed_nan_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/pseudo_huber_fixed_nan_proof.smt2)
  - `pseudo_huber_fixed | nonnegative`: **`UNSAT` in `128.3 ms`** — [pseudo_huber_fixed_nonneg_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/pseudo_huber_fixed_nonneg_proof.smt2)
- Compiled & verified under `clang++ -O2 -fsanitize=undefined -fno-sanitize-recover=all` against `xsf` `main` (`rc=0`).

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/06_scipy_xsf_huber_pseudo_huber_nan/fix.patch).
