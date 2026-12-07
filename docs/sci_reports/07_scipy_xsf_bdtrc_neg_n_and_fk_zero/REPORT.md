# Report 07: `scipy/xsf` `bdtrc` Returns `1.0` for Invalid Negative `n` (`n < 0`) and Checks `k == 0` Instead of `fk == 0`

- **Package & Version:** `scipy 1.18.1` / `scipy/xsf` `main` (`022708892681a253b8d80c5f6eb457425a7eee0e`)
- **Affected File:** `include/xsf/cephes/bdtr.h:163–195` (`xsf::cephes::bdtrc`)
- **Upstream Status:** **Unreported & unfixed** on `scipy/xsf` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` on both `scipy/xsf` and `scipy/scipy` confirmed zero matching issues/PRs (`scipy/xsf#353` was about `bdtri` cancellation, and `#358` was about `incbet` iteration count).

## Summary

`xsf::cephes::bdtrc(k, n, p)` (the binomial survival function $\sum_{j=\lfloor k \rfloor + 1}^{n} \binom{n}{j} p^j (1-p)^{n-j}$, exposed as `scipy.special.bdtrc`) has **two distinct bugs** on completely normal-scale inputs:

1. **Missing `n < 0` domain check (`bdtr.h:171–178`):**
   - `bdtrc` checks `if (p < 0.0 || p > 1.0 || n < fk)` and then `if (fk < 0) return 1.0;`, **never validating `n < 0`**!
   - Whenever `n < 0` and `floor(k) <= n` (for example `bdtrc(-1, -1, 0.5)` or `bdtrc(-10, -5, 0.5)`), `n < fk` is false and `fk < 0` is true, so `bdtrc` silently returns **`1.0`** instead of **`NaN`** (and does not set `SF_ERROR_DOMAIN`).
   - By contrast, `bdtr(-1, -1, 0.5)` returns `NaN` (because `bdtr` checks `fk < 0 || n < fk`, which rejects `n < 0`), and `nbdtrc(-1, -1, 0.5)` / `pdtrc(-1, -1)` / `scipy.stats.binom.sf(-1, -1, 0.5)` all return `NaN`.
2. **Typo `if (k == 0)` instead of `if (fk == 0)` (`bdtr.h:185`):**
   - Both `bdtr` (line 215) and `bdtri` (line 243) use `if (fk == 0)` for the $k \in [0, 1)$ fast/accurate branch, because `bdtrc` is defined on $\lfloor k \rfloor$.
   - `bdtrc` line 185 mistakenly tests `if (k == 0)`, so any non-integer $k \in (0, 1)$ (e.g. `k = 0.5`) bypasses `-expm1(dn * log1p(-p))` and falls into `incbet(1.0, dn, p)`, losing **3+ digits of accuracy** (`1.72e-13` relative error at `bdtrc(0.5, 10**6, 1e-15)` vs exact `0` error at `bdtrc(0.0, 10**6, 1e-15)`).

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/07_scipy_xsf_bdtrc_neg_n_and_fk_zero/repro.py).

```python
import mpmath as mp
import scipy.special as sp
import scipy.stats as st

print("bdtrc(-1, -1, 0.5)  =", sp.bdtrc(-1, -1, 0.5), " (bdtr:", sp.bdtr(-1, -1, 0.5), "binom.sf:", st.binom.sf(-1, -1, 0.5), ")")
print("bdtrc(-10, -5, 0.5) =", sp.bdtrc(-10, -5, 0.5), " (bdtr:", sp.bdtr(-10, -5, 0.5), ")")

mp.mp.dps = 50
exact = float(-mp.expm1(10**6 * mp.log1p(-mp.mpf("1e-15"))))
c0 = sp.bdtrc(0.0, 10**6, 1e-15)
c05 = sp.bdtrc(0.5, 10**6, 1e-15)
print(f"bdtrc(0.0, 1e6, 1e-15) = {c0:.17g} (rel err = {abs(c0-exact)/exact:.2e})")
print(f"bdtrc(0.5, 1e6, 1e-15) = {c05:.17g} (rel err = {abs(c05-exact)/exact:.2e})")
```

### Actual vs. Expected Output (`SciPy 1.18.1` & `scipy/xsf` `main` `02270889`)

| Call | Actual (`SciPy 1.18.1` & `xsf` `main`) | Expected / Exact (`mpmath`) |
|---|---|---|
| `bdtrc(-1, -1, 0.5)` | `1.0` | `nan` (domain error, matching `bdtr` & `binom.sf`) |
| `bdtrc(-10, -5, 0.5)` | `1.0` | `nan` (domain error) |
| `bdtrc(0.0, 10**6, 1e-15)` | `9.999999995000006e-10` (rel err `0.00e+00`) | `9.999999995000006e-10` |
| `bdtrc(0.5, 10**6, 1e-15)` | `9.99999999500173e-10` (rel err `1.72e-13`) | `9.999999995000006e-10` (identical to `k = 0.0`) |

## Root Cause

In `include/xsf/cephes/bdtr.h:171–194`:

```cpp
        if (p < 0.0 || p > 1.0 || n < fk) {
            set_error("bdtrc", SF_ERROR_DOMAIN, NULL);
            return cxx::numeric_limits<double>::quiet_NaN();
        }

        if (fk < 0) {
            return 1.0;
        }
        ...
        dn = n - fk;
        if (k == 0) {
            if (p < .01)
                dk = -expm1(dn * cxx::log1p(-p));
            else
                dk = 1.0 - cxx::pow(1.0 - p, dn);
        } else {
            dk = fk + 1;
            dk = incbet(dk, dn, p);
        }
```

## Formal Verification (FiniteLoop `QF_BVFP` + Clang UBSan)

FiniteLoop lifted the compiled ARM64 Mach-O domain-guard prefix of `bdtrc(double k, int n, double p)` (`QF_BVFP` with Bitwuzla):
- **Before patch:** **`SAT` in `24.7 ms`** — synthesized `(k = -1.5, n = -2, p = 1.0)` returning `1.0` instead of `NaN` ([bdtrc_guard_orig_witness.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/07_scipy_xsf_bdtrc_neg_n_and_fk_zero/bdtrc_guard_orig_witness.smt2)).
- **After patch (`n < 0 || n < fk`):** **`UNSAT` in `23.6 ms`** — formally proved over all `2^160` `(k, n, p)` combinations that every `int32` `n < 0` returns `NaN` ([bdtrc_guard_fixed_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/07_scipy_xsf_bdtrc_neg_n_and_fk_zero/bdtrc_guard_fixed_proof.smt2)).
- Compiled & verified patched `xsf/cephes/bdtr.h` against `xsf` `main` under `clang++ -O2 -fsanitize=undefined -fno-sanitize-recover=all` (`rc=0`).

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/07_scipy_xsf_bdtrc_neg_n_and_fk_zero/fix.patch).
