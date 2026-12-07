# Wave 2 Report 02 — `scipy` / `scipy/xsf`: `ellipeinc(phi, -inf)` Returns `+inf` for Negative `phi` and `phi == 0`

> **Status:** Confirmed unfixed on `scipy/xsf` `main` (`022708892681a253b8d80c5f6eb457425a7eee0e`); **zero** matching open or closed issues/PRs on `scipy/xsf` or `scipy/scipy`. Held locally (**NOT submitted upstream**).

---

## 1. Package & Version

- **Package:** `scipy 1.18.1` / `scipy/xsf` (`main` `022708892681a253b8d80c5f6eb457425a7eee0e`, `include/xsf/cephes/ellie.h:202–203`).
- **Public API:** `scipy.special.ellipeinc(phi, m)` (`xsf::cephes::ellie(double phi, double m)`).

---

## 2. Minimal Self-Contained Reproducer

See [`repro.py`](./repro.py):

```python
import numpy as np
import scipy.special as sp

print(sp.ellipeinc(-1.0, -np.inf))   # Actual: +inf   Expected: -inf
print(sp.ellipeinc( 0.0, -np.inf))   # Actual: +inf   Expected: 0.0
print(sp.ellipeinc(-0.0, -np.inf))   # Actual: +inf   Expected: -0.0
```

### Expected vs. Actual Output

The incomplete elliptic integral of the second kind is
$$E(\phi, m) = \int_0^\phi \sqrt{1 - m \sin^2\theta}\, d\theta,$$
which is strictly odd in $\phi$ ($E(-\phi, m) = -E(\phi, m)$) and identically zero at $\phi = 0$ for every finite $m \le 1$.

| Call | Actual (`SciPy 1.18.1` / `xsf main`) | Finite limit (`m = -1e100`) | Expected |
|---|---:|---:|---:|
| `ellipeinc(-1.0, -inf)` | **`+inf`** | `-4.5970e+49` | **`-inf`** |
| `ellipeinc(-0.5, -inf)` | **`+inf`** | `-1.2242e+49` | **`-inf`** |
| `ellipeinc(-0.0, -inf)` | **`+inf`** | `0.0` | **`-0.0`** |
| `ellipeinc(0.0, -inf)` | **`+inf`** | `0.0` | **`0.0`** |
| `ellipeinc(+1.0, -inf)` | `+inf` | `+4.5970e+49` | `+inf` |

Notice also that `ellipeinc(-inf, -inf)` returns `-inf` (via `if (cxx::isinf(phi)) return phi;`), so `ellipeinc(phi, -inf)` has a sign discontinuity between `phi = -inf` (`-inf`) and every finite negative `phi` (`+inf`).

---

## 3. Root Cause & Minimal Patch

In `include/xsf/cephes/ellie.h:202–203`:
```cpp
if (cxx::isinf(m))
    return -m;
```
It unconditionally returns `-m` (`+inf`), ignoring the sign and zero value of `phi`.

**Proposed 1-line fix** ([`fix.patch`](./fix.patch)):
```cpp
if (cxx::isinf(m))
    return (phi == 0.0) ? phi : cxx::copysign(-m, phi);
```
Tested directly against `scipy/xsf` `main` headers with Apple Clang 16 `-fsanitize=undefined,float-cast-overflow -fno-sanitize-recover=all` (`rc=0`).

---

## 4. FiniteLoop Formal Verification

- **Bug witness (`SAT`, 35.24 ms, M1-confirmed):** [`ellie_oddness_bug_witness.smt2`](./ellie_oddness_bug_witness.smt2) synthesizes `(phi = -1.0625, m = -inf)` where `ellie(-phi, m) = +inf` disagrees with `-ellie(phi, m) = -inf`.
- **Fix proof (`UNSAT`, 17.30 ms, Bitwuzla dual-solver confirmed):** [`ellie_oddness_fix_proof.smt2`](./ellie_oddness_fix_proof.smt2) proves `ellie_guard(-phi, m) == -ellie_guard(phi, m)` bit-for-bit (`ieee_strict`, including signed zeros) over all $2^{128}$ `(phi, m)` IEEE-754 double pairs.

---

## 5. Upstream Status

- Live GitHub CLI dedup (`gh issue list` + `gh pr list` on `scipy/xsf` and `scipy/scipy`, plus `scipy/xsf#359`, `#378`, `#405`, `#648`): **no existing issue or PR** covers `ellipeinc(phi, -inf)`.
- Reported upstream: https://github.com/scipy/xsf/issues/676 (2026-12-05).
