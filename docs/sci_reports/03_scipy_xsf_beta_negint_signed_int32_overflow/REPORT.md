# Wave 2 Report 03 — `scipy` / `scipy/xsf`: Signed 32-Bit `int` Overflow in `beta_negint` / `lbeta_negint` (`1 - a`) Returns `+inf` for Finite Negative-Integer `beta` / `betaln` Starting at `a = -2147483647`

> **Status:** Confirmed unfixed on `scipy/xsf` `main` (`022708892681a253b8d80c5f6eb457425a7eee0e`); goes beyond open UBSan issue `scipy/xsf#338` (whose proposed `a >= -2147483648.0` guard leaves both the `1 - a` signed-int overflow at `a = -2147483647` / `-2147483648` AND all finite `a <= -2^31` broken). Held locally (**NOT submitted upstream**).

---

## 1. Package & Version

- **Package:** `scipy 1.18.1` / `scipy/xsf` (`main` `022708892681a253b8d80c5f6eb457425a7eee0e`, `include/xsf/cephes/beta.h:94–139, 198–216`).
- **Public APIs:** `scipy.special.beta(a, b)` and `scipy.special.betaln(a, b)`.

---

## 2. Minimal Self-Contained Reproducer

See [`repro.py`](./repro.py):

```python
import numpy as np
import scipy.special as sp

# Exact: B(-n, 1) = -1/n,  betaln(-n, 1) = -ln(n)
print(sp.beta(-2147483646.0, 1.0))    # -4.656612877414197e-10 (exact)
print(sp.beta(-2147483647.0, 1.0))    # Actual: +inf  Expected: -4.656612875245797e-10
print(sp.betaln(-2147483647.0, 1.0))  # Actual: +inf  Expected: -21.487562596892644
print(sp.beta(-1e12, 1.0))            # Actual: +inf  Expected: -1e-12
print(sp.betaln(-1e12, 1.0))          # Actual: +inf  Expected: -27.631021115928547
```

---

## 3. Root Cause (Verified with Clang UBSan on `scipy/xsf` `main`)

In `include/xsf/cephes/beta.h`:
```cpp
XSF_HOST_DEVICE inline double beta_negint(int a, double b) {
    int sgn;
    if (b == static_cast<int>(b) && 1 - a - b > 0) {
        sgn = (static_cast<int>(b) % 2 == 0) ? 1 : -1;
        return sgn * xsf::cephes::beta(1 - a - b, b);
    } ...
}
```
Two compounding 32-bit `int` bugs occur:
1. **Signed 32-bit `int` overflow in `1 - a` (even when `a` fits in `int32`!):** Because `1` and `a` are both `int`, C++ evaluates `1 - a` in signed 32-bit `int` *before* subtracting `double b`. At `a = -2147483647` (`-INT32_MAX`) and `a = -2147483648` (`INT32_MIN`), `1 - a` overflows signed `int`, wrapping negative so `1 - a - b > 0` evaluates false and returns `+inf`. Clang UBSan on `scipy/xsf` `main` directly reports:
   ```text
   include/xsf/cephes/beta.h:96:47: runtime error: signed integer overflow: 1 - -2147483647 cannot be represented in type 'int'
   include/xsf/cephes/beta.h:107:47: runtime error: signed integer overflow: 1 - -2147483647 cannot be represented in type 'int'
   ```
2. **Artificial 32-bit `int` cap & float-cast-overflow UB:** `beta()` and `lbeta()` check `if (a == static_cast<int>(a))` and jump to `overflow`/`over` whenever `a < -2147483648.0`, rejecting all finite negative-integer $B(-n, m) = (-1)^m B(n - m + 1, m)$ for $n \ge 2^{31}$.

---

## 4. Proposed Minimal Fix & Verification

See [`fix.patch`](./fix.patch):
- Change `beta_negint(double a, double b)` and `lbeta_negint(double a, double b)` to operate in `double`, check `b >= 1.0 && b == cxx::floor(b) && (1.0 - b) - a > 0.0` (avoiding both signed `int` overflow, float-cast-overflow UB, and unnecessary recursion on negative integer `b`), and use `cxx::fmod(b, 2.0) == 0.0` for parity.
- Note: writing `(1.0 - b) - a` rather than `(1.0 - a) - b` also avoids losing the `1.0` when `a <= -2^53` and `b == 1.0`.
- **Verified against `scipy/xsf` `main` headers with Clang `-O2 -fsanitize=undefined,float-cast-overflow -fno-sanitize-recover=all`:** `rc = 0`, zero UBSan diagnostics, and exact results:
  - `beta(-2147483647.0, 1.0) = -4.6566128752457928e-10`
  - `beta(-1e12, 1.0) = -1.000000000000001e-12`
  - `beta(-1e12, 2.0) = +1.0000000000009967e-24`
  - `lbeta(-2147483647.0, 1.0) = -21.487562596892644`
  - `lbeta(-1e12, 1.0) = -27.631021115928547`
- FiniteLoop `QF_BVFP` guard differential witness: [`beta_negint_bug_witness.smt2`](./beta_negint_bug_witness.smt2) (`SAT`, 71.3 ms, M1-confirmed).

---

## 5. Upstream Status

- `scipy/xsf#338` (open) noted UBSan `float-cast-overflow` in `beta.h` and suggested adding `a >= -2147483648.0` while keeping `int a` — which fixes neither `1 - a` signed overflow at `-2147483647`/`-2147483648` nor wrong `+inf` outputs for negative integers $\le -2^{31}+1$.
- Reported upstream: https://github.com/scipy/xsf/issues/677 (cross-referencing `#338`, 2026-12-05).
