# Wave 1 Report 01 — `scipy` / `scipy/xsf`: 32-Bit `int` Overflow UB in `gammasgn`, `lgam_sgn`, and `Gamma` Corrupts Signs of `gammasgn` and `beta` for All Non-Integers $x \le -2^{31}$

> **Status:** Local dossier only (**NOT submitted upstream**).
> **Discovered by:** FiniteLoop `verifier/sci_fp_z3.py` (`./anc sci-audit`) lifting shipped ARM64 Mach-O binary `scipy/special/_special_ufuncs.cpython-313-darwin.so` directly into `QF_BVFP` + Bitwuzla witness synthesis + Apple Silicon M1 hardware confirmation.

---

## 1. Package & Version

- **Package:** `scipy` `1.18.1` (Python 3.13, `arm64-apple-darwin`) / upstream header-only library `scipy/xsf` (`main` branch, `include/xsf/cephes/gamma.h`, verified 2026-12-04).
- **Affected public SciPy APIs:**
  - `scipy.special.gammasgn(x)` (wrong sign `+1.0` instead of `-1.0` on every odd negative interval $(-2k-1, -2k)$ for $2^{30} \le k < 2^{51}$)
  - `scipy.special.beta(a, b)` (wrong sign on **every** negative non-integer $a \le -2^{31}$ with $b = 1$, returning $+1/|a|$ instead of $1/a < 0$; and inverted sign on $b = 2$, returning negative instead of positive)
  - `scipy.special.gamma(x)` (wrong signed-zero signbit `+0.0` instead of `-0.0` for odd intervals below $-2^{31}$)

---

## 2. Minimal Self-Contained Reproducer

See [`repro.py`](./repro.py):

```python
import mpmath as mp
import scipy.special as sp

# 1. Exact: sgn(Gamma(-2147483648.5)) = (-1)^2147483649 = -1.0
print(sp.gammasgn(-2147483648.5))          # Actual: +1.0   Expected: -1.0

# 2. Exact: B(a, 1) = Gamma(a)*Gamma(1)/Gamma(a+1) = 1/a < 0
print(sp.beta(-2147483648.5, 1.0))         # Actual: +4.656605936798e-10   Expected: -4.656612871993e-10
print(sp.beta(-2147483649.5, 1.0))         # Actual: +4.656605936798e-10   Expected: -4.656612869825e-10
print(sp.beta(-2147483648.5, 2.0))         # Actual: -2.168397885062e-19   Expected: +2.168404344971e-19
```

### Recorded Expected vs. Actual Output (`SciPy 1.18.1`, `mpmath 1.3.0`)

| Call | Actual (`SciPy 1.18.1`) | Expected (`analytic` / `mpmath`) | Bug |
|---|---:|---:|---|
| `gammasgn(-2147483647.5)` | `+1.0` | `+1.0` | OK (`floor = -2^31` fits in `int32`) |
| `gammasgn(-2147483648.5)` | **`+1.0`** | **`-1.0`** | **WRONG SIGN** |
| `gammasgn(-2147483650.5)` | **`+1.0`** | **`-1.0`** | **WRONG SIGN** |
| `gammasgn(-274844352500.00006)` | **`+1.0`** | **`-1.0`** | **WRONG SIGN (FiniteLoop SMT witness)** |
| `gammasgn(-1e12 - 0.5)` | **`+1.0`** | **`-1.0`** | **WRONG SIGN** |
| `beta(-2147483648.5, 1.0)` | **`+4.656605936798e-10`** | **`-4.656612871993e-10`** | **WRONG SIGN (`1/a < 0`)** |
| `beta(-2147483649.5, 1.0)` | **`+4.656605936798e-10`** | **`-4.656612869825e-10`** | **WRONG SIGN (`1/a < 0`)** |
| `beta(-2147483648.5, 2.0)` | **`-2.168397885062e-19`** | **`+2.168404344971e-19`** | **WRONG SIGN (`1/(a(a+1)) > 0`)** |
| `beta(-1e12 - 0.5, 1.0)` | **`+1.002117103835e-12`** | **`-9.999999999995e-13`** | **WRONG SIGN (`1/a < 0`)** |

---

## 3. Root Cause (Source & ARM64 ISA Mechanism)

In `scipy/xsf` `include/xsf/cephes/gamma.h` (`main`), all three Cephes parity checks cast a `double` floor value into a **32-bit signed `int`**:

1. **`xsf::cephes::gammasgn(double x)`** (`__ZN3xsf8gammasgnEd` at `+0x68: fcvtzs w8, d1`):
   ```cpp
   fx = cxx::floor(x);
   if (x - fx == 0.0) {
       return cxx::numeric_limits::quiet_NaN();
   }
   if (static_cast<int>(fx) % 2) {   // UB when fx < INT_MIN (-2^31)!
       return -1.0;
   }
   return 1.0;
   ```
   When $x < -2^{31}$ is non-integer (which occurs for all IEEE-754 `double` values down to $-2^{52}$), `fx <= -2147483649.0 < INT32_MIN`, triggering C++ undefined behavior (`[conv.fpint]`). On ARM64, `fcvtzs w8, d1` saturates to `INT32_MIN = 0x80000000` (even!), and on x86-64 `cvttsd2si` returns the integer indefinite value `0x80000000` (also even!), so `gammasgn(x)` unconditionally returns `+1.0`.

2. **`xsf::cephes::detail::lgam_sgn(double x, int *sign)`** (lines 302–307) & **`xsf::cephes::Gamma(double x)`** (lines 180–183):
   ```cpp
   q = -x;
   p = cxx::floor(q);
   if (p == q) { /* singular pole */ }
   i = p;                   // 32-bit int UB when p >= 2^31!
   if ((i & 1) == 0) {
       *sign = -1;
   } else {
       *sign = 1;
   }
   ```
   Here $p = \lfloor -x \rfloor \ge 2^{31} > \mathrm{INT32\_MAX}$. On ARM64, `fcvtzs w8, d1` saturates to `INT32_MAX = 0x7fffffff` (**odd!**), so `lgam_sgn` always writes `*sign = +1`. Consequently, `beta(a, b)` (which computes signs via `lgam_sgn(a, &sa)` and `lgam_sgn(a + b, &sab)`) gets the wrong sign for **every** non-integer $a \le -2^{31}$ with $b = 1$ (since both `a` and `a + 1` saturate to `+1`, yielding `+1/+1 = +1` instead of `-1`).

---

## 4. Correct Behavior, Proposed Patch & Formal Verification

For any IEEE-754 `double` with $|x| \ge 2^{52}$, every representable value is already an exact integer, so the existing pole check (`x - fx == 0.0` / `p == q`) returns `NaN` / `inf` before reaching the parity test. Therefore, on the surviving non-integer path:
$$-2^{52} < \mathrm{fx} \le -1 \quad\text{and}\quad 0 < p < 2^{52} \ll 2^{63} - 1.$$
Casting to `std::int64_t` (`static_cast<std::int64_t>(fx) & 1` and `std::int64_t i = static_cast<std::int64_t>(p);`) is:
- **100% UB-free** across all $2^{64}$ IEEE-754 `double` inputs (zero `libm` calls, GPU/CUDA `XSF_HOST_DEVICE`-safe, identical 1-instruction `fcvtzs x8, d1; tst x8, #1` codegen).
- **Formally proved bit-exact equivalent (`UNSAT`)** over all $2^{64}$ IEEE-754 `double` values against pure floating-point exact parity `fx - 2.0 * floor(fx * 0.5) != 0.0` by FiniteLoop (`Bitwuzla` `QF_BVFP`, certificate [`gammasgn_fix_equiv.smt2`](./gammasgn_fix_equiv.smt2)).
- Shipped binary divergence formally witnessed (`SAT`, `0xc24ffefffffa0002 = -274844352500.00006`) and confirmed live on Apple Silicon M1 (`gammasgn_bug_witness.smt2`).

See [`fix.patch`](./fix.patch) for the minimal unified diff and SciPy regression tests.

---

## 5. Upstream Status

- Verified against `https://raw.githubusercontent.com/scipy/xsf/main/include/xsf/cephes/gamma.h` (commit `a70da4d8`) on **2026-12-04**: all three 32-bit `int` casts (`Gamma`, `lgam_sgn`, `gammasgn`) are still present on `main`.
- **Live GitHub PR check (`gh pr list --repo scipy/xsf`) found an EXISTING OPEN PR:**
  - **[`scipy/xsf#525`](https://github.com/scipy/xsf/pull/525)** (*"BUG: gammasgn, lgam_sgn: wrong sign for negative x beyond INT_MAX"*, opened ~22 days ago by `@syahra712`, currently open / unmerged).
  - PR `#525` already fixes `cephes::gammasgn` and `cephes::detail::lgam_sgn` using `cxx::fmod(p, 2.0)` (it leaves the third identical `i = p;` cast in `cephes::Gamma` line 180 untouched, which only affects signed-zero signbit `-0.0` vs `+0.0`).
- **Upstream submission status:** **Do NOT open a duplicate issue.** If desired, one can leave a brief comment on PR `#525` noting `cephes::Gamma` line 180 (and/or `cxx::uint64_t` vs `fmod`), or simply wait for `#525` to merge and move on to the next target in Wave 2.
