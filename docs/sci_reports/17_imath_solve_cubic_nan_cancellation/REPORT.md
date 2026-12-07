# Report 17: `AcademySoftwareFoundation/Imath` `Imath::solveCubic` Returns `NaN` for $x^3 + d = 0$ ($d > 0$) and `-inf` for Small Linear Term ($x^3 + 10^{-10} x + 1 = 0$)

- **Package & Version:** `AcademySoftwareFoundation/Imath` `main` (`5b39e46`, v3.2.0) — core 3D/VFX math library used by OpenEXR, OpenUSD, Blender, Maya, Houdini
- **Affected File:** `src/Imath/ImathRoots.h:159–171` (`Imath::solveNormalizedCubic`, `Imath::solveCubic`)
- **Upstream Status:** **Unreported & unfixed** on `Imath` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed `#86` was closed 4 years ago and zero open issues/PRs exist for `solveCubic` / `ImathRoots.h`.

## Summary

In `Imath::solveNormalizedCubic(r, s, t, x)` (called by `Imath::solveCubic`), the single-real-root Cardano branch (`D > 0`, lines 159–171) computes:

```cpp
T u = real_root (-q / 2 + std::sqrt (D), 3);
T v = -p / (T (3) * u);
x[0] = u + v - r / 3;
```

Whenever $q > 0$ and $p = 0$ — including the textbook cubic **$x^3 + 1 = 0$** (`solveCubic(1, 0, 0, 1, x)`) and **$x^3 + 8 = 0$** — we have $D = (q/2)^2 > 0$, so `-q / 2 + sqrt(D)` cancels **identically to `0.0`**, yielding `u = 0.0` and `v = -0.0 / 0.0 = NaN`!

Even worse, whenever $q > 0$ and $0 < |p|^3/27 \ll (q/2)^2$ (for example **$x^3 + 10^{-10} x + 1 = 0$**, where $p = 10^{-10}, q = 1$), `D = p3^3 + q2^2` rounds to `q2^2`, so `-q / 2 + sqrt(D)` cancels to `0.0`, `u = 0.0`, and `v = -1e-10 / 0.0 = -inf`, returning **`x[0] = -inf`** instead of `-1.0`!

## Minimal Self-Contained Reproducer

See [repro.cpp](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/17_imath_solve_cubic_nan_cancellation/repro.cpp).

### Actual vs. Expected Output (`Imath` `main` `5b39e46`, Clang `-O2 -fsanitize=undefined`)

| Equation | Call | Actual (`Imath::solveCubic`) | Exact Root | Patched Residual |
|---|---|---|---|---|
| $x^3 + 1 = 0$ | `solveCubic(1, 0, 0, 1, x)` | **`nan`** | `-1.0` | `0.000e+00` |
| $x^3 + 8 = 0$ | `solveCubic(1, 0, 0, 8, x)` | **`nan`** | `-2.0` | `0.000e+00` |
| $x^3 + 10^{-16} x + 1 = 0$ | `solveCubic(1, 0, 1e-16, 1, x)` | **`-inf`** | `-1.0` | `0.000e+00` |
| $x^3 + 10^{-10} x + 1 = 0$ | `solveCubic(1, 0, 1e-10, 1, x)` | **`-inf`** | `-1.0000000000333333` | `0.000e+00` |

## Root Cause & Formal Proof (FiniteLoop `QF_BVFP`)

In Cardano's formula with $D = (p/3)^3 + (q/2)^2 > 0$, choosing the sign of $\sqrt{D}$ to **match** the sign of $-q/2$:

```cpp
T u = std::cbrt (-q2 - std::copysign (std::sqrt (D), q2));
T v = (u != T (0)) ? (-p / (T (3) * u)) : T (0);
```

completely eliminates catastrophic cancellation (since $-q/2$ and $-\operatorname{copysign}(\sqrt{D}, q/2)$ always have the **same sign**) and guarantees $u \ne 0$ for every finite $D > 0$.

**FiniteLoop `QF_BVFP` verification on compiled ARM64 `.o` (Bitwuzla + Apple Silicon M1):**
1. **Original `-q2 + sqrt(D)`** ([cubic_radicand_orig_zero_witness.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/17_imath_solve_cubic_nan_cancellation/cubic_radicand_orig_zero_witness.smt2)): **`SAT` in `150.3 ms`** — synthesized `(q2 = 3.2304687499999973, D = 10.435928344726545) -> 0.0`, confirmed on live M1 silicon.
2. **Patched `-q2 - copysign(sqrt(D), q2)`** ([cubic_radicand_fixed_nonzero_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/17_imath_solve_cubic_nan_cancellation/cubic_radicand_fixed_nonzero_proof.smt2)): **`UNSAT` in `40.9 ms`** via Bitwuzla over all $2^{128}$ finite `(q2, D > 0)` pairs — formally proving the radicand is NEVER `0.0` and NEVER `NaN`.

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/17_imath_solve_cubic_nan_cancellation/fix.patch).
