# Report 10: `scipy.spatial.transform.Rotation.from_quat` Silently Produces Zero Quaternion / Zero Rotation Matrix on Large Norms (`1e200`) and Falsely Raises on Small Norms (`1e-200`)

- **Package & Version:** `scipy 1.18.1` (verified still present on `scipy/scipy` `main`, `scipy/spatial/transform/_rotation_cy.pyx:51–62` and `_rotation_xp.py`)
- **Affected Function:** `scipy.spatial.transform.Rotation.from_quat` (both Cython and Array API backends)
- **Upstream Status:** **Unreported & unfixed** on `scipy/scipy` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed `#24354` was about read-only arrays and PR `#26826` is an open gufunc refactor; neither addresses quaternion norm overflow/underflow.

## Summary

`Rotation.from_quat(quat, normalize=True)` normalizes input quaternions by naively computing `norm = sqrt(q0*q0 + q1*q1 + q2*q2 + q3*q3)` without rescaling by `max(|q_i|)`:

1. **Silent invalid zero quaternion & zero rotation matrix (`det == 0`):**
   Passing a finite non-zero quaternion whose squared components overflow `float64` (e.g., `[0, 0, 0, 1e200]`, which represents the identity rotation scaled by `1e200`) overflows `norm` to `+inf`. Because `norm == 0` and `isnan(norm)` are both false, `from_quat` divides by `+inf` and **silently succeeds with a zero quaternion `[0., 0., 0., 0.]`**, whose `.as_matrix()` is the **3×3 all-zeros matrix** (`det = 0`, non-orthogonal) and whose `.apply(v)` destroys every vector to `[0., 0., 0.]`!
2. **False `ValueError` on small finite non-zero quaternions:**
   Passing `[0, 0, 0, 1e-200]` underflows `q3*q3` to `0.0`, so `norm == 0.0` and `from_quat` falsely raises `ValueError: Found zero norm quaternions in quat`.

Both the Cython backend (`_rotation_cy.pyx:51–62`, `_normalize4`) and the Array API backend (`_rotation_xp.py`, `_normalize_quaternion`) suffer the exact same failure.

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/10_scipy_rotation_from_quat_norm_overflow/repro.py).

```python
from scipy.spatial.transform import Rotation

rot = Rotation.from_quat([0.0, 0.0, 0.0, 1e200])
print("as_quat()      =", rot.as_quat())       # [0. 0. 0. 0.]  (expected [0. 0. 0. 1.])
print("as_matrix()    =\n", rot.as_matrix())   # 3x3 ZERO MATRIX (expected I_3)
print("apply([1,2,3]) =", rot.apply([1, 2, 3])) # [0. 0. 0.]    (expected [1. 2. 3.])

# Underflow falsely raises ValueError:
Rotation.from_quat([0.0, 0.0, 0.0, 1e-200])    # ValueError: Found zero norm quaternions
```

### Actual vs. Expected Output (`SciPy 1.18.1`, verified on `main`)

| Input quaternion | Actual (`Rotation.from_quat`) | Exact Expected |
|---|---|---|
| `[0, 0, 0, 1e200]` | `as_quat() = [0, 0, 0, 0]`, `as_matrix() = 0_{3x3}`, `apply([1,2,3]) = [0, 0, 0]` | `[0, 0, 0, 1]`, `I_3`, `[1, 2, 3]` |
| `[0, 0, 0, 1e-200]` | raises `ValueError: Found zero norm quaternions in quat` | `[0, 0, 0, 1]`, `I_3`, `[1, 2, 3]` |

## Root Cause

In `scipy/spatial/transform/_rotation_cy.pyx:51–62` (`main`):

```cython
cdef inline double _normalize4(double[:] elems) noexcept nogil:
    cdef double norm = sqrt(_dot3(elems, elems) + elems[3]*elems[3])

    if norm == 0:
        return NAN

    elems[0] /= norm
    elems[1] /= norm
    elems[2] /= norm
    elems[3] /= norm

    return norm
```

Squaring any component with `|q_i| > sqrt(DBL_MAX) ≈ 1.34e154` overflows to `+inf`, yielding `norm = +inf` and `elems[i] / +inf = 0.0` (silently bypassing `if norm == 0` and `if isnan(...)`). Conversely, `0 < |q_i| < sqrt(DBL_MIN) ≈ 1.49e-154` underflows to `0.0` and falsely triggers the zero-norm error.

## Correct Behavior & Formal Proof (FiniteLoop `QF_BVFP`)

Rescaling by `scale = max(|q0|, |q1|, |q2|, |q3|)` before squaring guarantees every scaled component `u_i = q_i / scale` lies in `[-1, 1]` with at least one `|u_k| == 1`, so `1.0 <= sqrt(u0^2 + u1^2 + u2^2 + u3^2) <= 2.0` — completely eliminating both overflow and underflow across the entire IEEE-754 floating-point range (including subnormals down to `5e-324` and huge values up to `1.79769e+308`).

**FiniteLoop `QF_BVFP` verification on compiled ARM64 `.o` (Bitwuzla + Apple Silicon M1):**
1. **Original `_normalize4` witness** ([normalize4_orig_zero_quat_witness.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/10_scipy_rotation_from_quat_norm_overflow/normalize4_orig_zero_quat_witness.smt2)): **`SAT` in `405.0 ms`** — synthesized `q = (0, 0, 0, 1.995840309623656e+292) -> q3/norm = 0.0`, confirmed on live M1 silicon.
2. **Patched max-scaled `_normalize4` proof** ([normalize4_safe_axis_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/10_scipy_rotation_from_quat_norm_overflow/normalize4_safe_axis_proof.smt2)): **`UNSAT` in `9389.1 ms`** via Bitwuzla — formally proving that EVERY positive finite IEEE-754 `float64` `q3` (from `5e-324` subnormals to `DBL_MAX`) normalizes to exact `+1.0`.

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/10_scipy_rotation_from_quat_norm_overflow/fix.patch).
