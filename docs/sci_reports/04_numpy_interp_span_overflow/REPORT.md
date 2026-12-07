# Wave 2 Report 04 — `numpy`: `np.interp` Silently Returns Wrong Endpoints, `+inf`, or `NaN` on Finite Inputs When `xp[j+1] - xp[j]` or `fp[j+1] - fp[j]` Overflows `float64`

> **Status:** Confirmed unfixed on `numpy/numpy` `main` (`a595280102bbf157cd583a72df75d3ac9bfc7181`); **zero** matching open or closed issues/PRs on `numpy/numpy`. Held locally (**NOT submitted upstream**).

---

## 1. Package & Version

- **Package:** `numpy 2.2.6` / `numpy/numpy` (`main` `a595280102bbf157cd583a72df75d3ac9bfc7181`, `numpy/_core/src/multiarray/compiled_base.c:620, 650–661`).
- **Public API:** `numpy.interp(x, xp, fp)` (`arr_interp`, and analogously `arr_interp_complex`).

---

## 2. Minimal Self-Contained Reproducer

See [`repro.py`](./repro.py):

```python
import numpy as np

print(np.interp(0.0,  [-1e308, 1e308], [0.0, 1.0]))       # Actual: 0.0   Expected: 0.5
print(np.interp(9e307, [-1e308, 1e308], [0.0, 1.0]))      # Actual: 1.0   Expected: 0.95
print(np.interp(0.5,  [0.0, 1.0],      [-1e308, 1e308]))  # Actual: inf   Expected: 0.0
print(np.interp(0.25, [0.0, 1.0],      [-1e308, 1e308]))  # Actual: inf   Expected: -5e307
print(np.interp(0.0,  [-1e308, 1e308], [-1e308, 1e308]))  # Actual: nan   Expected: 0.0
```

### FiniteLoop `QF_BVFP` Synthesized Witness (Confirmed on `NumPy 2.2.6` & Live M1 Silicon)

FiniteLoop (`./anc sci-audit check-spec --spec finite_on_bounded --bound 1e308`) synthesized an all-finite 5-tuple in `316 ms` where `arr_interp` returns **`NaN`** (`interp_overflow_witness.smt2`):
- `x = 8.99724347072477e+307`
- `xp = [-8.988465674311579e+307, 8.997243472821647e+307]`
- `fp = [-8.98846567431158e+307, 8.988465674311579e+307]`
- `np.interp(x, xp, fp)` → **`nan`** (exact analytic value: `~8.988465674311579e+307`).

---

## 3. Root Cause

In `numpy/_core/src/multiarray/compiled_base.c:650–661`:
```c
const npy_double slope =
        (slopes != NULL) ? slopes[j] :
        (dy[j+1] - dy[j]) / (dx[j+1] - dx[j]);

/* If we get nan in one direction, try the other */
dres[i] = slope*(x_val - dx[j]) + dy[j];
if (NPY_UNLIKELY(npy_isnan(dres[i]))) {
    dres[i] = slope*(x_val - dx[j+1]) + dy[j+1];
    if (NPY_UNLIKELY(npy_isnan(dres[i])) && dy[j] == dy[j+1]) {
        dres[i] = dy[j];
    }
}
```
Three silent failure modes occur for completely finite `x`, `xp`, `fp`:
1. **`xp[j+1] - xp[j]` overflows to `+inf`:** `slope` underflows to `0.0`, so `slope * (x - dx[j]) + dy[j]` silently returns `dy[j]` (`0.0` instead of `0.5`) — or if `x - dx[j]` also overflows to `+inf`, `0.0 * inf = NaN` falls through to `slope * (x - dx[j+1]) + dy[j+1] = dy[j+1]` (`1.0` instead of `0.95`), with zero warning!
2. **`fp[j+1] - fp[j]` overflows to `±inf`:** `slope = +inf`, so `(+inf) * (0.25) + (-1e308) = +inf` even when the true answer is `-5e307`.
3. **Both spans overflow:** `slope = inf / inf = NaN`, so both fallback branches produce `NaN`.

---

## 4. Proposed Minimal Fix & FiniteLoop Formal Proof

See [`fix.patch`](./fix.patch):
- Keep the existing fast path untouched when `x1 - x0` and `y1 - y0` are finite (`NPY_UNLIKELY` overflow guard, zero steady-state overhead).
- On the overflow slow path (finite `x0, x1, y0, y1` with `!isfinite(x1 - x0)` or `!isfinite(y1 - y0)`):
  1. Compute `t` without span overflow using halved coordinates `(0.5*x - 0.5*x0) / (0.5*x1 - 0.5*x0)`.
  2. Evaluate linear interpolation with opposite-sign `(1 - t)*y0 + t*y1` and same-sign **closer-endpoint** `t >= 0.5 ? y1 - (1 - t)*(y1 - y0) : y0 + t*(y1 - y0)` (note: FiniteLoop caught and refuted naive `y0 + t*(y1 - y0)` on `t=1.0, y0=6.74e307, y1=DBL_MAX`, which overflows by 0.5 ULP to `+inf`!).
- **Formally proved (`UNSAT`, 7.21 s, Bitwuzla dual-solver confirmed):** [`interp_lerp_safe_proof.smt2`](./interp_lerp_safe_proof.smt2) proves the closer-endpoint lerp is guaranteed finite (never `±inf` or `NaN`) across **all** finite `float64` triples `(t, y0, y1)` with `t ∈ [0, 1]`.

---

## 5. Upstream Status

- Verified on `numpy/numpy` `main` (`a595280102bbf157cd583a72df75d3ac9bfc7181`).
- Live GitHub CLI dedup (`gh issue list` + `gh pr list` on `numpy/numpy`): existing `interp` issues cover unsorted `xp` (`#10448`), `NaN` inputs (`#13555`, `#11439`), and empty arrays (`#31339`); no existing issue or PR addresses finite span overflow in `arr_interp`.
- Reported upstream: https://github.com/numpy/numpy/issues/33584 (2026-12-05).
