# Report 05: `numpy` `quantile` / `percentile` (`_lerp`) Overflow Returns `NaN` at `q=0` and Flips Monotonicity from `+inf` to `-inf` on Finite Inputs

- **Package & Version:** `numpy 2.2.6` (verified unfixed on `numpy/numpy` `main`, `numpy/lib/_function_base_impl.py:4619–4639`)
- **Affected Functions:** `np.quantile`, `np.percentile`, `np.nanquantile`, `np.nanpercentile` (all continuous interpolation methods: `linear`, `midpoint`, `weibull`, `median_unbiased`, `normal_unbiased`, etc.)
- **Upstream Status:** **Unreported & unfixed** on `numpy/numpy` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed `#29003` / `#31487` / `#31765` only addressed `float16`/`float32` *index* overflow (`(n-1) * q`), and `#21091` / `#33361` only addressed *infinite* input values (`np.inf`), not finite inputs whose span `b - a` overflows.

## Summary

When `np.quantile` / `np.percentile` interpolates between two finite order statistics `a <= b` whose difference `b - a` overflows the working floating-point dtype (for example `[-40000, 40000]` in `float16`, `[-3e38, 3e38]` in `float32`, or `[-1e308, 1e308]` in `float64`), `_lerp(a, b, t)` in `numpy/lib/_function_base_impl.py:4633–4636` fails catastrophically:

1. At **`q = 0.0`** (the sample minimum!), `diff_b_a * 0.0` evaluates `inf * 0.0 = NaN`, returning **`NaN`** instead of `a`.
2. For **`0 < q < 0.5`**, `a + diff_b_a * t` overflows to **`+inf`** (even though the exact quantile is negative!).
3. For **`0.5 <= q < 1.0`**, the `where=t >= 0.5` branch evaluates `b - diff_b_a * (1 - t) = b - inf = -inf`, returning **`-inf`** (even though the exact quantile is non-negative!).

As a result, the empirical quantile function is **non-monotonic** (`+inf` at `q = 0.49` jumping down to `-inf` at `q = 0.50`) and returns `NaN`/`±inf` for completely finite answers.

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/05_numpy_quantile_lerp_overflow/repro.py).

```python
import numpy as np

for dt, hi in [(np.float16, 40000), (np.float32, 3e38), (np.float64, 1e308)]:
    arr = np.array([-hi, hi], dtype=dt)
    got = np.quantile(arr, [0.0, 0.25, 0.49, 0.5, 0.75, 1.0])
    print(f"{dt.__name__:7s}: got = {got}")
```

### Actual vs. Expected Output (`NumPy 2.2.6`, Python 3.13.1, macOS arm64)

| Dtype | Input `arr` | `q` | Actual (`np.quantile`) | Exact Analytic |
|---|---|---|---|---|
| `float16` | `[-40000, 40000]` | `[0.0, 0.25, 0.49, 0.5, 0.75, 1.0]` | `[nan, inf, inf, -inf, -inf, 40000.]` | `[-40000., -20000., -800., 0., 20000., 40000.]` |
| `float32` | `[-3e38, 3e38]` | `[0.0, 0.25, 0.49, 0.5, 0.75, 1.0]` | `[nan, inf, inf, -inf, -inf, 3e38]` | `[-3e38, -1.5e38, -6e36, 0., 1.5e38, 3e38]` |
| `float64` | `[-1e308, 1e308]` | `[0.0, 0.25, 0.49, 0.5, 0.75, 1.0]` | `[nan, inf, inf, -inf, -inf, 1e308]` | `[-1e308, -5e307, -2e306, 0., 5e307, 1e308]` |

`np.percentile`, `np.nanquantile`, and `np.nanpercentile` exhibit the exact same failure.

## Root Cause

In `numpy/lib/_function_base_impl.py:4633–4636` (`main`):

```python
    diff_b_a = b - a
    lerp_interpolation = add(a, diff_b_a * t, out=... if out is None else out)
    subtract(b, diff_b_a * (1 - t), out=lerp_interpolation, where=t >= 0.5,
             casting='unsafe', dtype=type(lerp_interpolation.dtype))
```

Whenever `a` and `b` are finite with opposite signs and `b - a > FINITE_MAX`, `diff_b_a` overflows to `+inf`. Then:
- `diff_b_a * 0` produces `NaN` (`t = 0`),
- `a + (+inf) * t` produces `+inf` (`0 < t < 0.5`),
- `b - (+inf) * (1 - t)` produces `-inf` (`0.5 <= t < 1`).

## Correct Behavior & Formal Proof (FiniteLoop `QF_BVFP`)

When `a <= b` are finite and `b - a` overflows (`isinf(diff_b_a)`), `a` and `b` necessarily have **opposite signs** (`a < 0 < b`), because same-sign finite floats have `|b - a| <= max(|a|, |b|) <= FINITE_MAX`. Therefore, for any `t in [0, 1]`:
- `a * (1 - t) in [a, 0]` cannot overflow,
- `b * t in [0, b]` cannot overflow,
- `a * (1 - t) + b * t` adds opposite-sign finite values, so it **cannot overflow**, is exact at `t = 0` (`a`) and `t = 1` (`b`), stays inside `[a, b]`, and is monotonically non-decreasing in `t`.

Keeping the standard `diff_b_a` formula whenever `diff_b_a` is finite preserves exact bit-for-bit behavior (including monotonicity and endpoint exactness from gh-15098) on all non-overflowing inputs, while falling back to `a * (1 - t) + b * t` strictly on floating-point entries where `isinf(diff_b_a) & isfinite(a) & isfinite(b)`.

**FiniteLoop `QF_BVFP` verification (Bitwuzla + Apple Silicon M1):**
1. **Buggy `_lerp` witness** ([lerp_buggy_witness.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/05_numpy_quantile_lerp_overflow/lerp_buggy_witness.smt2)): `SAT` in `558.6 ms` — synthesized `(a=-1.7976931348623157e+308, b=1.7976931348623157e+308, t=1.0) -> NaN`, confirmed on live M1 silicon.
2. **Patched `_lerp` proof** ([lerp_safe_finite_and_endpoints_proof.smt2](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/05_numpy_quantile_lerp_overflow/lerp_safe_finite_and_endpoints_proof.smt2)): **`UNSAT` in `8647.3 ms`** via Bitwuzla over all $2^{192}$ IEEE-754 `float64` triples `(a, b, t)` with finite `a <= b` and `0 <= t <= 1`, proving that the patched formula NEVER produces `NaN`, NEVER produces `±inf`, and ALWAYS hits exact endpoints `a` at `t = 0` and `b` at `t = 1`.

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/05_numpy_quantile_lerp_overflow/fix.patch).
