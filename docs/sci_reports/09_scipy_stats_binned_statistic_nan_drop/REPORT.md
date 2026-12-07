# Report 09: `scipy.stats.binned_statistic` Silently Drops `NaN` for `statistic='min'` / `np.min` and `statistic='median'` / `np.median`

- **Package & Version:** `scipy 1.18.1` (verified still present on `scipy/scipy` `main`, `scipy/stats/_binned_statistic.py:636–656`)
- **Affected Functions:** `scipy.stats.binned_statistic`, `binned_statistic_2d`, `binned_statistic_dd`
- **Upstream Status:** **Unreported & unfixed** on `scipy/scipy` `main` (held locally — not yet submitted). Live `gh issue list --state all` + `gh pr list --state all` confirmed `#11365` was an old v1.4 regression raising `ValueError` on `NaN`, and `#26839` (3 days old) is about `int8` overflow in `(mid_a + mid_b) / 2` — neither addresses silent `NaN` dropping in `'min'` and `'median'`.

## Summary

In `scipy.stats.binned_statistic` / `binned_statistic_2d` / `binned_statistic_dd`, the fast-path implementations for `'mean'`, `'sum'`, `'std'`, and `'max'` / `np.max` all **propagate `NaN`** (matching their NumPy counterparts, e.g., `np.max([1.0, 2.0, np.nan]) == nan`).

However, on completely normal-scale inputs, the fast paths for **`'min'` / `np.min`** and **`'median'` / `np.median`** **silently drop `NaN`s**:

1. **`statistic='min'` and `statistic=np.min`:** ALWAYS drop `NaN` whenever at least one finite value is in the bin — returning `1.0` instead of `NaN` on `[1.0, np.nan]`.
2. **`statistic='median'` and `statistic=np.median`:** silently drop `NaN` whenever fewer than half the values in the bin are `NaN` — returning `2.0` instead of `NaN` on `[1.0, 2.0, np.nan]` (while returning `NaN` on `[1.0, np.nan]`).

Even worse, passing the NumPy function directly (`statistic=np.min` or `statistic=np.median`) hits these fast paths and produces a **different result** from `statistic=lambda x: np.min(x)` or `statistic=lambda x: np.median(x)`.

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/09_scipy_stats_binned_statistic_nan_drop/repro.py).

```python
import numpy as np
import scipy.stats as st

x = [0.5, 0.5, 0.5]
v = [1.0, 2.0, np.nan]

for stat in ["min", np.min, lambda a: np.min(a), "median", np.median, lambda a: np.median(a), "max", "mean", "sum", "std"]:
    res = st.binned_statistic(x, v, statistic=stat, bins=1).statistic
    print(stat, "->", res)
```

### Actual vs. Expected Output (`SciPy 1.18.1`, verified on `main`)

| `statistic` on bin `[1.0, 2.0, nan]` | Actual (`binned_statistic`) | Reference (`np.<stat>` / `lambda`) |
|---|---|---|
| `'min'` | **`array([1.])`** | `nan` |
| `np.min` | **`array([1.])`** | `nan` |
| `lambda a: np.min(a)` | `array([nan])` | `nan` |
| `'median'` | **`array([2.])`** | `nan` |
| `np.median` | **`array([2.])`** | `nan` |
| `lambda a: np.median(a)` | `array([nan])` | `nan` |
| `'max'` / `np.max` | `array([nan])` | `nan` |
| `'mean'` / `'sum'` / `'std'` | `array([nan])` | `nan` |

## Root Cause

In `scipy/stats/_binned_statistic.py:636–656` (`main`):

```python
    elif statistic in {'median', np.median}:
        result.fill(np.nan)
        for vv in builtins.range(Vdim):
            i = np.lexsort((values[vv], binnumbers))
            _, j, counts = np.unique(binnumbers[i],
                                     return_index=True, return_counts=True)
            mid = j + (counts - 1) / 2
            mid_a = values[vv, i][np.floor(mid).astype(int)]
            mid_b = values[vv, i][np.ceil(mid).astype(int)]
            medians = (mid_a + mid_b) / 2
            result[vv, binnumbers[i][j]] = medians
    elif statistic in {'min', np.min}:
        result.fill(np.nan)
        for vv in builtins.range(Vdim):
            i = np.argsort(values[vv])[::-1]  # Reversed so the min is last
            result[vv, binnumbers[i]] = values[vv, i]
    elif statistic in {'max', np.max}:
        result.fill(np.nan)
        for vv in builtins.range(Vdim):
            i = np.argsort(values[vv])
            result[vv, binnumbers[i]] = values[vv, i]
```

Because `np.argsort` and `np.lexsort` place **`NaN` at the end** of the sorted order:
- `'max'` writes `NaN` **last**, so `NaN` correctly overwrites finite values in its bin.
- `'min'` reverses `argsort` (`[::-1]`), so `NaN` is written **first** and immediately overwritten by every finite value in the bin.
- `'median'` indexes into the midpoint of `[finite..., NaN...]`; whenever fewer than 50% of the bin entries are `NaN`, both `mid_a` and `mid_b` land on finite entries (also biasing the median upward toward the upper finite values before silently dropping the `NaN`!).

## Proposed Minimal Patch & Regression Test

For floating-point `values`, propagate `NaN` to any bin containing at least one `NaN` (`result[vv, binnumbers[np.isnan(values[vv])]] = np.nan`) in both the `'min'` and `'median'` branches. Users who want NaN-ignoring behavior already use `statistic=np.nanmin` / `np.nanmedian` (just like `np.nanmean` / `np.nanmax`).

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/09_scipy_stats_binned_statistic_nan_drop/fix.patch).
