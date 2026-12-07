# Report 16: `scipy.ndimage` `extrema`/`minimum_position`/`maximum_position` Crash with `IndexError` on `NaN`, and Multi-Index `minimum`/`median` Silently Drop `NaN`

- **Package & Version:** `scipy 1.18.1` (verified still present on `scipy/scipy` `main`, `scipy/ndimage/_measurements.py:_select`)
- **Affected Functions:** `scipy.ndimage.extrema`, `minimum_position`, `maximum_position`, `minimum`, `median`
- **Upstream Status:** **Unreported & unfixed** on `scipy/scipy` `main` (held locally — not yet submitted). Live `gh issue list --state all` confirmed `#7706` is about missing labels in `median`, `#23455` is about `find_objects`, and `#1682` is about `masked_array` — none cover `_select`'s `IndexError` crash or multi-index `NaN` drop.

## Summary

`scipy.ndimage._measurements._select` has **two distinct `NaN` bugs** on completely normal-scale 3-element arrays:

1. **Unhandled `IndexError` crash in `extrema`, `minimum_position`, and `maximum_position` (when `labels=None` or scalar `index`):**
   While `ndi.minimum([1.0, np.nan, 3.0])` and `ndi.maximum([1.0, np.nan, 3.0])` cleanly return `nan`, calling `ndi.extrema([1.0, np.nan, 3.0])`, `ndi.minimum_position([1.0, np.nan, 3.0])`, or `ndi.maximum_position([1.0, np.nan, 3.0])` **crashes** with:
   ```text
   IndexError: index 0 is out of bounds for axis 0 with size 0
   ```
2. **Silent `NaN` drop in multi-index `minimum` and `median` (`index=[1]` vs `index=1`):**
   Passing `index=1` (scalar) vs `index=[1]` (1-element sequence) on the **exact same array and labels** returns **contradictory answers**:
   - `ndi.minimum([1.0, 2.0, np.nan], labels=[1, 1, 1], index=1)` → `nan`
   - `ndi.minimum([1.0, 2.0, np.nan], labels=[1, 1, 1], index=[1])` → **`array([1.])`** (dropped `NaN`!)
   - `ndi.median([1.0, 2.0, np.nan], labels=[1, 1, 1], index=1)` → `nan`
   - `ndi.median([1.0, 2.0, np.nan], labels=[1, 1, 1], index=[1])` → **`array([2.])`** (dropped `NaN`!)
   - Meanwhile `ndi.maximum([1.0, 2.0, np.nan], labels=[1, 1, 1], index=[1])` → `array([nan])`!

## Minimal Self-Contained Reproducer

See [repro.py](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/16_scipy_ndimage_select_nan_crash_and_drop/repro.py).

## Root Cause

In `scipy/ndimage/_measurements.py:_select`:

1. **Crash in `single_group`:**
   ```python
   if find_min_positions:
       result += [positions[vals == vals.min()][0]]
   if find_max_positions:
       result += [positions[vals == vals.max()][0]]
   ```
   When `vals` contains `NaN`, `vals.min()` is `NaN`, `vals == np.nan` is all `False`, and indexing `[0]` on the empty result raises `IndexError`. Using `positions.ravel()[np.argmin(vals)]` / `positions.ravel()[np.argmax(vals)]` matches `np.argmin`/`np.argmax` (returning the position of the first `NaN`) without crashing.
2. **Silent `NaN` drop in multi-index path:**
   `order = input.ravel().argsort()` puts `NaN` at the end, so `mins[labels[::-1]] = input[::-1]` writes `NaN` first and overwrites it with every finite element, and `find_median` indexes the midpoint `(lo + hi) // 2` of `[finite..., NaN...]`, skipping `NaN` whenever `< 50%` of the group is `NaN`!

## Proposed Minimal Patch & Regression Test

See [fix.patch](file:///Users/samuelzeller/conductor/comp/apple-neural-compiler/docs/sci_reports/16_scipy_ndimage_select_nan_crash_and_drop/fix.patch).
