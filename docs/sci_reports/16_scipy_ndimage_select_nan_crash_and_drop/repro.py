"""Minimal reproducer for Report 16: scipy.ndimage._select NaN IndexError crash & drop."""
import numpy as np
import scipy
import scipy.ndimage as ndi

print(f"SciPy version: {scipy.__version__}")
arr = np.array([1.0, 2.0, np.nan])
lbl = np.array([1, 1, 1])

print("\n1. Unhandled IndexError on NaN:")
for name, fn in [
    ("extrema", ndi.extrema),
    ("minimum_position", ndi.minimum_position),
    ("maximum_position", ndi.maximum_position),
]:
    try:
        print(f"  ndi.{name}(arr) = {fn(arr)!r}")
    except Exception as e:
        print(f"  ndi.{name}(arr) CRASH: {type(e).__name__}: {e}")

print("\n2. Scalar index=1 vs sequence index=[1] contradiction (silent NaN drop):")
print(f"  ndi.minimum(arr, lbl, index=1)   = {ndi.minimum(arr, lbl, index=1)!r}")
print(f"  ndi.minimum(arr, lbl, index=[1]) = {ndi.minimum(arr, lbl, index=[1])!r}  <-- BUG (dropped NaN!)")
print(f"  ndi.median(arr, lbl, index=1)    = {ndi.median(arr, lbl, index=1)!r}")
print(f"  ndi.median(arr, lbl, index=[1])  = {ndi.median(arr, lbl, index=[1])!r}  <-- BUG (dropped NaN!)")
print(f"  ndi.maximum(arr, lbl, index=[1]) = {ndi.maximum(arr, lbl, index=[1])!r}")
