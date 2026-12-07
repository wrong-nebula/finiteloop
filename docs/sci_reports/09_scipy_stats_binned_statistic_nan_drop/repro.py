"""Minimal reproducer for Report 09: binned_statistic drops NaN for min and median."""
import numpy as np
import scipy
import scipy.stats as st

print(f"SciPy version: {scipy.__version__}")
x = [0.5, 0.5, 0.5]
v = [1.0, 2.0, np.nan]

tests = [
    ("'min'", "min"),
    ("np.min", np.min),
    ("lambda: np.min", lambda a: np.min(a)),
    ("'median'", "median"),
    ("np.median", np.median),
    ("lambda: np.median", lambda a: np.median(a)),
    ("'max'", "max"),
    ("np.max", np.max),
    ("'mean'", "mean"),
    ("'sum'", "sum"),
    ("'std'", "std"),
]

for label, stat in tests:
    res = st.binned_statistic(x, v, statistic=stat, bins=1).statistic
    flag = "  <-- BUG (dropped NaN!)" if not np.isnan(res[0]) else ""
    print(f"  {label:18s} -> {res!r}{flag}")
