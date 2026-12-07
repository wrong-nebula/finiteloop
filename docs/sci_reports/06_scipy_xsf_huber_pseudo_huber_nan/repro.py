"""Minimal reproducer for Report 06: scipy/xsf huber & pseudo_huber drop NaN."""
import numpy as np
import scipy
import scipy.special as sp

print(f"SciPy version: {scipy.__version__}")
cases = [
    ("pseudo_huber", sp.pseudo_huber, (np.nan, 0.0)),
    ("pseudo_huber", sp.pseudo_huber, (0.0, np.nan)),
    ("pseudo_huber", sp.pseudo_huber, (-1.0, np.nan)),
    ("huber", sp.huber, (-1.0, np.nan)),
    ("huber", sp.huber, (np.nan, 0.0)),
    ("huber", sp.huber, (0.0, np.nan)),
]
for name, fn, args in cases:
    got = fn(*args)
    status = "BUG" if not np.isnan(got) else "ok"
    print(f"  {name}{args} = {got!r}  (expected nan)  [{status}]")
