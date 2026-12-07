"""Minimal reproducer for Report 12: scipy/xsf shichi premature overflow on (710.476, 717.049]."""
import mpmath as mp
import scipy
import scipy.special as sp

mp.mp.dps = 50
print(f"SciPy version: {scipy.__version__}")

for x in [710.0, 710.5, 712.5, 715.0, 717.0, 717.048, 717.05, -715.0]:
    si, ci = sp.shichi(x)
    es = float(mp.shi(mp.mpf(x)))
    ec = float(mp.chi(mp.mpf(abs(x))))
    print(f"  x={x:8.3f}: actual=({si!r}, {ci!r})  exact=({es!r}, {ec!r})")
