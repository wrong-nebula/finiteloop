"""Minimal reproducer for Report 08: scipy/xsf exprel premature overflow on (709.78, 716.356]."""
import math
import mpmath as mp
import scipy
import scipy.special as sp

mp.mp.dps = 50
print(f"SciPy version: {scipy.__version__}")
e10 = math.exp(10.0)

for x in [709.78, 710.0, 712.5, 715.0, 716.356, 716.357]:
    exact = float(mp.expm1(mp.mpf(x)) / mp.mpf(x))
    got = sp.exprel(x)
    patched = math.exp(x - 10.0) * (e10 / x) if x > 709.0 else math.expm1(x) / x
    ulp = (abs(patched - exact) / math.ulp(exact)) if math.isfinite(exact) else 0.0
    print(f"  x={x:7.3f}: actual={got!r:24s} exact={exact!r:24s} patched_ulp={ulp:.1f}")
