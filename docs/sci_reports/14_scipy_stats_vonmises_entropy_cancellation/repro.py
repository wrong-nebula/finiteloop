"""Minimal reproducer for Report 14: scipy.stats.vonmises.entropy cancellation."""
import mpmath as mp
import numpy as np
import scipy
import scipy.stats as st

mp.mp.dps = 60
print(f"SciPy version: {scipy.__version__}")

for k in [1e2, 1e6, 1e12, 1e16, 1e20, 1e100, 1e200]:
    mk = mp.mpf(k)
    if k <= 1e6:
        exact = float(mp.log(2 * mp.pi * mp.besseli(0, mk)) - mk * mp.besseli(1, mk) / mp.besseli(0, mk))
    else:
        exact = float(0.5 * mp.log(2 * mp.pi * mp.e / mk) + 1 / (4 * mk) + 3 / (16 * mk**2))
    got = float(st.vonmises.entropy(k))
    print(f"  kappa={k:6.0e}: actual={got:18.10g}  exact={exact:18.12g}  abs_err={abs(got - exact):.2e}")
