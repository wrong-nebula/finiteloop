"""Minimal reproducer for Report 13: scipy.stats.truncnorm.entropy returns NaN."""
import math
import mpmath as mp
import numpy as np
import scipy
import scipy.stats as st

mp.mp.dps = 60
print(f"SciPy version: {scipy.__version__}")

def exact_truncnorm_entropy(a, b):
    def mp_phi(x):
        return mp.mpf(0) if math.isinf(x) else mp.exp(-mp.mpf(x)**2 / 2) / mp.sqrt(2 * mp.pi)
    if a > 0:
        Z = mp.erfc(mp.mpf(a) / mp.sqrt(2)) / 2 - (0 if b == math.inf else mp.erfc(mp.mpf(b) / mp.sqrt(2)) / 2)
    else:
        Phi_a = mp.mpf(0) if a == -math.inf else mp.erfc(-mp.mpf(a) / mp.sqrt(2)) / 2
        Phi_b = mp.mpf(1) if b == math.inf else mp.erfc(-mp.mpf(b) / mp.sqrt(2)) / 2
        Z = Phi_b - Phi_a
    ta = mp.mpf(0) if math.isinf(a) else mp.mpf(a) * mp_phi(a)
    tb = mp.mpf(0) if math.isinf(b) else mp.mpf(b) * mp_phi(b)
    return float(mp.log(mp.sqrt(2 * mp.pi * mp.e) * Z) + (ta - tb) / (2 * Z))

for a, b in [(0.0, np.inf), (-np.inf, 0.0), (8.5, 9.5), (10.0, 11.0), (30.0, 31.0), (100.0, np.inf)]:
    got = st.truncnorm.entropy(a, b)
    exact = exact_truncnorm_entropy(a, b)
    print(f"  truncnorm.entropy({a:5}, {b:4}) = {got!r:18s}  exact = {exact:.12g}")
