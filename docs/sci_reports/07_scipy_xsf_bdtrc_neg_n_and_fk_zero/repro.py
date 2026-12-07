"""Minimal reproducer for Report 07: scipy/xsf bdtrc negative n domain bug & k==0 typo."""
import mpmath as mp
import scipy
import scipy.special as sp
import scipy.stats as st

mp.mp.dps = 50
print(f"SciPy version: {scipy.__version__}")

print("\n1. Missing n < 0 domain check:")
for k, n, p in [(-1, -1, 0.5), (-10, -5, 0.5), (-1.5, -2, 1.0)]:
    print(f"  bdtrc({k}, {n}, {p}) = {sp.bdtrc(k, n, p)!r}  "
          f"(bdtr = {sp.bdtr(k, n, p)!r}, binom.sf = {st.binom.sf(k, n, p)!r}, expected = nan)")

print("\n2. k == 0 vs fk == 0 accuracy loss for non-integer k in (0, 1):")
for n, p in [(10**6, 1e-15), (10**8, 1e-12)]:
    exact = float(-mp.expm1(n * mp.log1p(-mp.mpf(str(p)))))
    c0 = sp.bdtrc(0.0, n, p)
    c05 = sp.bdtrc(0.5, n, p)
    print(f"  n={n}, p={p}:")
    print(f"    exact            = {exact:.17g}")
    print(f"    bdtrc(0.0, n, p) = {c0:.17g}  (rel err = {abs(c0 - exact) / exact:.2e})")
    print(f"    bdtrc(0.5, n, p) = {c05:.17g}  (rel err = {abs(c05 - exact) / exact:.2e})")
