"""Minimal reproducer for Report 15: scipy.stats.ecdf evaluate(NaN) returns 1.0/0.0."""
import numpy as np
import scipy
import scipy.stats as st

print(f"SciPy version: {scipy.__version__}")
e = st.ecdf([1.0, 2.0, 3.0])
ci = e.cdf.confidence_interval()

print("  ecdf.cdf.evaluate([0.0, nan, 2.0]) =", e.cdf.evaluate([0.0, np.nan, 2.0]), " (expected [0., nan, 0.6667])")
print("  ecdf.sf.evaluate([0.0, nan, 2.0])  =", e.sf.evaluate([0.0, np.nan, 2.0]), " (expected [1., nan, 0.3333])")
print("  ci.low.evaluate(nan)               =", ci.low.evaluate(np.nan), " (expected nan)")
print("  ci.high.evaluate(nan)              =", ci.high.evaluate(np.nan), " (expected nan)")
