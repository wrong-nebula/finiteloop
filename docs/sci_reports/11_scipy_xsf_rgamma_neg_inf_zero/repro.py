"""Minimal reproducer for Report 11: scipy/xsf rgamma(-inf) returns 0.0 instead of NaN."""
import numpy as np
import scipy
import scipy.special as sp

print(f"SciPy version: {scipy.__version__}")
print(f"  rgamma(-inf)   = {sp.rgamma(-np.inf)!r}   (expected nan)")
print(f"  rgamma(+inf)   = {sp.rgamma(np.inf)!r}   (expected 0.0)")
print(f"  gamma(-inf)    = {sp.gamma(-np.inf)!r}")
print(f"  1/gamma(-inf)  = {1.0 / sp.gamma(-np.inf)!r}")
print(f"  digamma(-inf)  = {sp.digamma(-np.inf)!r}")
print(f"  rgamma(-10.5)  = {sp.rgamma(-10.5)!r}  (oscillates without bound as x -> -inf)")
print(f"  rgamma(-11.5)  = {sp.rgamma(-11.5)!r}")
