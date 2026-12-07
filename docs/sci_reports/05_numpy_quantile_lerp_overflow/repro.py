"""Minimal reproducer for Report 05: NumPy quantile/percentile _lerp overflow."""
import numpy as np

print(f"NumPy version: {np.__version__}")
qs = [0.0, 0.25, 0.49, 0.5, 0.75, 1.0]

for dt, hi in [(np.float16, 40000), (np.float32, 3e38), (np.float64, 1e308)]:
    arr = np.array([-hi, hi], dtype=dt)
    got = np.quantile(arr, qs)
    expected = np.array([(-hi) * (1.0 - q) + hi * q for q in qs], dtype=dt)
    print(f"\n[{dt.__name__}] arr = {arr}")
    print(f"  actual   = {got}")
    print(f"  expected = {expected}")
    print(f"  monotone = {bool(np.all(np.diff(got) >= 0))}, all_finite = {bool(np.all(np.isfinite(got)))}")
