"""Minimal reproducer for Report 10: Rotation.from_quat norm overflow/underflow."""
import numpy as np
import scipy
from scipy.spatial.transform import Rotation

print(f"SciPy version: {scipy.__version__}")

rot = Rotation.from_quat([0.0, 0.0, 0.0, 1e200])
print("\n1. Overflow ([0, 0, 0, 1e200]) silently creates zero quaternion & zero matrix:")
print("  as_quat()      =", rot.as_quat(), " (expected [0., 0., 0., 1.])")
print("  as_matrix()    =\n", rot.as_matrix())
print("  det(matrix)    =", np.linalg.det(rot.as_matrix()), " (expected 1.0)")
print("  apply([1,2,3]) =", rot.apply([1.0, 2.0, 3.0]), " (expected [1., 2., 3.])")

print("\n2. Underflow ([0, 0, 0, 1e-200]) falsely raises ValueError:")
try:
    rot_small = Rotation.from_quat([0.0, 0.0, 0.0, 1e-200])
    print("  as_quat() =", rot_small.as_quat())
except ValueError as e:
    print(f"  ValueError: {e}  (expected [0., 0., 0., 1.])")
