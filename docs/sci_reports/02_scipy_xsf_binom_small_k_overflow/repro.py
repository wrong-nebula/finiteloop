"""Compare the installed SciPy wheel with exact integer binomial coefficients."""

import math

import scipy
from scipy.special import binom


def rounded_comb(n, k):
    try:
        return float(math.comb(int(n), k))
    except OverflowError:
        return math.inf


if __name__ == "__main__":
    print(f"SciPy {scipy.__version__}")
    for n, k in [(1.5e154, 2), (2.0**512, 2), (8e102, 3), (2.0**513, 2)]:
        print(f"n={n.hex()} k={k}  actual={float(binom(n, k))!r}  expected={rounded_comb(n, k)!r}")
