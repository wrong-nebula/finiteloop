#!/usr/bin/env python3
"""Self-contained reproducer for SciPy 1.18.1 / scipy/xsf `cephes::ellie` (`ellipeinc(phi, -inf)`)."""

import numpy as np
import scipy
import scipy.special as sp


def main() -> None:
    print(f"SciPy {scipy.__version__}, NumPy {np.__version__}\n")
    print("=== scipy.special.ellipeinc(phi, -inf) vs finite m = -1e100 limit ===")
    cases = [
        (-1.0, -np.inf),
        (-0.5, -np.inf),
        (-0.0, -0.0),
        (0.0, 0.0),
        (0.5, np.inf),
        (1.0, np.inf),
    ]
    failures = 0
    for phi, expected in cases:
        actual = float(sp.ellipeinc(phi, -np.inf))
        lim = float(sp.ellipeinc(phi, -1e100))
        ok = (actual == expected) and (np.signbit(actual) == np.signbit(expected))
        failures += int(not ok)
        print(
            f"  ellipeinc({phi!r:5s}, -inf) = {actual!r:6s}  "
            f"expected={expected!r:6s}  (at m=-1e100: {lim:+.4e})  match={ok}"
        )
    print(f"\nSummary: failures={failures}")


if __name__ == "__main__":
    main()
