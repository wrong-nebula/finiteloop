#!/usr/bin/env python3
"""Self-contained reproducer for NumPy 2.2.6 / main `np.interp` span overflow returning
wrong endpoints, `+inf` (even for negative exact values), or `NaN` on finite inputs."""

import mpmath as mp
import numpy as np


def exact_interp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    mp.mp.dps = 50
    mx, mx0, mx1, my0, my1 = map(mp.mpf, (x, x0, x1, y0, y1))
    t = (mx - mx0) / (mx1 - mx0)
    return float((1 - t) * my0 + t * my1)


def main() -> None:
    print(f"NumPy {np.__version__}, mpmath {mp.__version__}\n")
    cases = [
        ("xp span overflow (midpoint)", 0.0, [-1e308, 1e308], [0.0, 1.0]),
        ("xp span overflow (95%)", 9e307, [-1e308, 1e308], [0.0, 1.0]),
        ("fp span overflow (midpoint -> +inf)", 0.5, [0.0, 1.0], [-1e308, 1e308]),
        ("fp span overflow (neg answer -> +inf)", 0.25, [0.0, 1.0], [-1e308, 1e308]),
        ("both spans overflow (0.0 -> NaN)", 0.0, [-1e308, 1e308], [-1e308, 1e308]),
        (
            "FiniteLoop QF_BVFP witness (-> NaN)",
            8.99724347072477e307,
            [-8.988465674311579e307, 8.997243472821647e307],
            [-8.98846567431158e307, 8.988465674311579e307],
        ),
    ]
    failures = 0
    for label, x, xp, fp in cases:
        got = float(np.interp(x, xp, fp))
        exact = exact_interp(x, xp[0], xp[1], fp[0], fp[1])
        ok = np.isfinite(got) and np.isclose(got, exact, rtol=1e-12, atol=1e-12)
        failures += int(not ok)
        print(f"  [{label}]")
        print(f"    actual = {got!r}")
        print(f"    exact  = {exact!r}   ok={ok}")
    print(f"\nSummary: failures={failures}/{len(cases)}")


if __name__ == "__main__":
    main()
