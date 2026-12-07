#!/usr/bin/env python3
"""Self-contained reproducer for SciPy 1.18.1 / scipy/xsf `cephes::beta_negint` & `lbeta_negint`
signed 32-bit `int` overflow in `1 - a` (starting at `a = -2147483647.0`) and 32-bit `int` cap."""

import numpy as np
import scipy
import scipy.special as sp


def main() -> None:
    print(f"SciPy {scipy.__version__}, NumPy {np.__version__}\n")
    print("=== scipy.special.beta / betaln at negative integers a <= -INT32_MAX ===")
    # Analytically: B(-n, 1) = -1 / n, B(-n, 2) = 1 / (n * (n - 1)) for integer n >= 2.
    cases = [
        (-2147483646.0, 1.0, -1.0 / 2147483646.0, -np.log(2147483646.0)),
        (-2147483647.0, 1.0, -1.0 / 2147483647.0, -np.log(2147483647.0)),
        (-2147483648.0, 1.0, -1.0 / 2147483648.0, -np.log(2147483648.0)),
        (-2147483649.0, 1.0, -1.0 / 2147483649.0, -np.log(2147483649.0)),
        (-1e12, 1.0, -1e-12, -np.log(1e12)),
        (-1e12, 2.0, 1.0 / (1e12 * (1e12 - 1.0)), -np.log(1e12) - np.log(1e12 - 1.0)),
    ]
    beta_fail = lbeta_fail = 0
    for a, b, ex_b, ex_l in cases:
        got_b = float(sp.beta(a, b))
        got_l = float(sp.betaln(a, b))
        ok_b = np.isfinite(got_b) and np.isclose(got_b, ex_b, rtol=1e-12)
        ok_l = np.isfinite(got_l) and np.isclose(got_l, ex_l, rtol=1e-12)
        beta_fail += int(not ok_b)
        lbeta_fail += int(not ok_l)
        print(f"  beta({a:13.1f}, {b:.1f})   = {got_b:+.12e}  exact={ex_b:+.12e}  ok={ok_b}")
        print(f"  betaln({a:11.1f}, {b:.1f}) = {got_l:+.12e}  exact={ex_l:+.12e}  ok={ok_l}")
    print(f"\nSummary: beta_failures={beta_fail}, betaln_failures={lbeta_fail}")


if __name__ == "__main__":
    main()
