#!/usr/bin/env python3
"""Self-contained reproducer for SciPy 1.18.1 / scipy/xsf 32-bit int overflow in
`xsf::cephes::gammasgn`, `xsf::cephes::detail::lgam_sgn`, and `xsf::cephes::Gamma`.

Compares `scipy.special.gammasgn`, `scipy.special.beta`, and `scipy.special.gamma`
against exact analytic formulas and arbitrary-precision `mpmath`.
"""

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sp


def exact_gammasgn(x: float) -> float:
    """For negative non-integer x in (-k, -k+1) with k = -floor(x), sgn(Gamma(x)) = (-1)^k."""
    k = -int(np.floor(x))
    return 1.0 if (k % 2 == 0) else -1.0


def main() -> None:
    print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, mpmath {mp.__version__}\n")

    print("=== 1. scipy.special.gammasgn(x) for negative non-integers around -2^31 ===")
    xs = [
        -2147483647.5,          # floor = -2147483648 (fits in int32, even)
        -2147483648.5,          # floor = -2147483649 (< INT32_MIN, odd -> BUG!)
        -2147483649.5,          # floor = -2147483650 (< INT32_MIN, even)
        -2147483650.5,          # floor = -2147483651 (< INT32_MIN, odd -> BUG!)
        -274844352500.00006,    # FiniteLoop Bitwuzla QF_BVFP synthesized witness (0xc24ffefffffa0002)
        -1e12 - 0.5,            # floor = -1000000000001 (odd -> BUG!)
    ]
    gammasgn_failures = 0
    for x in xs:
        actual = float(sp.gammasgn(x))
        expected = exact_gammasgn(x)
        mp_expected = 1.0 if mp.gamma(mp.mpf(x)) > 0 else -1.0
        assert expected == mp_expected
        ok = actual == expected
        gammasgn_failures += int(not ok)
        print(f"  x={x:20.5f}  actual={actual:+.1f}  expected={expected:+.1f}  match={ok}")

    print("\n=== 2. scipy.special.beta(a, b) sign corruption via lgam_sgn(a, &sign) ===")
    # Analytically: B(a, 1) = Gamma(a)*Gamma(1)/Gamma(a+1) = 1 / a  (< 0 for all a < 0)
    #               B(a, 2) = 1 / (a * (a + 1))                     (> 0 for all a < -1)
    beta_cases = [
        (-2147483647.5, 1.0, lambda a: 1.0 / a),
        (-2147483648.5, 1.0, lambda a: 1.0 / a),
        (-2147483649.5, 1.0, lambda a: 1.0 / a),
        (-2147483648.5, 2.0, lambda a: 1.0 / (a * (a + 1.0))),
        (-1e12 - 0.5, 1.0, lambda a: 1.0 / a),
        (-1e12 - 1.5, 1.0, lambda a: 1.0 / a),
    ]
    beta_failures = 0
    for a, b, formula in beta_cases:
        actual = float(sp.beta(a, b))
        exact_analytic = formula(a)
        exact_mp = float(mp.beta(mp.mpf(a), mp.mpf(b)))
        sign_ok = (actual > 0) == (exact_analytic > 0)
        beta_failures += int(not sign_ok)
        print(
            f"  beta({a:14.1f}, {b:.1f}): actual={actual:+.12e}  "
            f"analytic={exact_analytic:+.12e}  mpmath={exact_mp:+.12e}  sign_ok={sign_ok}"
        )

    print("\n=== 3. scipy.special.gamma(x) signed-zero signbit flip ===")
    for x in (-2147483647.5, -2147483648.5):
        g = sp.gamma(x)
        expected_neg = exact_gammasgn(x) < 0
        print(f"  gamma({x:14.1f}) = {g!r:6s}  signbit={bool(np.signbit(g))}  expected_neg={expected_neg}")

    print(f"\nSummary: gammasgn_failures={gammasgn_failures}, beta_sign_failures={beta_failures}")


if __name__ == "__main__":
    main()
