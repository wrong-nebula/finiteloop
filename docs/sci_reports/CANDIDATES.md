# Scientific audit candidate log

## Wave 2 • SciPy / xsf • 2026-12-05

Reviewed `include/xsf/binom.h` at xsf main `a70da4d891b9867ca7aad010404becb548d01161`. The earlier line numbers refer to the version discussed in [PR 525](https://github.com/scipy/xsf/pull/525).

| Candidate | Disposition | Evidence |
|---|---|---|
| Positive large-`k` parity cast | Fixed on xsf main | Line 71 now tests `cxx::fmod(kx, 2.0)`. [Issue 352](https://github.com/scipy/xsf/issues/352) and [merged PR 423](https://github.com/scipy/xsf/pull/423) cover this path. |
| Remaining `static_cast<int>(kx)` at line 75 | Unreachable under IEEE arithmetic | Entry at line 62 requires `k > 1E8 * abs(n)`. The right side is nonnegative or NaN. An ordered true comparison therefore implies `k > 0`, and lines 68–73 return before the cast. NaN and an infinite right side cannot enter. [PR 526](https://github.com/scipy/xsf/pull/526) independently records the same reasoning. |

The short-integer product overflow is documented separately in [report 02](./02_scipy_xsf_binom_small_k_overflow/REPORT.md). SciPy issue 8346 concerns the beta fallback. The historical large-`k` parity and phase examples overlap xsf issue 352 and PRs 423, 515 and 526.

The third `Gamma` cast from Wave 1 was reported in the authorized [comment on xsf PR 525](https://github.com/scipy/xsf/pull/525#issuecomment-7415883174).

A follow-up screen of PyTorch 2.8.0 CPU float64 compared `Binomial(n, 0.5).log_prob(k)` to `log(math.comb(n,k)/2**n)` for all integer outcomes at `n = 1, 2, 8, 32, 64`. The largest absolute log-probability difference over the 112 comparisons was `6.4e-14`. No finding from this screen.

### Leads in the asymptotic branch

These observations were screened separately from report 02. Both repositories were searched across all issue and PR states for `binom`, `binom overflow`, and `binom subnormal`. The broad large-`k` reports linked above require comparison at the level of individual examples before attributing novelty.

| Input | SciPy 1.18.1 | Compiled xsf main | Reference | Disposition |
|---|---:|---:|---:|---|
| `binom(5.5, 1e12 + 0.25)` | `6.480164068771024e-77` | `6.4796953200629375e-77` | `6.47969532006294e-77` (mpmath, 90 digits) | Wheel discrepancy resolved on main to within a few ULPs. |
| `binom(0, 1e-310)` | NaN | +inf | 1.0 (rounded, via the sinc identity) | Pending separate asymptotic-branch triage. |
| `binom(172, 20000000000)` | NaN | NaN | 0 exactly (integer k exceeds n) | Pending separate asymptotic-branch triage. |
