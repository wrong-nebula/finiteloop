# Small integer k can make scipy.special.binom overflow before division

On arm64, `scipy.special.binom(1.5e154, 2)` returns positive infinity. Converting the exact integer result to binary64 gives **1.1250000000000002e+308**. The same input returns infinity when compiled directly against xsf main. The proposed patch returns the correctly rounded result.

## Reproduce

Run `python3 repro.py` with SciPy installed. At this magnitude every binary64 input is already an integer. `int(n)` therefore recovers the exact value passed to SciPy. Python's `math.comb` evaluates the coefficient in arbitrary-precision integer arithmetic, followed by a single conversion to binary64. [Reproducer](./repro.py)

Recorded stdout on Apple Silicon with Python 3.13 was

```text
SciPy 1.18.1
n=0x1.1e667904707f5p+512 k=2  actual=inf  expected=1.1250000000000002e+308
n=0x1.0000000000000p+512 k=2  actual=inf  expected=8.98846567431158e+307
n=0x1.c931e8ab87173p+341 k=3  actual=inf  expected=8.533333333333332e+307
n=0x1.0000000000000p+513 k=2  actual=inf  expected=inf
```

On 2026-12-05, SciPy main was `00e6b06ab98949389a49db878fcd36815878455d` and pinned xsf `6e8c1bbd40e574eac2c0679a66c55c8912ac0bbc`. The product loop at that pin matches the one independently compiled from xsf main `a70da4d891b9867ca7aad010404becb548d01161`. [SciPy pin](https://github.com/scipy/scipy/tree/00e6b06ab98949389a49db878fcd36815878455d/subprojects) · [Pinned header](https://github.com/scipy/xsf/blob/6e8c1bbd40e574eac2c0679a66c55c8912ac0bbc/include/xsf/binom.h#L42-L54) · [xsf main header tested](https://github.com/scipy/xsf/blob/a70da4d891b9867ca7aad010404becb548d01161/include/xsf/binom.h#L42-L54)

## Why a finite coefficient becomes infinite

For integral reduced `k` from 0 through 19 the kernel accumulates a numerator and a denominator. When the numerator exceeds `1e50`, the loop divides out the denominator **after multiplying**. For `k = 2` the exact coefficient is `n(n−1)/2`. At the reported input both factors round to `n`, their product exceeds the binary64 range, and dividing infinity by two leaves infinity. At `n = 2^512`, the product rounds to infinity while the exact coefficient rounds to `2^1023`.

The patch keeps the existing threshold. When the accumulated numerator is already large, it divides the incoming factor by the accumulated denominator, including the current factor of `i`, before multiplying. This also addresses the three-factor example in the reproducer. [Patch and upstream regression test](./fix.patch)

## Validation

Compiled the unmodified and patched headers as separate arm64 shared libraries with Clang, C++17, `-O2 -fno-fast-math -ffp-contract=off`. The patched header matched all four reference values above. The Catch2 regression case in the patch was compiled and run in isolation with Catch2 3.8.1. Three of four assertions failed on the original header and all four passed after applying the patch. The full xsf suite and CUDA configurations were outside this run.

An additional native sweep covered each `k` from 2 through 19. For each, six input scales (0.5, 0.9, 0.99, 1.01, 1.1 and 2) multiplied an estimate of the overflow boundary, `exp((log(DBL_MAX) + lgamma(k+1))/k)`. The exact oracle classified 54 results as finite and 54 as overflowing. The patch recovered 36 formerly infinite results, matched all 108 classifications, and differed by at most seven ULPs on the finite results. The generalized short product can still accumulate rounding error.

### Certificate scope

FiniteLoop compiled and lifted reduced C leaves for the second product step at `k = 2`. The symbolic inputs cover 65,536 consecutive binary64 values starting at `2^512`. With `j = seed & 65535`, both leaves construct `n = 0x1p512 + (double)j * 0x1p460`. In this range the original leaf evaluates `(n*n)*0.5` and the patched leaf evaluates `n*(n*0.5)`. The oracle computes `0x1p1023 + (double)j * 0x1p972`.

To see why the oracle rounds correctly, the spacing of results here is `U = 2^971`. The exact real coefficient divided by `U` is `2^52 + 2j + j²/2^52 − n/(2U)`. The last two terms together have absolute value below half a unit for the full range of `j`.

FiniteLoop's `diff-c` ran at `-O1 -fno-fast-math -ffp-contract=off` on both sides with one unsigned 64-bit GPR input, zero FP inputs, and `exact_bits` comparison. The original leaf produced a SAT witness at `j = 0x2e8b`. The native M1 oracle confirmed the expected bits `0x7fe0000000005d16` and the original result `0x7ff0000000000000`. The patched leaf returned UNSAT over this family. Bitwuzla and Z3 independently replayed both saved files with the same verdicts. The direct header regression above exercises the complete function at the reported decimal input. [Witness](./witness.smt2) · [Fix proof](./fix.smt2)

## Upstream search

Live `gh issue list --state all` and `gh pr list --state all` searches in both `scipy/xsf` and `scipy/scipy` used `binom in:title` and `"binom" "overflow" in:title,body,comments`. No matching small-integer product-loop report was found on 2026-12-05.

SciPy issue 8346 and PR 8347 concern division ordering in the beta fallback, illustrated with `k` around 500. xsf issue 352 and PRs 423, 515 and 526 concern the large-`k` asymptotic or reflection path. The witness here returns from the product loop before either path. This dossier is local and awaits review. [SciPy issue 8346](https://github.com/scipy/scipy/issues/8346) · [SciPy PR 8347](https://github.com/scipy/scipy/pull/8347) · [xsf issue 352](https://github.com/scipy/xsf/issues/352) · [xsf PR 423](https://github.com/scipy/xsf/pull/423) · [xsf PR 515](https://github.com/scipy/xsf/pull/515) · [xsf PR 526](https://github.com/scipy/xsf/pull/526)
