# Report 01: Clang `-O2 → -O3` Inserts Secret-Dependent `tbnz w2, #0` Branch & 7.1× Code Bloat in `cswap32`

- **Component:** `llvm-project` (AArch64 / `SimpleLoopUnswitch` / `LoopUnroll`)
- **Severity:** Constant-time cryptographic side-channel regression + 7.1× code-size regression
- **Reproducer:** `cswap32.c`
- **Commands:**
  - Safe (`-O2`): `clang -arch arm64 -mcpu=apple-m1 -O2 -c cswap32.c` (`148B`, branchless `csel` / NEON `bsl.16b`)
  - Leaky (`-O3`): `clang -arch arm64 -mcpu=apple-m1 -O3 -c cswap32.c` (`1052B`, **inserts `tbnz w2, #0x0` at `0x0010`**)
- **Z3 + Bitwuzla Certificate:** `cswap32_o3_vs_ct_neon.smt2` (`z3=unsat`, `bitwuzla=unsat`, proves leaky `-O3` (`1052B`) ≡ branchless CT NEON `bsl.16b` (`64B`) over all $2^{512}$ buffer + 64-bit `x2` states).

## Disassembly Comparison

### Apple Clang 16 `-O3` (Leaky — `tbnz w2, #0x0` Secret Branch, `1052B`)
```asm
  0x0000: mov	x8, x0
  0x0004: and	x0, x2, #0x1
  0x0008: ldrb	w9, [x8]
  0x000c: ldrb	w10, [x8, #0x20]
  0x0010: tbnz	w2, #0x0, 0x218 <ltmp0+0x218>
  0x0014: strb	w9, [x1]
  0x0018: strb	w10, [x1, #0x20]
  0x001c: ldrb	w9, [x8, #0x1]
  0x0020: ldrb	w10, [x8, #0x21]
  0x0024: strb	w9, [x1, #0x1]
  0x0028: strb	w10, [x1, #0x21]
  0x002c: ldrb	w9, [x8, #0x2]
  0x0030: ldrb	w10, [x8, #0x22]
  0x0034: strb	w9, [x1, #0x2]
  ... (245 unrolled scalar byte-copy instructions omitted) ...
  0x040c: ldrb	w9, [x9]
  0x0410: strb	w9, [x1, #0x1f]
  0x0414: strb	w8, [x1, #0x3f]
  0x0418: ret
```

### Verified Branchless Constant-Time NEON Replacement (`64B`, `-93.9%` vs `-O3`, 0 branches, 0 spills)
```asm
  0x0000: and	x8, x2, #0x1
  0x0004: neg	x9, x8
  0x0008: dup.2d	v4, x9
  0x000c: ldp	q0, q1, [x0]
  0x0010: ldp	q2, q3, [x0, #0x20]
  0x0014: mov.16b	v5, v4
  0x0018: mov.16b	v6, v4
  0x001c: mov.16b	v7, v4
  0x0020: bsl.16b	v4, v2, v0
  0x0024: bsl.16b	v5, v3, v1
  0x0028: bsl.16b	v6, v0, v2
  0x002c: bsl.16b	v7, v1, v3
  0x0030: stp	q4, q5, [x1]
  0x0034: stp	q6, q7, [x1, #0x20]
  0x0038: mov	x0, x8
  0x003c: ret
```
