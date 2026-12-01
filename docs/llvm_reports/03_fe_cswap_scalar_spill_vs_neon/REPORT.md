# Report 03: Curve25519 `fe_cswap` Scalar Spill Blowup vs Zero-Spill NEON (`384B → 92B`, `-76.0%`, `2.04×` M1 Speedup)

- **Component:** `llvm-project` (AArch64 `LoopVectorize` / `SLPVectorizer` / `RegisterAllocator`) & `LoupVaillant/Monocypher`
- **Upstream Witness:** Unmodified `Monocypher 4.0.2` (`_fe_cswap`, Curve25519 Montgomery ladder hot loop):
  - Apple Clang 16 `-O2`: **`384B`** with scalar register pressure & stack spills (`14.06 ns` median on M1)
  - `finiteloop` (`anc-opt`) Z3-proved NEON `bsl.16b` + 64-bit tail: **`92B` (`-76.0%`, 0 spills, 0 branches)**, **`2.04×`** faster on M1 (`6.91 ns`, `95% CI [2.04, 2.05]`, 20-round paired AB/BA)
- **Z3 + Bitwuzla Certificate:** `monocypher_fe_cswap.smt2` (`z3=unsat`, `bitwuzla=unsat`, all $2^{512}$ states).
- **Minimal C Reproducer:** `fe_cswap.c`

## Verified Zero-Spill NEON Replacement (`92B`)
```asm
  0x0000: neg	w8, w2
  0x0004: dup.4s	v6, w8
  0x0008: ldp	q0, q1, [x0]
  0x000c: ldr	d2, [x0, #0x20]
  0x0010: ldp	q3, q4, [x1]
  0x0014: ldr	d5, [x1, #0x20]
  0x0018: eor.16b	v7, v0, v3
  0x001c: eor.16b	v16, v1, v4
  0x0020: eor.8b	v17, v2, v5
  0x0024: and.16b	v7, v7, v6
  0x0028: and.16b	v16, v16, v6
  0x002c: and.8b	v17, v17, v6
  0x0030: eor.16b	v0, v0, v7
  0x0034: eor.16b	v1, v1, v16
  0x0038: eor.8b	v2, v2, v17
  0x003c: eor.16b	v3, v3, v7
  0x0040: eor.16b	v4, v4, v16
  0x0044: eor.8b	v5, v5, v17
  0x0048: stp	q0, q1, [x0]
  0x004c: str	d2, [x0, #0x20]
  0x0050: stp	q3, q4, [x1]
  0x0054: str	d5, [x1, #0x20]
  0x0058: ret
```
