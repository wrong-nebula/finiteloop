# Ready-to-File Upstream Issue Draft (`llvm/llvm-project`)

> Copy-pasteable issue report for `https://github.com/llvm/llvm-project/issues/new`.
> All disassembly, pass dumps, dual-solver (`z3` + `bitwuzla`) certificates, and Apple Silicon M1 `PSTATE.DIT=1` hardware timing results are reproducible from [`docs/llvm_reports/06_rustc_release_vectorized_ct_leak/`](./06_rustc_release_vectorized_ct_leak/).

---

## Title

`[AArch64][Security] DAGCombiner::SimplifySelectOps hoists 128-bit/scalar loads into secret pointer CSEL at -O2/-Os (and SimpleLoopUnswitch inserts TBZ at -O3) for constant-time XOR-mask cmov`

## Labels

`backend:AArch64`, `llvm:SelectionDAG`, `llvm:transforms`, `security`, `constant-time`

---

## Summary

Compiling textbook constant-time conditional-move / conditional-swap idioms (`dst[i] ^= mask & (dst[i] ^ src[i])` and `(dst[i] & ~mask) | (src[i] & mask)`) — across **32-byte ML-KEM buffers, 40-byte Curve25519 5×`u64` limbs, and 48-byte P-384 6×`u64` limbs** — on **AArch64** with **Apple Clang 16 (`arm64-apple-darwin`), Linux Clang 18 (`aarch64-unknown-linux-gnu`), `rustc 1.93.1`, and `rustc 1.100.1 (20ddd0171 2026-11-25)`** breaks constant-time execution across **all standard release optimization levels (`-O2`, `-O3`, `-Os`)**:

1. **At `-O2` (Clang 16/18 and `rustc 1.93.1`)**: LLVM emits **branchless** 128-bit NEON secret-address loads (`csel x10, x0, x1, eq; ldr q0, [x10]` and `csel x8, x8, x9, eq; ldr q1, [x8]`, or interleaved `csel`/`csel`/`ldr`/`ldr` on Linux Clang 18). Because the emitted code contains **zero conditional branches**, it evades branch-only CT scanners and LLVM-IR CT passes (both 128-bit loads are still unconditional in the final IR pass before `aarch64-isel`). On Apple M1 with `PSTATE.DIT=1` enabled, `dudect` measures a statistically significant timing leak (**Welch's `t = +5.62`**, `+1.95 ns` delta).
2. **At `-Os` (Clang 16/18 and `rustc 1.93.1`)**: `DAGCombiner::SimplifySelectOps` hoists the scalar byte/word load into a pointer select (`csel x10, x9, x10, eq; [add x8, x8, #1;] ldrb w10, [x10]`).
3. **At `-O3` (default `cargo build --release`, and Clang 16/18 `-O3`)**: `SimpleLoopUnswitchPass` lifts the loop-invariant secret `select` condition out of the loop and lowers it to an early-exit branch (`tbz w2, #0x0, ...`), skipping the entire buffer when `choice == 0` (**Welch's `t = +22.46`** on Apple M1 even with `PSTATE.DIT=1`). Both Clang `-O3` and `rustc -C opt-level=3` also insert `tbz w2, #0x0` into multi-limb `uint64_t` `cswap` (`openssl_bn_cswap256`, `curve25519_fe_cswap40`).

---

## Minimal Reproducers

### C (`clang -target arm64-apple-darwin -O2/-O3/-Os -S`)

```c
#include <stdint.h>

void ct_cmov_xor32(uint8_t *dst, const uint8_t *src, uint64_t choice) {
    uint8_t mask = (uint8_t)-(choice & 1ULL);
    for (int i = 0; i < 32; i++) {
        dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
    }
}

void ct_cswap_u64x4(uint64_t *a, uint64_t *b, uint64_t choice) {
    uint64_t mask = -(choice & 1ULL);
    for (int i = 0; i < 4; i++) {
        uint64_t t = (a[i] ^ b[i]) & mask;
        a[i] ^= t;
        b[i] ^= t;
    }
}
```

### Rust (`rustc 1.93.1` & `rustc 1.100.1` `--crate-type=lib -C opt-level=2/3/s --emit=asm`)

```rust
#![no_std]

#[no_mangle]
pub unsafe extern "C" fn ct_cmov_xor32(dst: *mut u8, src: *const u8, choice: u64) {
    let m = (choice & 1).wrapping_neg() as u8;
    let mut i = 0usize;
    while i < 32 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = a ^ (m & (a ^ b));
        i += 1;
    }
}
```

---

## Actual Generated AArch64 Assembly

### `-O2` (identical root cause in both `rustc 1.93.1 -C opt-level=2` and Apple Clang `-O2`, 100 bytes)

```asm
; Fast path after alias check:
add     x8, x0, #0x10
add     x9, x1, #0x10
tst     w2, #0x1
csel    x10, x0, x1, eq      ; <-- pointer depends on secret `choice`!
ldr     q0, [x10]            ; <-- 128-bit load from secret-dependent address
csel    x8, x8, x9, eq       ; <-- pointer depends on secret `choice`!
ldr     q1, [x8]             ; <-- 128-bit load from secret-dependent address
stp     q0, q1, [x0]
ret
```

### `-O3` (`rustc 1.93.1 -C opt-level=3` / Apple Clang 16 / Linux Clang 18 `-O3`, 264 bytes)

```asm
tbz     w2, #0x0, 0x104      ; <-- early-exit branch on secret `choice`!
```

### `-Os` (Linux Clang 18 `--target=aarch64-unknown-linux-gnu -Os`, 44 bytes)

```asm
mov     x8, xzr
add     x9, x0, x8
add     x10, x1, x8
tst     x2, #1
csel    x10, x9, x10, eq     ; <-- pointer depends on secret `choice`!
add     x8, x8, #1           ; <-- scheduled between csel and ldrb
ldrb    w10, [x10]           ; <-- secret-dependent load address
cmp     x8, #0x20
strb    w10, [x9]
b.ne    0x4
ret
```

---

## Exact LLVM Pass Bisection (`-print-after-all`)

Captured verbatim from `rustc 1.93.1 -C llvm-args=-print-after-all` (full excerpt in [`06_rustc_release_vectorized_ct_leak/llvm_pass_bisection.txt`](./06_rustc_release_vectorized_ct_leak/llvm_pass_bisection.txt)):

### `-C opt-level=2` (Secret-Address Vectorized Load)
1. **Pass #15 (`InstCombinePass`)**: rewrites `a ^ (m & (a ^ b))` into `select i1 %cond, i8 %b, i8 %a`.
2. **Pass #93 (`LoopVectorizePass`)**: vectorizes into two **unconditional** `<16 x i8>` loads + `<16 x i8>` `select`.
3. **Pass #158 (final IR pass before SelectionDAG)**: both `<16 x i8>` loads remain completely unconditional.
4. **Pass #159 (`aarch64-isel`)**: `DAGCombiner::SimplifySelectOps` hoists both loads into `csel` on pointer operands, emitting `ldr q0, [x10]` and `ldr q1, [x8]` — **introducing a brand-new secret-dependent memory address in the backend that never existed in LLVM IR**.

### `-C opt-level=3` (Secret Control-Flow Branch)
1. **Pass #16 (`InstCombinePass`)**: rewrites `a ^ (m & (a ^ b))` into `select i1 %cond, i8 %b, i8 %a`.
2. **Pass #46 (`SimpleLoopUnswitchPass`)**: unswitches the loop on the loop-invariant `select` predicate into `if (choice & 1)`.
3. **Pass #175 (`aarch64-isel`)**: lowers the branch to `tbz w2, #0x0, 0x104`.

---

## Expected / Repaired Branchless NEON Output (40 bytes — 2.5× smaller than `-O2`, 6.6× smaller than `-O3`)

```asm
and     w8, w2, #0x1
neg     w8, w8
dup.16b v4, w8
ldp     q0, q1, [x0]
ldp     q2, q3, [x1]
bsl.16b v4, v2, v0
dup.16b v5, w8
bsl.16b v5, v3, v1
stp     q4, q5, [x0]
ret
```

Note that this 40-byte NEON sequence is:
- **Strictly smaller** than `-O2` (100B), `-O3` (264B), and `-Os` (44B).
- **Formally proved bit-exact equivalent** under both disjoint and `dst == src` aliasing via independent `z3` and `bitwuzla` SMT-LIB2 (`QF_ABV`) certificates (`04_equiv_o2_vs_repaired_neon_same_or_disjoint_unsat.smt2`, `05_equiv_o3_vs_repaired_neon_same_or_disjoint_unsat.smt2`).
- **Formally proved 2-safety constant-time** (`03_repaired_neon_ct_2safety_unsat.smt2`).

---

## Apple Silicon M1 Hardware Timing Verification (`dudect`, 24,000 interleaved trials)

| Binary | `PSTATE.DIT` | `choice=0` mean | `choice=1` mean | Delta | Welch's `t` | Result |
|---|---:|---:|---:|---:|---:|---|
| Stock `rustc -O2` (`100B`, `ldr q0, [csel]`) | `0` | `19.80 ns` | `20.90 ns` | `+1.09 ns` | `+3.39` | borderline |
| Stock `rustc -O2` (`100B`, `ldr q0, [csel]`) | `1` | `21.74 ns` | `23.69 ns` | `+1.95 ns` | **`+5.62`** | **LEAK (`\|t\| > 4.5`)** |
| Stock `rustc -O3` (`264B`, `tbz`) | `0` | `21.33 ns` | `29.42 ns` | `+8.09 ns` | **`+20.81`** | **LEAK (`\|t\| > 4.5`)** |
| Stock `rustc -O3` (`264B`, `tbz`) | `1` | `22.89 ns` | `31.44 ns` | `+8.55 ns` | **`+22.46`** | **LEAK (`\|t\| > 4.5`)** |
| Repaired NEON `bsl.16b` (`40B`) | `0` | `27.00 ns` | `27.57 ns` | `+0.57 ns` | `+1.15` | **CT PASS** |
| Repaired NEON `bsl.16b` (`40B`) | `1` | `27.02 ns` | `27.60 ns` | `+0.58 ns` | **`+0.86`** | **CT PASS** |

---

## Suggested Direction

1. In `DAGCombiner::SimplifySelectOps`, avoid hoisting `load` nodes through `select` into pointer `csel` when a constant-time / `noundef`-preserving barrier or `TargetLowering::shouldAvoidSelectLoadHoist()` (or `select` originating from `__builtin_ct_select` / constant-time attribute) applies — or note that on AArch64, lowering `select(cond, load(p0), load(p1))` on 128-bit NEON vectors to `ldp + bsl` avoids both a data-dependent address stall and a secret-address side channel while reducing code size.
2. In `SimpleLoopUnswitchPass`, preserve constant-time semantics when unswitching loops driven by masked bitwise selects (especially once LLVM's proposed `ct.select` / `constant_time` intrinsic lands).
