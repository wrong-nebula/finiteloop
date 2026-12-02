# 05 — `rustc 1.93.1 -C opt-level=s` (`aarch64-isel`) Secret-Address CT Regression (`_ct_cmov_buf32`)

## Summary
Compiling a textbook constant-time masked conditional move ([cmov_repro.rs](./cmov_repro.rs)) with stock `rustc 1.93.1 (01f6ddf75 2026-02-11)` at `-C opt-level=s` produces **branchless** AArch64 machine code that leaks the secret condition `cond & 1` via a **secret-dependent memory load address** (`csel` on pointer -> `ldrb w10, [x10]`).

## Exact Two-Stage LLVM Pass Bisection
Captured verbatim from `rustc -C opt-level=s -C llvm-args=-print-after-all` ([llvm_pass_bisection.txt](./llvm_pass_bisection.txt)):
1. **Pass #53 (`InstCombinePass`):** Recognizes `(dv & !mask) | (sv & mask)` and rewrites it into LLVM IR `select i1 %cond, i8 %dv, i8 %sv`. Crucially, at the **final LLVM IR pass before codegen (Pass #180, `safe-stack`)**, both `load i8` instructions from `dst` and `src` are **still unconditional**—so LLVM-IR-level CT checkers miss this regression completely.
2. **Pass #181 (`AArch64 Instruction Selection` / `aarch64-isel`):** SelectionDAG (`DAGCombiner::SimplifySelectOps`, active under `optsize`) hoists the load *out* of the `select`:
   ```asm
   tst   x2, #0x1
   csel  x10, x9, x10, eq   ; secret-dependent pointer select!
   ldrb  w10, [x10]         ; secret-dependent cache-line load!
   strb  w10, [x9]
   ```

## Standalone Dual-Solver Certificates (Zero Python TCB)
Verify directly with external CLI binaries:
```bash
z3 witness/01_orig_ct_leak_sat.smt2       # sat   (ea_L != ea_R on ldrb w10, [x10] @ 0x14)
bitwuzla witness/01_orig_ct_leak_sat.smt2 # sat
z3 02_repaired_ct_2safety_unsat.smt2      # unsat (repaired binary 2-safety CT across all 32 iters)
bitwuzla 02_repaired_ct_2safety_unsat.smt2 # unsat
z3 03_equiv_orig_vs_repaired_any_alias_unsat.smt2      # unsat (bit-exact equiv, alias_mode=any)
bitwuzla 03_equiv_orig_vs_repaired_any_alias_unsat.smt2 # unsat
```

## Apple Silicon M1 Hardware Timing (`dudect`, 24,000 interleaved trials)
With `dst` hot in L1D and `src` evicted (modeling a Flush+Reload / Prime+Probe cache attacker), stock `rustc -C opt-level=s` leaks **even with hardware `FEAT_DIT` (`PSTATE.DIT=1`) enabled**, while [cmov_repaired.s](./cmov_repaired.s) eliminates the leak:

| Binary | `PSTATE.DIT` | `cond=0` mean | `cond=1` mean | Delta | Welch's `t` | Result |
|---|---:|---:|---:|---:|---:|---|
| Stock `rustc 1.93.1 -C opt-level=s` (`44B`) | `0` (OFF) | `34.06 ns` | `36.18 ns` | `+2.13 ns` | **`+6.33`** | **LEAK (`\|t\| > 4.5`)** |
| Stock `rustc 1.93.1 -C opt-level=s` (`44B`) | `1` (ON) | `34.28 ns` | `37.13 ns` | `+2.85 ns` | **`+8.05`** | **LEAK EVEN WITH `DIT=1`** |
| Repaired branchless CT (`48B`) | `0` (OFF) | `39.67 ns` | `39.27 ns` | `-0.41 ns` | **`-0.75`** | **CT PASS** |
| Repaired branchless CT (`48B`) | `1` (ON) | `33.32 ns` | `33.45 ns` | `+0.14 ns` | **`+0.33`** | **CT PASS** |

## Scope Across Optimization Levels (`eval/hunt_upstream_ct_leaks.py`)
Auditing the XOR-mask idiom `a ^ (m & (a ^ b))` (`_subtle_cmov_u8x32_xor_raw`, without `core::hint::black_box`) across all 5 `rustc 1.93.1` optimization levels shows the leak is **not** limited to `-Os`:
- `-C opt-level=1`: `csel x10, x9, x10, eq` -> `ldrb w10, [x10]` (`mem_addr` leak)
- `-C opt-level=2` (**default `cargo build --release`**): `csel x10, x0, x1, eq` -> `ldr q0, [x10]` + `csel x8, x8, x9, eq` -> `ldr q1, [x8]` (**128-bit NEON vectorized `mem_addr` leak**)
- `-C opt-level=3`: `tbz w2, #0x0, 0x104` (**secret-dependent control-flow branch**)
- `-C opt-level=s` / `-C opt-level=z`: `csel x10, x9, x10, eq` -> `ldrb w10, [x10]` (`mem_addr` leak)
- With `core::hint::black_box` (`_subtle_cmov_u8x32_bb`): **proved 2-safety CT across all 5 optimization levels** (`ldp q1, q2, [x0]; ldp q3, q4, [x1]; bit.16b; bsl.16b; stp`).

