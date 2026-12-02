# 06 — `rustc 1.93.1 --release` (`-O2` / `-O3`) Vectorized `ldr q0, [csel]` & `SimpleLoopUnswitch` CT Regressions (`ct_cmov_xor32`)

## Summary
Compiling the textbook constant-time XOR-mask conditional move `a ^ (m & (a ^ b))` ([repro.rs](./repro.rs)) with stock `rustc 1.93.1 (01f6ddf75 2026-02-11)` breaks constant-time execution in **standard release builds** (not just `-Os`):
- **`-C opt-level=2` (`100B`)**: emits **branchless** 128-bit NEON secret-address loads (`csel x10, x0, x1, eq; ldr q0, [x10]` and `csel x8, x8, x9, eq; ldr q1, [x8]`) — invisible to branch-only detectors and LLVM-IR CT checkers.
- **`-C opt-level=3` (default `cargo build --release`, `264B`)**: emits an early-exit secret control-flow branch (`tbz w2, #0x0, 0x104`), skipping all 32 bytes when `choice == 0`.

## Exact LLVM Pass Bisection
Captured verbatim from `rustc -C llvm-args=-print-after-all` ([llvm_pass_bisection.txt](./llvm_pass_bisection.txt)):
1. **`-C opt-level=2` (`InstCombinePass` -> `LoopVectorizePass` -> `aarch64-isel`)**:
   - **Pass #15 (`InstCombinePass`)**: rewrites `a ^ (m & (a ^ b))` into scalar `select i1 %cond, i8 %b, i8 %a`.
   - **Pass #93 (`LoopVectorizePass`)**: vectorizes into two unconditional 128-bit loads + `<16 x i8>` `select`. At **Pass #158** (final IR pass before codegen), both 128-bit loads are still unconditional.
   - **Pass #159 (`aarch64-isel`)**: SelectionDAG (`DAGCombiner::SimplifySelectOps`) hoists BOTH 128-bit loads out of `select`, emitting `csel` on pointer + `ldr q0, [x10]` / `ldr q1, [x8]`.
2. **`-C opt-level=3` (`InstCombinePass` -> `SimpleLoopUnswitchPass` -> `aarch64-isel`)**:
   - **Pass #16 (`InstCombinePass`)**: rewrites `a ^ (m & (a ^ b))` into `select i1 %cond, i8 %b, i8 %a`.
   - **Pass #46 (`SimpleLoopUnswitchPass`)**: unswitches the loop on the loop-invariant secret `select` condition into an `if (choice & 1)` branch.
   - **Pass #175 (`aarch64-isel`)**: lowers the unswitched branch to `tbz w2, #0x0, 0x104`.

## Standalone Dual-Solver Certificates (Zero Python TCB)
```bash
z3 witness/01_o2_vec_mem_addr_leak_sat.smt2       # sat
bitwuzla witness/01_o2_vec_mem_addr_leak_sat.smt2 # sat
z3 witness/02_o3_branch_leak_sat.smt2             # sat
bitwuzla witness/02_o3_branch_leak_sat.smt2       # sat
z3 03_repaired_neon_ct_2safety_unsat.smt2         # unsat
bitwuzla 03_repaired_neon_ct_2safety_unsat.smt2   # unsat
z3 04_equiv_o2_vs_repaired_neon_same_or_disjoint_unsat.smt2       # unsat
bitwuzla 04_equiv_o2_vs_repaired_neon_same_or_disjoint_unsat.smt2 # unsat
z3 05_equiv_o3_vs_repaired_neon_same_or_disjoint_unsat.smt2       # unsat
bitwuzla 05_equiv_o3_vs_repaired_neon_same_or_disjoint_unsat.smt2 # unsat
```

## Apple Silicon M1 Hardware Timing (`dudect`, 24,000 interleaved trials)
Comparing stock `rustc -O2` (`100B`), stock `rustc -O3` (`264B`), and the repaired branchless NEON `ldp/bsl/stp` kernel ([repaired_neon.s](./repaired_neon.s), `40B` — **2.5× smaller than `-O2`, 6.6× smaller than `-O3`**):

| Binary | `PSTATE.DIT` | `choice=0` mean | `choice=1` mean | Delta | Welch's `t` | Result |
|---|---:|---:|---:|---:|---:|---|
| Stock `rustc -C opt-level=2` (`100B`, `ldr q0, [csel]`) | `0` | `19.80 ns` | `20.90 ns` | `+1.09 ns` | **`+3.39`** | **CT PASS** |
| Stock `rustc -C opt-level=2` (`100B`, `ldr q0, [csel]`) | `1` | `21.74 ns` | `23.69 ns` | `+1.95 ns` | **`+5.62`** | **LEAK EVEN WITH `DIT=1`** |
| Stock `rustc -C opt-level=3` / `--release` (`264B`, `tbz`) | `0` | `21.33 ns` | `29.42 ns` | `+8.09 ns` | **`+20.81`** | **LEAK (`\|t\| > 4.5`)** |
| Stock `rustc -C opt-level=3` / `--release` (`264B`, `tbz`) | `1` | `22.89 ns` | `31.44 ns` | `+8.55 ns` | **`+22.46`** | **LEAK EVEN WITH `DIT=1`** |
| Repaired NEON `ldp/bsl/stp` (`40B`) | `0` | `27.00 ns` | `27.57 ns` | `+0.57 ns` | **`+1.15`** | **CT PASS** |
| Repaired NEON `ldp/bsl/stp` (`40B`) | `1` | `27.02 ns` | `27.60 ns` | `+0.58 ns` | **`+0.86`** | **CT PASS** |

## Broader Real-World Rust Crypto Idiom & Unmodified C Library Audit
Auditing 6 real-world Rust cryptographic primitives (`rustc 1.93.1` at `-O2`/`-O3`/`-Os`) with `verifier/relational_ct.py` shows the same leak class also hits 256-bit 4-limb `(a & !m) | (b & m)` conditional assignment (`poly_cmov_u64x4_andor`), not just byte-wise XOR-mask:
- `mlkem_cmov_shared_secret_32`: leaks at `-O2` (`ldr q0, [x10]`), `-O3` (`tbz w2, #0x0`), and `-Os` (`ldrb w10, [x10]`).
- `poly_cmov_u64x4_andor` (4× `u64` limbs): leaks at `-O2` (`ldr x8, [x8]`), `-O3` (`tbz w2, #0x0`), and `-Os` (`ldr x10, [x10]`).
- `x25519_fe25519_cswap_u64x4`, `ct_mac_verify_32`, `mlkem_csubq_16`, `ec_ct_table_lookup_4x16` (`-O2`/`-O3`): formally proved 2-safety CT (`proved_relational_ct_2safety`).

On unmodified third-party C crypto libraries compiled with Apple Clang `-O2` under `alias_mode="partitions"` + independent clean-room `verifier/recheck_obj.py`:
- **Monocypher** (`monocypher.c`): `39/77` symbols superoptimized, `12,492B` active code saved, **`VERIFIED_EQUIV (39/39)`**.
- **TweetNaCl** (`tweetnacl.c`): `4/33` symbols superoptimized, `96B` saved, **`VERIFIED_EQUIV (4/4)`**.
- **tiny-AES-c** (`aes.c`): `0/12` modified, **`VERIFIED_EQUIV (0/0)`**.

