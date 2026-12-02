# Upstream LLVM/Clang AArch64 Bug & Missed-Optimization Reproducer Bundle

Self-contained C reproducers, Apple Clang 16 (`-mcpu=apple-m1`) vs `finiteloop` disassembly, paired alternating AB/BA Apple Silicon M1 timings, and **standalone SMT-LIB2 v2.6 formal equivalence certificates** independently replayed as `unsat` by **both `z3 5.4.1` and `bitwuzla 0.11.0`**.

## Re-Verify All 10 Formal Certificates Independently (Zero Python / Zero Trust)
```bash
bash docs/llvm_reports/verify_certs.sh
```

## Included Reports
| # | Report | Finding | Size Delta | M1 Speedup / Timing Evidence | Dual-Solver `.smt2` Certificate |
|---|---|---|---|---:|---|
| 01 | [`01_clang_o3_ct_branch_regression`](01_clang_o3_ct_branch_regression/REPORT.md) | `-O2 → -O3` inserts secret-dependent `tbnz w2, #0` + 7.1× code bloat in `cswap32` | `1052B → 64B` (`-93.9%`, CT NEON) | Fixes `tbnz` secret branch | `cswap32_o3_vs_ct_neon.smt2` (`Z3 + Bitwuzla UNSAT`) |
| 02 | [`02_aead_init_byte_unpack_vs_ldp`](02_aead_init_byte_unpack_vs_ldp/REPORT.md) | Missed load/store coalescing on Monocypher little-endian byte packing (`_crypto_eddsa_trim_scalar`, `_crypto_aead_init_*`) | `280B → 32B` (`-88.6%` to `-91.5%`) | **`5.90×–7.19×`** | `monocypher_eddsa_trim_scalar.smt2` (`Z3 + Bitwuzla UNSAT`) |
| 03 | [`03_fe_cswap_scalar_spill_vs_neon`](03_fe_cswap_scalar_spill_vs_neon/REPORT.md) | Curve25519 `fe_cswap` scalar spill blowup vs zero-spill NEON `bsl.16b` | `384B → 92B` (`-76.0%`) | **`2.04×`** `[2.04, 2.05]` | `monocypher_fe_cswap.smt2` (`Z3 + Bitwuzla UNSAT`) |
| 04 | [`04_feat_sha3_keccak_xar_missed_isel`](04_feat_sha3_keccak_xar_missed_isel/REPORT.md) | Missed `FEAT_SHA3` ISel (`rax1.2d`, `bcax.16b`, `xar.2d`, `eor3.16b`) under `-mcpu=apple-m1 -O2` | `52B → 36B` (`-33.3%` to `-40.0%`) | **`1.24×–2.84×`** | `keccak_theta_chi_rax1_bcax.smt2` + `arx16_loop_xar_induction.smt2` (`Z3 + Bitwuzla UNSAT`) |
| 05 | [`05_rustc_os_ct_secret_addr_regression`](05_rustc_os_ct_secret_addr_regression/README.md) | `rustc 1.93.1 -C opt-level=s` (`aarch64-isel` `SimplifySelectOps`) emits branchless secret-address `ldrb w10, [csel]` | `44B → 48B` (CT scalar) | M1 `dudect` `t=+8.05` (`DIT=1`) → `t=+0.33` | 2-safety CT + `alias_mode=any` equiv (`Z3 + Bitwuzla UNSAT`) |
| 06 | [`06_rustc_release_vectorized_ct_leak`](06_rustc_release_vectorized_ct_leak/README.md) | `rustc 1.93.1 --release` breaks `a ^ (m & (a ^ b))` & `(a & !m) \| (b & m)` at `-O2` (`ldr q0, [csel]`) and `-O3` (`SimpleLoopUnswitch` `tbz`) | `100B / 264B → 40B` (`-60%` / `-85%`, CT NEON `bsl.16b`) | M1 `dudect` `t=+5.62` (`-O2`, `DIT=1`) & `t=+22.46` (`-O3`, `DIT=1`) → `t=+0.86` | 2-safety CT + `-O2`/`-O3` `same_or_disjoint` equiv (`Z3 + Bitwuzla UNSAT`) |
