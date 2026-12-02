# Real-World Shipped Crypto Audit & Generalized AArch64 CT Repair (`Mach-O` + `ELF64`)

## Summary

We audited **10 real-world C and Rust cryptographic libraries & production CT idiom families** across Apple Clang 16 (`arm64-apple-darwin`), cross-compiled Linux AArch64 Clang (`aarch64-unknown-linux-gnu` ELF64), and stock `rustc 1.93.1` at `-O2`, `-O3`, and `-Os` using `verifier/relational_ct.py`, `anc_opt/csel_load_repair.py`, and clean-room `verifier/recheck_obj.py --require-ct --strict-cert`.

### Key Takeaways

1. **Inline-asm / `black_box` barriers currently save major upstream libraries from `csel -> ldr` & `tbz`, at a steep code-size penalty:**
   - **PQClean `ML-KEM-768`** (`verify.c`): `PQCLEAN_PREVENT_BRANCH_HACK(b)` (`__asm__("" : "+r"(b))`) successfully blocks both `-O2` `ldr q0, [csel]` and `-O3` `tbz` across Apple Clang and Linux AArch64 ELF64 (`0` `csel -> ldr` sites across 47 symbols); `PQCLEAN_MLKEM768_CLEAN_cmov_int16` (`32B`) is formally proved 2-safety CT (`proved_relational_ct_2safety`) at `-O2`/`-O3`/`-Os`. Removing the non-portable inline-asm barrier immediately reintroduces both leaks.
   - **RustCrypto `dalek-cryptography/subtle`** (`rustc 1.93.1`, `core::hint::black_box`): all 12 audited functions (`cmov_u8x32`, `cmov_u64x4`, `cswap_u64x4`, `ct_select_bitmask_u8x32` at `-O2`/`-O3`/`-Os`) are formally proved 2-safety CT (`proved_relational_ct_2safety`), **but `black_box` bloats `subtle_bb_cmov_u8x32` to `804B` at `-O3`** (20.1× larger than a formally proved `40B` NEON `bsl.16b` kernel) and `124B` at `-O2` (3.1× larger).
   - **Mbed-TLS v3.6.2 LTS** (`library/constant_time.c`): `0` `csel -> ldr` sites and `0` secret-branch leaks across all 6 functions under exact ABI secret policies (`mbedtls_ct_barrier` prevents compiler lowering leaks, at `680B–1136B` for `mbedtls_ct_memcpy_if`/`offset`).
   - **libsodium** (`crypto_verify/verify.c`): all 3 leaf verify symbols (`_crypto_verify_16`, `_crypto_verify_32`, `_crypto_verify_64`) are formally proved 2-safety CT across `-O2`/`-O3`/`-Os`, **and `anc-opt` automatically superoptimizes all 3/3 symbols in-place** (`120B -> 116B` via `region_str_to_stp`, clean-room Bitwuzla `VERIFIED_EQUIV`).
   - **Monocypher / TweetNaCl / tiny-AES-c** (`-O2`, `-O3`, `-Os`): `0` `csel -> ldr` sites across BOTH macOS Mach-O and Linux AArch64 ELF64 (`monocypher` 77–83 ELF64 syms, `tweetnacl` 34–37 ELF64 syms); `anc-opt` superoptimizes **39/77** Monocypher symbols (`-12,492B`) and **4/33** TweetNaCl symbols (`-96B`) with clean-room `VERIFIED_EQUIV`.
   - **OpenSSL / BoringSSL / WolfSSL portable C idioms** (when compiled without inline-asm barriers):
     - `wolfssl_mp_cond_copy48` (6×`u64` P-384 conditional copy): leaks `ct_leak_found:mem_addr` at `-O2` (`120B`) and `-Os` (`44B`), and `ct_leak_found:branch_cond` at `-O3` (`56B`) across **both Mach-O and Linux ELF64**; `anc-opt` repairs all 6/6 (`120B -> 60B` NEON at `-O2`, `56B -> 36B` and `44B -> 36B` hoisted-flag `u64` loops at `-O3`/`-Os`) with clean-room `VERIFIED_EQUIV`.
     - `openssl_bn_cswap256` (4×`u64` `BN_consttime_swap`): leaks `ct_leak_found:branch_cond` (`108B`) at `-O3` on both Mach-O and Linux ELF64; `anc-opt` repairs to `64B` (`ct_cswap32_neon_nz`, `-40.7%`) with clean-room `VERIFIED_EQUIV`.
     - `boringssl_crypto_memcmp32`: `0` CT leaks across `-O2`/`-O3`/`-Os` (Mach-O and ELF64).
   - **RustCrypto `ml-kem` / `curve25519-dalek` / `p384` portable Rust (`rustc 1.93.1`, without `black_box`)**:
     - `-C opt-level=2`: `3/3` `cmov` kernels (`mlkem_cmov32` `100B`, `curve25519_fe_cmov40` `100B`, `p384_cmov48` `120B`) leak `ct_leak_found:mem_addr`; `anc-opt` repairs **3/3** (`320B -> 160B`, `-50.0%`) with clean-room `VERIFIED_EQUIV`.
     - `-C opt-level=3` (`cargo build --release`): **all 4/4** kernels (`mlkem_cmov32` `264B`, `curve25519_fe_cmov40` `48B`, `curve25519_fe_cswap40` `88B`, `p384_cmov48` `56B`) leak `ct_leak_found:branch_cond`; `anc-opt` repairs **4/4** (`456B -> 168B`, `-63.2%`, including the new `56B` compact `ct_cswap40_u64_loop_bit0`) with clean-room `VERIFIED_EQUIV`.
     - `-C opt-level=s`: `3/3` `cmov` kernels (`44B` each) leak `ct_leak_found:mem_addr`; `anc-opt` repairs **3/3** (`132B -> 112B`, `-15.2%`) with clean-room `VERIFIED_EQUIV`.

2. **Portable C & Rust CT code without compiler-specific inline-asm / `black_box` barriers breaks across BOTH macOS Mach-O and Linux AArch64 ELF64 — and `anc-opt` now auto-repairs arbitrary curve sizes (`32B`, `40B` Curve25519, `48B` P-384) and multi-block CFGs:**
   - Linux AArch64 Clang schedules interleaved `csel`/`ldr` pairs (`csel x10, x0, x1, eq; csel x8, x8, x9, eq; ldr q0, [x10]; ldr q1, [x8]`) that defeat strictly-adjacent pattern detectors. `detect_csel_load_sites(..., max_gap=6)` now catches both adjacent (Apple Silicon) and interleaved (Linux AArch64) pairs.
   - `anc_opt/csel_load_repair.py` now includes:
     1. A **general branch-relocating multi-block CFG `csel -> ldr` rewriter** (`cfg_dual_load_csel_*`) that rewrites arbitrary loops/CFGs (both GP and NEON `q`/`d` loads) with zero templates.
     2. A **parameterized arbitrary-`N` NEON & 36-byte hoisted-flag `csel` synthesizer** covering 8B..128B buffers (including `40B` Curve25519 5×`u64` / 10×`u32` limbs and `48B` P-384 6×`u64` limbs).

## Generalized Auto-Repair Benchmark (Mach-O & Linux AArch64 ELF64)

Every repair below was verified by independent clean-room `verifier/recheck_obj.py --require-ct --strict-cert --alias-mode partitions` (`z3` + `bitwuzla`):

| Target & Format | Opt Level | Repaired Kernels | Size Before → After | Clean-Room Recheck |
|---|---|---|---|---|
| Apple Clang `arm64` Mach-O | `-O2` | `curve25519_cmov40` (`140B -> 60B`), `p384_cmov48` (`124B -> 60B`) | `264B -> 120B` (`-54.5%`) | `VERIFIED_EQUIV` |
| Apple Clang `arm64` Mach-O | `-O3` | `curve25519_cmov40` (`328B -> 60B`), `p384_cmov48` (`392B -> 60B`), `curve25519_cswap40` (`132B -> 100B`) | `852B -> 220B` (`-74.2%`) | `VERIFIED_EQUIV` |
| Apple Clang `arm64` Mach-O | `-Os` | `curve25519_cmov40` (`44B -> 36B` hoisted-flag `u64` loop), `p384_cmov48` (`44B -> 36B`) | `88B -> 72B` (`-18.2%`) | `VERIFIED_EQUIV` |
| Linux `aarch64` ELF64 | `-O2` | `elf_ct_cmov32` + `elf_ct_cmov40` (`2/3` patched) | `-148B` saved | `VERIFIED_EQUIV` |
| Linux `aarch64` ELF64 | `-O3` | `elf_ct_cmov32` + `elf_ct_cmov40` + `elf_ct_cswap32` (`3/3` patched) | `-536B` saved | `VERIFIED_EQUIV` |
| Linux `aarch64` ELF64 | `-Os` | `elf_ct_cmov32` + `elf_ct_cmov40` (`2/3` patched, `40B` NEON / `36B` hoisted-flag loop) | `-12B` saved | `VERIFIED_EQUIV` |
| OpenSSL / WolfSSL C (`Mach-O` + `ELF64`) | `-O2`/`-O3`/`-Os` | `wolfssl_mp_cond_copy48` (`120B->60B`, `56B->36B`, `44B->36B`), `openssl_bn_cswap256` (`108B->64B`) | `6/6` targets repaired (`-39%` avg) | `VERIFIED_EQUIV` |
| RustCrypto portable Rust (`rustc 1.93.1`) | `O2`/`O3`/`Os` | `mlkem_cmov32`, `curve25519_fe_cmov40`, `curve25519_fe_cswap40` (`88B->56B`), `p384_cmov48` | `10/10` leaks repaired (`-48.5%` total) | `VERIFIED_EQUIV` |
| Custom multi-block CFG loop | raw ASM | 4-word secret-pointer sum loop (`52B -> 56B`, `cfg_dual_load_csel_x1`) | 0 templates, branch-relocated | `proved_mem64_equiv_all_alias_partitions(2)` |
