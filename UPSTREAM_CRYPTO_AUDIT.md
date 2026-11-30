# Upstream Open-Source Cryptography Audit (Apple Silicon ARM64)

> **Host:** `arm64` / macOS `15.6.1` / `Apple clang version 16.0.0 (clang-1600.0.26.6)`
> **Scope:** Unmodified upstream C sources from `kokke/tiny-AES-c`, `TweetNaCl 20140427`, and `LoupVaillant/Monocypher` — compiled across `-O1`/`-O2`/`-O3`/`-Os`, formally verified via Z3 SMT, superoptimized in-place via `CC=./anc-cc`, and linked into native ARM64 test harnesses.

## Executive Highlights

1. **Drop-In `CC=./anc-cc` Automatically Superoptimizes Unmodified `TweetNaCl` & `Monocypher` (`5/5` Verify Kernels Patched, Z3 Proved, Native Suites Pass):**
   - Replacing `CC=clang` with `CC=./anc-cc -O2` automatically patches `_crypto_verify_16_tweet` (**`-46.7%` bytes**), `_crypto_verify_32_tweet` (**`-54.5%` bytes, `2.20×` smaller, up to `1.4×` faster**), and Monocypher `_crypto_verify16/32/64` (**`-15.8%` to `-23.1%` bytes, up to `1.1×` faster**), all with **Z3 `2^512` formal proofs** and **`dudect |t| <= 2.54`** (`<< 4.5` threshold).
   - Linking the patched Mach-O `.o` files directly into full native ARM64 cryptographic test suites (XSalsa20-Poly1305, Ed25519, Curve25519, X25519, EdDSA, ChaCha20-Poly1305, BLAKE2b RFC-7693) passes **100%** with zero ABI regressions.
2. **Cross-Library Formal Equivalence Proof (Compiled Apple ARM64 Binaries):**
   - Z3 formally proved unmodified Apple Clang `-O2` Mach-O binaries `TweetNaCl::_crypto_verify_16_tweet` (`60B`) ≡ `Monocypher::_crypto_verify16` (`40B`) across all **`2^256`** input pairs, AND `TweetNaCl::_crypto_verify_32_tweet` (`88B`, including Clang's wasteful `ushll2.8h`/`ushll.8h`/`ushll.4s` widening chain) ≡ `Monocypher::_crypto_verify32` (`52B`) across all **`2^512`** input pairs.
3. **`Monocypher::_fe_cswap` Stack-Spill Superopt (`384B → 92B`, `4.17×` Smaller, Zero Stack Traffic, `1.103×` M1 Throughput):**
   - Monocypher's `volatile i32 mask = -b` barrier forces Apple Clang `-O2` to reload `[sp, #0xc]` 10 times (`384B`, 96 insns). Our Z3 lifter (extended with balanced local stack modeling) formally proved a `92B` (23-insn) NEON replacement bit-exact across all **`2^640`** states — eliminating 100% of stack traffic and cutting code size by **`-76.0%`** while matching Apple M1 Firestorm's 8-wide scalar + L1 store-forwarding throughput.
4. **Critical Cache-Timing Audit on `kokke/tiny-AES-c` vs Apple Silicon `FEAT_AES` (`16.46×` Faster, `0` Table Loads):**
   - Unmodified `tiny-AES-c` emits **`16` secret-indexed `ldrb w?, [xBase, xSecret]` S-box loads** in `_Cipher`, **`16`** in `_InvCipher`, and **`5`** in `_KeyExpansion` across EVERY optimization level (`-O1/-O2/-O3/-Os`).
   - Apple Silicon `FEAT_AES` (`aese`/`aesmc`) eliminates all secret table lookups (`0` table loads, `dudect |t| = 0.28`), matches `tiny-AES-c` bit-for-bit across 1,000 random `(key, plaintext)` pairs, shrinks `_Cipher` from **`1068B` → `116B`**, and runs **`16.46×` faster** (`236.8 ns` → `14.4 ns`/block).
5. **Real-World Apple M1 Microarchitecture Discovery (`ccmp` Flag-Serialization Trap):**
   - A 6-instruction (`24B`) `cmp + ccmp + csetm` constant-time `verify16` is **`2.50×` smaller** than TweetNaCl (`60B`) and Z3-proved bit-exact, **yet runs `2.2×` SLOWER (`2.19 ns` vs `1.00 ns`) on Apple M1 Firestorm** due to NZCV flag serialization — proving why live M1 hardware-in-the-loop timing beats instruction-count heuristics (`umaxv.4s` wins both size AND speed!).

---

## 1. Multi-Flag Binary Side-Channel Census (`-O1`, `-O2`, `-O3`, `-Os`)

| Library | Source SHA-256 (prefix) | Unique Symbols | `-O2` Relocation-Free Leaves | Critical Secret-Table Findings | Variable-Time `udiv` Audit |
|---|---|---:|---:|---|---|
| **tiny-AES-c** | `f7f78b44654e` | 12 | 2 | **CRITICAL:** `_Cipher` (16), `_InvCipher` (16), `_KeyExpansion` (5) secret-indexed S-box `ldrb` | None (`0`) |
| **tweetnacl** | `02e65bc3013f` | 39 | 3 | No secret S-box tables (`-O1` loop-index loads eliminated at `-O2`/`-O3`) | None (`0`) |
| **monocypher** | `e529e82a1961` | 84 | 20 | No secret S-box tables (`_fe_cswap` stays branchless at all `-O*` via `volatile`) | 3 Argon2 functions (`lane_size`/`nb_lanes` public divisors; Argon2d/id indexing by spec) |

---

## 2. Cross-Library Formal Equivalence Proofs (Z3 SMT on Compiled ARM64 Mach-O)

| Proof Target | Left Binary | Right Binary | Input Space | Z3 Verdict |
|---|---|---|---|---|
| 16-byte constant-time verify (-O2) | `TweetNaCl::_crypto_verify_16_tweet` (60B) | `Monocypher::_crypto_verify16` (40B) | `2^256` | **PROVED BIT-EXACT & CT** |
| 32-byte constant-time verify (-O2, incl. ushll2.8h) | `TweetNaCl::_crypto_verify_32_tweet` (88B) | `Monocypher::_crypto_verify32` (52B) | `2^512` | **PROVED BIT-EXACT & CT** |
| 32-byte constant-time verify (TweetNaCl -O3 vs Monocypher -O2) | `TweetNaCl::_crypto_verify_32_tweet (-O3)` (68B) | `Monocypher::_crypto_verify32` (52B) | `2^512` | **PROVED BIT-EXACT & CT** |

---

## 3. Drop-In `CC=./anc-cc` Superoptimization on Unmodified Upstream Libraries

| Library & Opt | Patched Symbol | Clang Bytes → ANC Bytes | Size Delta | Paired M1 Speedup | Live M1 `dudect |t|` | Z3 Proof |
|---|---|---:|---:|---:|---:|---|
| `tweetnacl -O2` | `_crypto_verify_16_tweet` | `60B → 32B` | `-46.7%` | **1.04×** (`1.02→0.98 ns`) | `0.55` (PASS) | `proved_mem64_equiv_and_safe_all_2_512` |
| `tweetnacl -O2` | `_crypto_verify_32_tweet` | `88B → 40B` | `-54.5%` | **1.39×** (`1.40→1.00 ns`) | `0.12` (PASS) | `proved_mem64_equiv_and_safe_all_2_512` |
| `tweetnacl -O1` | `_crypto_verify_16_tweet` | `56B → 32B` | `-42.9%` | **7.32×** (`7.13→0.97 ns`) | `0.09` (PASS) | `proved_mem64_equiv_and_safe_all_2_512` |
| `tweetnacl -O1` | `_crypto_verify_32_tweet` | `56B → 40B` | `-28.6%` | **15.46×** (`14.76→0.95 ns`) | `1.03` (PASS) | `proved_mem64_equiv_and_safe_all_2_512` |
| `monocypher -O2` | `_crypto_verify16` | `40B → 32B` | `-20.0%` | **0.99×** (`1.00→1.00 ns`) | `0.63` (PASS) | `proved_mem64_equiv_and_safe_all_2_512` |
| `monocypher -O2` | `_crypto_verify32` | `52B → 40B` | `-23.1%` | **1.03×** (`1.02→0.99 ns`) | `1.39` (PASS) | `proved_mem64_equiv_and_safe_all_2_512` |
| `monocypher -O2` | `_crypto_verify64` | `76B → 64B` | `-15.8%` | **1.10×** (`1.36→1.24 ns`) | `2.54` (PASS) | `proved_mem64_equiv_and_safe_all_2_512` |

**Native Linked End-to-End Test Suites on Patched Mach-O `.o` Files:**
- TweetNaCl patched `.o` (`crypto_verify_16/32`, `crypto_secretbox`, `crypto_sign`): **`TWEETNACL_PATCHED_PASS`**
- Monocypher patched `.o` (`crypto_verify16/32/64`, `X25519`, `EdDSA`, `AEAD`, `BLAKE2b RFC-7693`): **`MONOCYPHER_PATCHED_PASS`**
- tiny-AES-c `.o` (NIST FIPS-197 Appendix C.1 AES-128 ECB): **`TINYAES_FIPS197_PASS`**

---

## 4. Deep-Dive Benchmarks (`Monocypher::_fe_cswap` & `tiny-AES-c` vs `FEAT_AES`)

| Kernel | Upstream Clang `-O2` | Apple Silicon Optimized | Code Size | Measured M1 Speedup | Verification |
|---|---|---|---:|---:|---|
| `Monocypher::_fe_cswap` | `384B` (96 insns, 10× stack reloads) | `92B` (23 NEON insns, 0 stack) | **`4.17×` smaller (`-76.0%`)** | **`1.103×`** (`9.25→8.39 ns`) | Z3 `2^640` PROVED (`in_rw=True`, balanced SP) |
| `tiny-AES-c::_Cipher` (AES-128) | `1068B` + `256B` `sbox[]` (**16 secret table loads**) | `116B` `FEAT_AES` (`aese`/`aesmc`, **0 table loads**) | **`9.21×` smaller** | **`16.46×`** (`236.8→14.4 ns/blk) | 1,000/1,000 random matches + FIPS-197 + `dudect |t|=0.28` |

## 5. Audit v2 — Tier-1 Production Libraries (`libsodium`, `bitcoin-core/secp256k1`, `Mbed-TLS v3.6.2`)

Expanded the Apple Clang 16 (`-mcpu=apple-m1`) Z3 SMT + Apple Silicon M1 `dudect` audit to three flagship production libraries (`12/12` Z3-proved bit-exact, `12/12` constant-time `|t| <= 1.53`). See [`LLVM_BUG_REPORTS.md`](./LLVM_BUG_REPORTS.md) for minimal C reproducers and submission-ready upstream issue reports, and `runs/upstream_crypto_audit_v2.json` for full machine-readable results.

| Library | Kernel | Clang `-O2` → Verified | Code Size | M1 Latency | Speedup | Z3 Proof | `dudect \|t\|` |
|---|---|---:|---:|---:|---:|---|---:|
| **`jedisct1/libsodium`** | `crypto_verify_16` | `128B → 32B` | `-75.0%` | `35.16 → 1.01 ns` | **34.94×** | `UNSAT (2^512)` | `1.20` |
| **`jedisct1/libsodium`** | `crypto_verify_32` | `128B → 40B` | `-68.8%` | `67.72 → 0.96 ns` | **70.20×** | `UNSAT (2^512)` | `1.53` |
| **`jedisct1/libsodium`** | `crypto_verify_64` | `128B → 64B` | `-50.0%` | `135.03 → 1.21 ns` | **111.56×** | `UNSAT (2^512)` | `0.43` |
| **`bitcoin-core/secp256k1`** | `secp256k1_scalar_cmov` | `116B → 40B` | `-65.5%` | `1.73 → 1.00 ns` | **1.73×** | `UNSAT (2^640)` | `0.03` |
| **`bitcoin-core/secp256k1`** | `secp256k1_fe_cmov` | `140B → 64B` | `-54.3%` | `1.99 → 1.26 ns` | **1.58×** | `UNSAT (2^704)` | `1.28` |
| **`bitcoin-core/secp256k1`** | `secp256k1_fe_add` | `76B → 40B` | `-47.4%` | `1.30 → 0.98 ns` | **1.33×** | `UNSAT (2^512)` | `0.48` |
| **`bitcoin-core/secp256k1`** | `secp256k1_scalar_eq` | `48B → 40B` | `-16.7%` | `1.01 → 1.00 ns` | `1.00×` | `UNSAT (2^512)` | `1.29` |
| **`bitcoin-core/secp256k1`** | `secp256k1_scalar_is_zero` | `32B → 28B` | `-12.5%` | `1.01 → 1.00 ns` | `1.00×` | `UNSAT (2^512)` | `1.27` |
| **`Mbed-TLS/mbedtls` 3.6.2** | `mbedtls_ct_uint_eq` | `32B → 12B` | `-62.5%` | `2.34 → 1.00 ns` | **2.33×** | `UNSAT (2^384)` | `1.28` |
| **`Mbed-TLS/mbedtls` 3.6.2** | `mbedtls_ct_uint_lt` | `36B → 12B` | `-66.7%` | `2.10 → 1.00 ns` | **2.10×** | `UNSAT (2^384)` | `0.19` |
| **`Mbed-TLS/mbedtls` 3.6.2** | `mbedtls_ct_bool` | `20B → 12B` | `-40.0%` | `1.68 → 1.01 ns` | **1.67×** | `UNSAT (2^384)` | `1.53` |
| **`Mbed-TLS/mbedtls` 3.6.2** | `mbedtls_ct_uint_if` | `28B → 16B` | `-42.9%` | `1.32 → 0.97 ns` | **1.36×** | `UNSAT (2^384)` | `1.01` |

*Note on `Mbed-TLS/mbedtls` `constant_time.c`:* `_mbedtls_ct_memcpy_offset` expands from `184B` (`-O1`) → `740B` (`-O2`) → `1136B` (`-O3`), but manual & symbolic inspection confirmed all emitted branches (`cbnz x5`, `b.ls`/`b.hi`) depend strictly on public `len`/`offset_min`/`offset_max` bounds (zero secret-dependent branches).

## Reproducibility

```bash
nice -n 10 python3 eval/upstream_crypto_audit.py
python3 eval/upstream_crypto_audit_v2.py
```
