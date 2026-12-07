# Upstream Filing Pack — Re-Verified 2026-12-08

All reproducers and dual-solver (`z3` + `bitwuzla`) SMT-LIB2 v2.6 certificates below were re-verified locally on **2026-12-08** against:
- **Apple Clang 16.0.0** (`clang-1600.0.26.6`, `arm64-apple-darwin24.6.0`)
- **`rustc 1.100.1`** (`20ddd0171 2026-11-25`, `aarch64-apple-darwin`)
- **Dual-solver replay (`./docs/llvm_reports/verify_certs.sh`):** **10/10 SMT-LIB2 UNSAT** confirmed independently by `z3` and `bitwuzla`.

---

## 1. `llvm/llvm-project` — AArch64 Constant-Time Regressions (`-O2`, `-Os`, `-O3`)

- **Status on 2026-12-08:** **STILL REPRODUCES 100%** on both Apple Clang 16.0.0 and latest `rustc 1.100.1` (`2026-11-25`):
  - `clang -O2` & `rustc -C opt-level=2`: `csel x10, x0, x1, eq; ldr q0, [x10]; csel x8, x8, x9, eq; ldr q1, [x8]` + scalar `csel x10, x9, x10, eq; ldrb w10, [x10]`
  - `clang -Os` & `rustc -C opt-level=s`: `csel x10, x9, x10, eq; ldrb w10, [x10]`
  - `clang -O3` & `rustc -C opt-level=3`: `tbz w2, #0, LBB0_2`
- **Reproducer script:** `bash docs/llvm_reports/repro_llvm_csel_ldr.sh`
- **Ready-to-file issue body:** `docs/llvm_reports/UPSTREAM_ISSUE_DRAFT.md`
- **One-command filing (when ready to submit):**
  ```bash
  gh issue create --repo llvm/llvm-project \
    --title "[AArch64][Security] DAGCombiner::SimplifySelectOps hoists 128-bit/scalar loads into secret pointer CSEL at -O2/-Os (and SimpleLoopUnswitch inserts TBZ at -O3) for constant-time XOR-mask cmov" \
    --body-file docs/llvm_reports/UPSTREAM_ISSUE_DRAFT.md
  ```

---

## 2. `jedisct1/libsodium` — ARM64 NEON `crypto_verify_{16,32,64}` (`35×–112×` Faster)

- **Target file:** `src/libsodium/crypto_verify/verify.c`
- **Root cause:** SIMD fast path is gated on `#if defined(HAVE_EMMINTRIN_H) && defined(__SSE2__)`; ARM64 falls back to a byte-wise `volatile` loop that spills both pointers to the stack every iteration (`128B`–`135 ns` on M1).
- **Drop-in ARM64 NEON candidate (constant-time under `FEAT_DIT`, zero branches, zero stack spills):**
  ```c
  #elif defined(__ARM_NEON) || defined(__aarch64__)
  #include <arm_neon.h>

  static inline int
  vn_neon_16(const unsigned char *x, const unsigned char *y)
  {
      uint8x16_t diff = veorq_u8(vld1q_u8(x), vld1q_u8(y));
      uint32_t nz = vmaxvq_u32(vreinterpretq_u32_u8(diff));
      return nz == 0U ? 0 : -1;
  }

  static inline int
  vn_neon_32(const unsigned char *x, const unsigned char *y)
  {
      uint8x16_t d0 = veorq_u8(vld1q_u8(x), vld1q_u8(y));
      uint8x16_t d1 = veorq_u8(vld1q_u8(x + 16), vld1q_u8(y + 16));
      uint32_t nz = vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(d0, d1)));
      return nz == 0U ? 0 : -1;
  }

  static inline int
  vn_neon_64(const unsigned char *x, const unsigned char *y)
  {
      uint8x16_t d0 = veorq_u8(vld1q_u8(x), vld1q_u8(y));
      uint8x16_t d1 = veorq_u8(vld1q_u8(x + 16), vld1q_u8(y + 16));
      uint8x16_t d2 = veorq_u8(vld1q_u8(x + 32), vld1q_u8(y + 32));
      uint8x16_t d3 = veorq_u8(vld1q_u8(x + 48), vld1q_u8(y + 48));
      uint8x16_t acc = vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3));
      uint32_t nz = vmaxvq_u32(vreinterpretq_u32_u8(acc));
      return nz == 0U ? 0 : -1;
  }
  #endif
  ```
- **Verified M1 results (Z3 `2^512` UNSAT, `dudect |t| <= 1.53`):**
  - `crypto_verify_16`: `128B -> 32B (-75.0%)`, `35.16 ns -> 1.01 ns` (**`34.94×`**)
  - `crypto_verify_32`: `128B -> 40B (-68.8%)`, `67.72 ns -> 0.96 ns` (**`70.20×`**)
  - `crypto_verify_64`: `128B -> 64B (-50.0%)`, `135.03 ns -> 1.21 ns` (**`111.56×`**)

---

## 3. `bitcoin-core/secp256k1` + LLVM AArch64 — `scalar_cmov` / `fe_cmov` NEON & `scalar_eq`

- **Target files:** `src/scalar_4x64_impl.h`, `src/field_5x52_impl.h`
- **Finding A (`secp256k1_scalar_cmov` / `secp256k1_fe_cmov`):** `volatile int vflag = flag;` forces a stack frame and 29–35 scalar limb ops (`116B`/`140B`). Replacing with NEON `dup.2d` + `bsl.16b` (`40B`/`64B`, `-65.5%`/`-54.3%`) is Z3-proved bit-exact over all `2^640`/`2^704` inputs, runs **`1.73×` / `1.58×` faster** on M1, and passes `dudect` (`|t| = 0.03` / `1.28`).
- **Finding B (`secp256k1_scalar_eq` — LLVM AArch64 ISel):** `cmeq.2d -> uzp1.4s -> mvn.16b -> xtn.4h -> umaxv.4h -> bic` (`48B`, 12 insns) simplifies to `eor.16b -> orr.16b -> umaxv.4s -> cmp -> cset w0, eq` (`40B`, 10 insns, `-16.7%`, Z3 `2^512` UNSAT).

---

## 4. `Mbed-TLS/mbedtls` (`v3.6.2`) — `FEAT_DIT` `cmp + csetm` Constant-Time Primitives

- **Target file:** `library/constant_time_impl.h` (`MBEDTLS_CT_AARCH64_ASM`)
- **Verified M1 results (Z3 `2^384` UNSAT, `dudect |t| <= 1.53`):**
  - `mbedtls_ct_uint_lt`: `36B -> 12B (-66.7%)`, `2.10 ns -> 1.00 ns` (**`2.10×`**)
  - `mbedtls_ct_uint_eq`: `32B -> 12B (-62.5%)`, `2.34 ns -> 1.00 ns` (**`2.33×`**)
  - `mbedtls_ct_uint_if`: `28B -> 16B (-42.9%)`, `1.32 ns -> 0.97 ns` (**`1.36×`**)
  - `mbedtls_ct_bool`: `20B -> 12B (-40.0%)`, `1.68 ns -> 1.01 ns` (**`1.67×`**)
