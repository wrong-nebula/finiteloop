# FiniteLoop — Benchmarks & Experiment Runs

Detailed held-out benchmarks, training rounds, superoptimization catalogs, and upstream cryptography audits for FiniteLoop.

---

## Round 6 Held-Out Results (Native Apple M1 + Z3 `2^384` Formal Proof)

Verified natively on Apple Silicon M1 (`MAP_JIT`) and checked across all **`2^384` inputs** by Z3 (`eval/verify_round6_local.py`, `runs/round6_t4/m1_z3_verified_round6_report.json`):

### 1. Progression on Frozen Round 1–5 Held-Out Splits
| Task & Split | Round 3–5 SOTA (`Pass@1 → Pass@16`) | **Round 6 SOTA (`Pass@1 → Pass@16`)** | Gain (`Pass@16`) | **Z3 `2^384`-Proved** |
|---|---:|---:|---:|---:|
| **`x86 -> arm64` ALL (`n=255`)** | `59.2% → 69.0%` (`176`, `exp41`) | **`68.2% → 77.3%` (`197`, `exp52`)** | **`+8.3pp`** | **`194/197`** |
| **`x86 -> arm64` Real Mach-O (`n=56`)** | `23.2% → 25.0%` (`14`, `exp41`) | **`35.7% → 44.6%` (`25`, `exp52`)** | **`+19.6pp` (~2×)** | **`25/25` (`100%`)** |
| **`spec -> arm64` Seen (`n=251`)** | `45.4% → 55.8%` (`140`, `exp20`) | **`56.6% → 65.3%` (`164`, `exp51`)** | **`+9.5pp`** | **`163/164`** |
| **`spec -> arm64` Unseen Paraphrases (`n=251`)** | `13.6% → 32.3%` (`81`, `exp40`) | **`27.9% → 41.4%` (`104`, `exp51`)** | **`+9.1pp` (2.05× P@1)** | **`103/104`** |
| **`spec -> arm64` Unseen Para Real Mach-O (`n=52`)** | `5.8% → 13.5%` (`7`, `exp40`) | **`13.5% → 26.9%` (`14`, `exp51`)** | **`+13.4pp` (2.0×)** | **`14/14` (`100%`)** |

### 2. Full Round 6 Benchmarks Including Unseen Apple `dyld_shared_cache`
| Checkpoint & Benchmark | `pass@1` | `pass@4` | `pass@8` | **`pass@16`** | **Z3 `2^384`-Proved** |
|---|---:|---:|---:|---:|---:|
| **`exp52`** `x86 -> arm64` full `test.jsonl` (`n=307`) | `62.2%` (`191`) | `67.4%` (`207`) | `71.0%` (`218`) | **`72.3%` (`222`)** | `217/222` |
| **`exp52`** `x86 -> arm64` full `test.jsonl` Mach-O (`n=108`) | `34.3%` (`37`) | `40.7%` (`44`) | `45.4%` (`49`) | **`46.3%` (`50`)** | `48/50` |
| **`exp52`** `x86 -> arm64` unseen `dyld_shared_cache` (`n=392`) | `21.9%` (`86`) | `26.8%` (`105`) | `29.8%` (`117`) | **`31.4%` (`123`)** | `118/123` |
| **`exp51`** `spec -> arm64` seen (`n=297`) | `50.5%` (`150`) | `55.9%` (`166`) | `56.9%` (`169`) | **`59.6%` (`177`)** | `174/177` |
| **`exp51`** `spec -> arm64` unseen paraphrases (`n=297`) | `26.3%` (`78`) | `31.3%` (`93`) | `35.7%` (`106`) | **`40.1%` (`119`)** | `116/119` |
| **`exp51`** `spec -> arm64` unseen para Mach-O (`n=98`) | `15.3%` (`15`) | `18.4%` (`18`) | `25.5%` (`25`) | **`29.6%` (`29`)** | `27/29` |

---

## Round 7 & Track 1 Results (128-bit NEON, CEGIS, 1.5B Scaling, & 99 macOS Wins)

Verified natively on Apple Silicon (`MAP_JIT`) and hardened Z3 SMT provers (`2^384` scalar / `2^512` 128-bit NEON) with symbolic uninitialized scratch registers and symbolic initial `NZCV` flags (`runs/round7_colab/m1_z3_verified_round7_report.json`):

| Experiment / Benchmark | `Pass@1` | **`Pass@16`** | **+ CEGIS** | **Z3 Proved** | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **`exp60`** 128-bit SSE4.2 → NEON Clang (`n=80`) | `50.0%` (`40`) | **`71.3%` (`57`)** | — | **`57/57` (`100%` `2^512`)** | Zero-to-one SIMD compiler + `2×` smaller `rotl_u64_32` (`rev64.4s`) |
| **`exp60`** Real Apple `dyld_shared_cache` NEON (`n=84`) | `11.9%` (`10`) | **`26.2%` (`22`)** | — | `12/22` (`2^512`) | Translates real macOS system SIMD leaves (`48.2%` overall) |
| **`exp52` + CEGIS** Scalar `test.jsonl` (`n=307`) | `62.2%` (`191`) | `72.3%` (`222`) | **`73.9%` (`227`)** | `222/227` (`2^384`) | Stage-1 CEGIS rescues `+5` zero-GPU (`+1.63pp`) |
| **`exp52` + CEGIS** Unseen Apple DSC (`n=392`) | `21.9%` (`86`) | `31.4%` (`123`) | **`32.4%` (`127`)** | `122/127` (`2^384`) | `exp61` (`+1`) + Stage-1 CEGIS (`+3`) = `+1.02pp` |
| **`exp62`** `Qwen2.5-Coder-1.5B` SFT `test.jsonl` (`n=307`) | `33.6%` (`103`) | `52.1%` (`160`) | `56.4%` (`173`) | `152/160` (`2^384`) | Cold `0.69`-epoch `1.5B` trails RLVR `0.5B` by `-18pp` |
| **`exp62`** `Qwen2.5-Coder-1.5B` SFT Apple DSC (`n=392`) | `15.6%` (`61`) | `24.2%` (`95`) | `27.0%` (`106`) | `87/95` (`2^384`) | Stage-1 CEGIS adds `+2.8pp` to `1.5B` |

### 99 Z3-Proved Superoptimizations Over Shipped macOS & Apple Clang
```bash
./anc verify-mac-wins
# Scalar ARM64 (Z3 2^384): 78/78 MAP_JIT | 78/78 Z3-proved | -352B (77 shipped macOS)
# 128-bit NEON (Z3 2^512): 21/21 MAP_JIT | 21/21 Z3-proved | -88B (15 shipped macOS)
# TOTAL: 99/99 formally re-proved on-device in 2.86s
```
Plus **8/8 live standalone Apple Clang `-O2` & `-O3` C/NEON reproducers** (`python3 eval/reproduce_llvm_bugs.py` → `runs/superopt_catalog/LLVM_REPRODUCERS.md`), including `FEAT_SHA3` `xar.2d` (`20B → 8B`, `-60%`), `rev64.4s` (`16B → 8B`, `-50%`), `AppleMediaServices` (`24B → 8B`, `-66.7%`), and `git-remote-testsvn` (`16B → 8B`, `-50%`).

---

## Track 2 & Track 3: Extended ABI (`verify-mem`) & CryptoGate (`cryptogate suite`)

- **Extended ABI (`./anc verify-mem`, `16/16` live pass):**
  - `arm64-u128-pair` `(x0, x1)`: `4/4` Z3 `2^384`-proved (`__uint128_t` carry/borrow, `64×64→128` mul, `NSRange`).
  - `arm64-hfa4` `(v0, v1)` / `d0..d3`: `3/3` Z3-proved (`xar.2d` `-66.7%`, `rev64.4s` `-72.7%`, `CGRectInset` IEEE-754 `2^768`).
  - `arm64-mem64-leaf` (64B guard-paged RO/RW buffers + bounded loops): `5/5` Z3 `2^512` + `dudect` proved (`ct_memcmp_32` `-54.5%` & `~13×` faster; `chacha20_col_round_64` `-27.6%` & `2.8×` faster; `bswap32_16_loop` `7.5×`; `xar_mix64` `-37.5%`; `xor_stream64` `20×`), plus `4/4` adversarial safety traps caught.
- **CryptoGate (`./anc cryptogate suite`, `18/18` live pass):**
  - `6/6` crypto kernels certified, `6/6` vulnerabilities caught (early-exit `memcmp`, S-box cache leak, secret branch, `udiv`, OOB read, non-equiv MAC), `4/4` automated leaky-to-CT repairs proved (`memcmp` `13.8×`, S-box → `tbl.16b` `16.5×`, `cswap` → `bsl.16b` `10.6×`, `cbz` → `csel`), and `2/2` `.o` CI gate checks.
- **Hardware Crypto & Clang `-O3` CT Regression (`runs/cryptogate/REAL_CRYPTO_AUDIT.md`):**
  - `5/5` Z3 `2^512` + `dudect` certifications (`u256_add` `1.77×`, `u256_sub` `1.88×`, `FEAT_DIT`, `FEAT_PMULL` `52.0×`, `FEAT_AES` FIPS-197) and live detection of Apple Clang 16 `-O2 → -O3` secret-branch insertion (`tbnz w2, #0`).

---

## Upstream Open-Source Cryptography Audits & Mach-O Rewriter (`./anc-opt` / `CC=./anc-cc`)

- **End-to-End Native Executable (`python3 eval/anc_opt_e2e_demo.py`, `runs/anc_opt/ANC_OPT_REPORT.md`):** `7/8` leaf symbols Z3-proved & patched (`368B` saved, non-leaf caller untouched), **`7.22×`** faster end-to-end vs Apple Clang `-O2`.
- **Wave 1 (`UPSTREAM_CRYPTO_AUDIT.md`):** Unmodified **`kokke/tiny-AES-c`**, **`TweetNaCl`**, and **`LoupVaillant/Monocypher`** (`5/5` verify kernels auto-patched via `CC=./anc-cc -O2`, `TweetNaCl ≡ Monocypher` binary proof, `Monocypher::_fe_cswap` `384B → 92B` with `0` stack spills, `tiny-AES-c` `FEAT_AES` `16.5×` faster).
- **Wave 2 (`runs/upstream_crypto_audit_v2.json`, `LLVM_BUG_REPORTS.md`):** `12/12` Z3-proved (`UNSAT`), `12/12` `dudect |t| <= 1.53`:
  - **`jedisct1/libsodium`** (`crypto_verify_{16,32,64}`): NEON `umaxv.4s` cuts size `-50%` to `-75%` and runs **`34.9×`–`111.6×` faster** on M1.
  - **`bitcoin-core/secp256k1`**: `scalar_cmov` (`116B → 40B`, `-65.5%`, `1.58×` aliased / **`1.82×` disjoint**, `0` spills), `fe_cmov` (`140B → 64B`, `1.58×` aliased / **`1.74×` disjoint**), `fe_add` (`76B → 40B`, `0.81×` aliased due to M1 128b store-to-load forwarding / **`1.33×` disjoint**), `scalar_eq`, `scalar_is_zero`.
  - **`Mbed-TLS/mbedtls` v3.6.2**: `FEAT_DIT` `cmp + csetm` across `ct_uint_lt` (16-alignment debiased **`1.056×`** confirmed ISA win; `-1` to `-2` insns across `ct_uint_eq`, `ct_bool`, `ct_uint_if` — see 16-alignment audit below).

---

## Round 8 (`exp70`) & Round 8.5 (`exp71`) Surgical `PATCH` Repair (`runs/round8_exp70/exp70_report.json`, `runs/round8_5_exp71/exp71_report.json`)

Warm-merged from `exp52` (`Qwen2.5-Coder-0.5B`, LoRA `r=64, alpha=128`) on Colab NVIDIA L4 (`bf16`), verified by Z3 SMT (`2^384` scalar / `2^512` mem64):

| Checkpoint | `val_patch_240` (`pass@1 → pass@8`) | `onpolicy_exp52_333` (`pass@1 → pass@8`) | `upstream_crypto_9` (`pass@8`) | Valid `PATCH` Syntax | Key Finding |
|---|---:|---:|---:|---:|---|
| **`exp70` Stage 1 Surgical `PATCH` SFT** *(shipped)* | **`51.25%` (`123`) → `77.50%` (`186`)** | `0.30%` (`1`) → `0.30%` (`1`) | **`11.11%` (`1/9`)** | `99.9%` | Zero-shot Z3-proved `AppleMediaServices` superopt (`PATCH 2 3 / 1a9f3000 / END`); `63` Dark-Memory items (`p8 & !p1`) |
| **`exp70` Stage 2 Untriaged GRPO (75 steps)** | `44.17%` (`106`) → `67.92%` (`163`) | `0.30%` (`1`) → `0.30%` (`1`) | `0.00%` (`0/9`) | `48.1%` | Untriaged pool had `frac_reward_zero_std = 0.4–0.8`, collapsing entropy (`0.097 → 0.018`) & syntax |
| **`exp71` Stage 1 `NullSpace` SFT (`λ=0.15`, multi-scale `PATCH 0 N`)** | `49.17%` (`118`) → `73.75%` (`177`) | **`0.60%` (`2`) → `0.90%` (`3`)** | `0.00%` (`0/9`) | `99.9%` | 3× higher `onpolicy_exp52` rescue; `mean_energy = 0.9474`, but `anchor_compile_100` shifted output head to `PATCH` (`valid_hex: 100 → 1`) without raw-hex replay |
| **`exp71` Stage 2 Dark-Memory Triaged GRPO (75 steps)** | `36.67%` (`88`) → `67.08%` (`161`) | `0.30%` (`1`) → `0.60%` (`2`) | `0.00%` (`0/9`) | **`100.0%`** | Live Dark-Memory triage (`640` screened → `245` `0<k<6` selected, `48.59%` zero-variance waste eliminated) fixed `exp70` syntax collapse (`48.1% → 100.0%`) |

**Architectural Takeaways:**
1. **`exp70` Stage 1 SFT stays shipped** as our exact stacked rank-96 MLX adapter (`mlx_adapters/exp70_r8_surgical_patch_sft`, `max_err = 2.5e-5`) because it wins both `val_patch_240` (`77.50%` vs `73.75%`) and `upstream_crypto_9` (`1/9` vs `0/9`).
2. **Adapter specialization is validated:** NullSpace spectral regularization alone (`λ=0.15`) preserves internal projection energy (`0.9474`) without preventing format-head drift (`hex` → `PATCH`) when SFT is 100% `PATCH`-only. Keeping `exp52` (`x86_to_arm64`) and `exp70` (`surgical_patch`) as separate specialized LoRAs avoids catastrophic interference cleanly.
3. **Dark-Memory triage eliminates RL syntax collapse:** Filtering `640` candidates down to the `245` (`38.3%`) with `0 < k < 6` live Z3 passes eliminated `48.59%` zero-variance steps (`91` `SOLVED_ALL` + `220` `STRICTLY_ABSENT`) and lifted post-GRPO valid `PATCH` syntax from `48.1%` (`exp70`) to **`100.0%`** (`exp71`).

---

## Soundness, Dual-Solver Certification, Alignment-Debiased M1, & Clean-Room Unmodified Library Audits

### 1. Lifter-vs-M1 Hardware Differential Soundness & Dual-Solver Certification (`eval/fuzz_lifter_soundness.py`, `eval/audit_dual_solver_certs.py`)
Differential consistency fuzzing comparing our Python Z3 lifters (`verifier/arm64_lifter.py`, `verifier/neon_lifter.py`, `verifier/mem_lifter.py`) and browser TypeScript Z3-Wasm lifter (`studio/src/engine/z3Prover.ts`) directly against native Apple Silicon M1 (`MAP_JIT`) execution, plus **independent dual-solver SMT-LIB2 replay (`Z3 + Bitwuzla 0.11.0`, `runs/dual_solver_cert_audit.json`)**:
- **Scalar ARM64 (`verifier/arm64_lifter.py`):** `4,580` random & adversarial programs × `24` test vectors = **`109,920` checks — `0` crashes, `0` mismatches** (after fixing 5 discovered fail-open bugs: FEAT_MTE `op1=0b011`, `SP`/`WSP` in `addsub_imm`/`addsub_ext`/`logic_imm`, `x18..x30` callee-saved clobbers, and 32-bit `rev64`/bitfield/`extr` bounds).
- **128-Bit NEON (`verifier/neon_lifter.py`):** `121` instruction templates × `32` vector states = **`3,872` checks — `0` crashes, `0` mismatches**.
- **Bounded Memory (`verifier/mem_lifter.py`):** `13` kernel templates × `16` buffer states = **`208` checks — `0` crashes, `0` mismatches** (`ldursh` fails closed cleanly).
- **Studio Browser Prover (`studio/src/engine/z3Prover.ts`):** `31/31` Node + Z3-Wasm regression checks passing (`eval/check_studio_soundness.mjs`), locking in all 9 fixed unallocated-encoding / bitmask / carry-flag decoder bugs plus `loop_ind` (`K=8` RO `x2` table & `K=24` `eor3.16b`) and `region` (`rax1.2d` + `bcax.16b`) proofs and counterexamples.
- **Independent Dual-Solver `--strict-cert` Audit (`Z3 + Bitwuzla 0.11.0`, `runs/dual_solver_cert_audit.json`):** **`125/125` (`100.0%`)** independently confirmed `UNSAT` by non-Z3 solver `bitwuzla 0.11.0` (plus **`9/9` (`100%`)** browser Studio `.smt2` exports):
  - `99/99` macOS & Apple Clang superopt wins (`78/78` scalar `QF_BV` + `21/21` NEON `QF_BV`/`QF_BVFP`, `4.04s` total)
  - `12/12` Wave-2 upstream cryptography wins (`libsodium`, `secp256k1`, `Mbed-TLS`, `1.33s` total)
  - `14/14` clean-room Mach-O `.o` symbols under `./anc verify-obj-equiv --require-ct --strict-cert` (`7/7` E2E crypto demo, **`5/5`** unmodified `Monocypher`, `2/2` unmodified `TweetNaCl`)
  - *Bugs caught & eliminated by real Bitwuzla replay:* unary `(or x)` (forbidden by SMT-LIB2 v2.6) and Z3-proprietary `fp.to_ieee_bv` / `QF_FPBV` (replaced with pure standard `QF_BVFP` `((_ to_fp eb sb) r) = fp` witness axioms + dead-lane cone-of-influence pruning).
- **Clean-Room Standalone Re-Checker (`./anc verify-obj-equiv`, `verifier/recheck_obj.py`):** Hard TCB split (zero `anc_opt`/`cryptogate`/`mlx_compiler`/`mlx` imports), checks byte-for-byte invariance outside modified slots, exports pure standard SMT-LIB2 v2.6 (`QF_BV`/`QF_ABV`/`QF_BVFP`), replays via external `bitwuzla` / `cvc5` / `z3 -smt2`, and embeds `assumptions_and_departures` (`SPEC_LIMITS.md`, `verifier/trust_boundary.py`).

### 2. 16-Alignment Debiased M1 Benchmark & `secp256k1` Store-to-Load Forwarding Audit (`eval/audit_alignment_m1.py`, `runs/alignment_audit_m1.json`)
To eliminate Apple M1 32B/64B fetch-block alignment artifacts (Mytkowicz et al., ASPLOS '09), every Wave-2 win was re-measured across all **16 entry-point alignments** (`0, 4, 8, ..., 60` bytes inside a 64B `.p2align 6` line) with 95% bootstrap CIs, plus an aliased single-buffer vs 16-buffer disjoint-ring check for `secp256k1` (`runs/third_party_cc_audit.json`):

| Kernel | 16-Align Median (95% CI) | Aliased vs Disjoint Ring (M1) | Honest Verdict |
|---|---:|---:|---|
| **`libsodium::crypto_verify_16`** | **`35.40×`** (`[35.22×, 35.62×]`) | — | **`CONFIRMED_ISA_WIN`** |
| **`libsodium::crypto_verify_32`** | **`70.83×`** (`[70.39×, 71.15×]`) | — | **`CONFIRMED_ISA_WIN`** |
| **`libsodium::crypto_verify_64`** | **`106.44×`** (`[105.73×, 107.18×]`) | — | **`CONFIRMED_ISA_WIN`** |
| **`mbedtls_ct_uint_lt`** | **`1.056×`** (`[1.044×, 1.078×]`) | — | **`CONFIRMED_ISA_WIN`** |
| **`mbedtls_ct_{uint_eq,uint_if,bool}`** | `0.999×–1.003×` | — | **Size/DIT win; earlier `1.36–2.33×` was harness/alignment artifact** |
| **`secp256k1_scalar_cmov`** | — | `1.583×` aliased / **`1.820×`** disjoint | **`CONFIRMED_ISA_WIN`** (`-65.5%` size, `0` spills) |
| **`secp256k1_fe_cmov`** | — | `1.582×` aliased / **`1.740×`** disjoint | **`CONFIRMED_ISA_WIN`** (`-54.3%` size, `0` spills) |
| **`secp256k1_fe_add`** | — | `0.810×` aliased / **`1.334×`** disjoint | **Throughput win on disjoint elements; M1 128b store-to-load penalty when self-aliased** |
| **`secp256k1_{scalar_eq,is_zero}`** | — | `1.001×` aliased / `0.999–1.042×` disjoint | **Latency tie (size win only)** |

### 3. Unmodified Third-Party Crypto Libraries Built via `CC=./anc-cc -O2` (`eval/audit_third_party_cc.py`, `runs/third_party_cc_audit.json`)
Built directly from unmodified upstream C sources in `third_party_crypto/`, verified in an isolated clean-room subprocess via `./anc verify-obj-equiv --require-ct --strict-cert` (`Z3 + Bitwuzla 0.11.0`), and linked against native ARM64 cryptographic test suites (AEAD, X25519 key exchange, EdDSA sign/verify, BLAKE2b, FIPS-197 AES, NaCl secretbox) confirming 100% bit-identical digests vs vanilla Apple Clang `-O2`:

| Unmodified Library | Total Symbols | Patched & Clean-Room Proved | Per-Symbol Blocker Census | Native Crypto Suite vs Clang `-O2` |
|---|---:|---:|---|---|
| **`Monocypher` (`monocypher.c`)** | `77` | **`7/7`** (`_crypto_verify{16,32,64}`, **`_fe_cswap`** `384B → 92B`, **`_crypto_eddsa_trim_scalar`** `280B → 32B`, **`_crypto_aead_init_djb`** `328B → 28B`, **`_crypto_aead_init_ietf`** `336B → 36B`; `-1172B` Mach-O / `-1176B` ELF64) | `57` relocs/calls, `1` >2KB, `12` eligible leaves no win, `7` proved | **100% bit-identical** (`verify` + AEAD + X25519 + EdDSA + BLAKE2b) |
| **`TweetNaCl` (`tweetnacl.c`)** | `33` | **`2/2`** (`_crypto_verify_{16,32}_tweet`, `-54.5%`) | `30` relocs/calls, `1` eligible leaf no win, `2` proved | **100% bit-identical** (`verify` + secretbox) |
| **`tiny-AES-c` (`aes.c`)** | `12` | `0/0` (byte-for-byte invariant) | `10` relocs/calls, `2` eligible leaves no win | **100% bit-identical** (FIPS-197 ECB + CBC) |

### 4. Full Upstream Repo Builds & Official Test Suites under `CC=./anc-cc` (`eval/audit_upstream_builds.py`, `runs/upstream_full_builds_audit.json`)
Built directly from unmodified upstream release archives/git repositories (`make` / `./configure && make` with `CC=./anc-cc`), combining **Leaf `mem64` Superopt + Sound Lockstep Loop Induction + Reloc-Safe Intra-Function Region Superopt**, executing each project's official upstream test suite, and verifying every patched `.o` via clean-room `verifier/recheck_obj.py --require-ct --strict-cert` (`Z3 + Bitwuzla 0.11.0`):

| Upstream Project | Ref | Build & Test Command | `.o` Compiled | Auto-Patched Symbols | Clean-Room Strict Cert | Official Test Suite |
|---|---|---|---:|---:|---|---|
| **`LoupVaillant/Monocypher`** | `4.0.2` | `make CC=./anc-cc CFLAGS='-O2 -Wall -Wextra -std=c99' static-library test` | `4` | **`41/41`** (`-12,864B` active in `lib/monocypher.o`: `7` leaf + `1` lockstep loop `_chacha20_rounds` + `33` reloc-safe region symbols) | **`41/41` `dual_solver_unsat_confirmed`** (`ct_static=True`) | **`All tests OK!`** |
| **`jedisct1/libsodium`** | `1.0.20-RELEASE` | `./configure CC=./anc-cc CFLAGS=-O2 --disable-shared && make -j2 check` | `195` | **`10/10`** (`-276B` active across `6` `.o`s: `verify.o` + `aegis128l_soft.o` + `aegis256_soft.o` + `chacha20_ref.o` + tests) | **`10/10` `dual_solver_unsat_confirmed`** (`ct_static=True`) | **`80/80 PASS` (`0 FAIL`)** |
| **`bitcoin-core/secp256k1`** | `v0.5.1` | `./configure CC=./anc-cc CFLAGS=-O2 --disable-shared && make -j2 && make check` | `8` | **`11/11`** (`-68B` active across `5` `.o`s: `libsecp256k1_la-secp256k1.o` `ellswift`, `schnorrsig_verify`, `modinv32`/`modinv64`) | **`11/11` `dual_solver_unsat_confirmed`** (`ct_static=True`) | **`2/2 PASS`** (`tests` + `noverify_tests`) |
| **`kokke/tiny-AES-c`** | `master` | `make CC=./anc-cc LD=./anc-cc LDFLAGS=-O2 test.elf` (AES-128/192/256) | `2` | `0` (byte-for-byte invariant) | **`VERIFIED`** | **`3/3 PASS`** (NIST FIPS-197) |
| **`Mbed-TLS/mbedtls`** | `v3.6.2` | `cmake -DCMAKE_C_COMPILER=./anc-cc -DCMAKE_C_FLAGS=-O2 && cmake --build build --target selftest -j2` | `137` | **`1/1`** (`-4B` in `rsa.c.o::_hash_mprime`, reloc-safe region) | **`1/1` `dual_solver_unsat_confirmed`** (`ct_static=True`) | **`30/30 PASS`** (`selftest`) |
| **`LoupVaillant/Monocypher` (Linux AArch64 ELF64)** | `4.0.2-elf64` | `./anc-cc --target=aarch64-unknown-linux-gnu -O2 -ffreestanding -c src/monocypher.c src/optional/monocypher-ed25519.c` | `2` | **`36/36`** (`-12,540B` active in `monocypher.linux_arm64.o`: `7` leaf + `29` reloc-safe region symbols) | **`36/36` `dual_solver_unsat_confirmed`** (`ct_static=True`) | **`ELF64 verified`** (`\x7fELF`) |

**Total:** **`348`** unmodified upstream `.o` objects compiled via `CC=./anc-cc` across **6** targets (Mach-O + Linux AArch64 ELF64), **`99`** auto-patched symbols (`-25,752B` active code), **`99/99`** `Z3 + Bitwuzla 0.11.0` dual-solver `--require-ct --strict-cert` confirmed, **`6/6`** official upstream suites/audits green.

### 5. Sound Lockstep Loop Induction & Reloc-Safe Intra-Function Region Superopt (`verifier/loop_induction.py`, `verifier/region_lifter.py`, `anc_opt/region_opt.py`)
- **Lockstep Loop Induction (`_chacha20_rounds`, `K=10` double-rounds over all $2^{512}$ inputs):**
  - **Zero-stack 4-way-interleaved scalar (`472B → 464B`, `0` stack spills):** **`1.11×` faster on native Apple M1** (`97.8 ns → 88.2 ns`), proved by Z3 in `1.18s` and confirmed `UNSAT` by Bitwuzla `--strict-cert` in `18.05ms`.
  - **Cross-ISA scalar → NEON (`472B → 176B`, `-62.7%`):** Proved by Z3 + Bitwuzla `--strict-cert` (`208ms`); adversarial tests reject wrong trip counts (`K=9`), 1-bit rotation bugs, and hidden loop-carried state.
- **Reloc-Safe Region Superopt (Mach-O + Linux ELF64 `-ffunction-sections`):**
  - Unrestricted flat-memory `QF_ABV`/`QF_BV` equivalence (zero aliasing assumptions), conservative live-out analysis, in-place `nop`-padded rewrites leaving every relocation word and branch offset byte-invariant, and `<=96`-instruction chunking keeping Bitwuzla replay `~20ms`/hunk on large stack wipes.
- **Evaluation Harness, Failure Detectors & Verified Brevity/CT DPO (`eval/failure_detectors.py`, `autoresearch/run_experiment.py`, `pipeline/build_verified_dpo.py`, `autoresearch/grpo_shaping.py`, `mlx_compiler/train_verified_dpo_mlx.py`):**
  - Deterministic model-vs-harness-vs-oracle failure attribution (`ppv@pi0 × coverage`) across `757` Best-of-16 traces, atomic experiment runner with formal/CT backpressure checks and MAD noise guard, and solved-only GRPO brevity shaping.
  - **Zero-leakage Z3-verified DPO dataset (`pipeline/build_verified_dpo.py`):** **`555` Z3-proved both-correct preference pairs** (`514` train + `41` grouped val; `0` overlap with `val`/`test`/`test_dsc` by `id`, `arm64_hex`, or `x86_64_hex`; `390` `strict_shorter_bytes` + `165` `ct_hardening` branched-vs-CT scalar pairs unlocked by `touched_mem` in `verifier/mem_lifter.py`).
  - **Local Apple Silicon MLX Verified-DPO (`exp90`, `mlx_compiler/train_verified_dpo_mlx.py`):** fp32 LoRA upcasting + grad-clip `1.0` + RPO anchoring (`nll_weight=0.50`, `beta=0.25`, `lr=5e-6`, task-pure `x86_to_arm64`) lifts held-out grouped DPO preference accuracy `0.0% → 100.0%` (`margin +4.45`, `loss 0.693 → 0.271`) while holding greedy Z3 functional `val` pass@1 (`0.2083`, `8.8B` avg, `100%` CT) with zero collapse (vs. unanchored `nll_weight=0.05` DPO which collapsed greedy Z3 `test` pass@1 from `9/24 → 3/24`, automatically caught by `run_experiment.py --metric val_gated_score`). Also wired as Stage 2.5 (`DPOTrainer`, `ANC_DPO_DATA`) in `autoresearch/train.py` for remote GPU runs (`autoresearch/run_exp90_dpo_grpo.sh`, `colab/run_exp90_colab.py`).

### 6. Paired Alternating AB/BA Apple Silicon M1 Cycle-Benchmark Suite (`eval/bench_m1_crypto_suite.py`, `runs/m1_crypto_interleaved_bench.json`)
Measured natively on Apple Silicon M1 (`MAP_JIT`) via `bench_mem64_interleaved_gate` (`20` paired alternating AB/BA rounds per kernel, `12.5k–100k` iterations/round, `2,000`-resample bootstrap 95% confidence intervals, `13/13` live bit-exact outputs verified):

| Kernel | Orig → Opt Size | Delta | Z3 Proof | Orig → Opt Median (ns) | **M1 Speedup (95% CI)** | Verdict |
|---|---:|---:|---|---:|---:|---|
| **`Monocypher 4.0.2 (-O2) :: _crypto_aead_init_ietf`** | `336B → 36B` | `-89.3%` | `mem64` (`2^512`) | `20.97 → 2.91` | **`7.19×`** `[7.16, 7.35]` | `CONFIRMED_M1_WIN` |
| **`Monocypher 4.0.2 (-O2) :: _crypto_aead_init_djb`** | `328B → 28B` | `-91.5%` | `mem64` (`2^512`) | `20.85 → 2.91` | **`7.17×`** `[7.08, 7.47]` | `CONFIRMED_M1_WIN` |
| **`Monocypher 4.0.2 (-O2) :: _crypto_eddsa_trim_scalar`** | `280B → 32B` | `-88.6%` | `mem64` (`2^512`) | `17.04 → 2.91` | **`5.90×`** `[5.83, 6.60]` | `CONFIRMED_M1_WIN` |
| **`FEAT_SHA3 :: 16-Round XAR Loop (xar.2d)`** | `72B → 48B` | `-33.3%` | `loop_ind` (`K=16`) | `111.73 → 39.25` | **`2.84×`** `[2.73, 2.85]` | `CONFIRMED_M1_WIN` |
| **`Monocypher 4.0.2 (-O2) :: _fe_cswap`** | `384B → 92B` | `-76.0%` | `mem64` (`2^512`) | `14.06 → 6.91` | **`2.04×`** `[2.04, 2.05]` | `CONFIRMED_M1_WIN` |
| **`FEAT_SHA3 :: 24-Round ARX Loop (eor3.16b)`** | `56B → 48B` | `-14.3%` | `loop_ind` (`K=24`) | `80.51 → 54.55` | **`1.48×`** `[1.41, 1.48]` | `CONFIRMED_M1_WIN` |
| **`TweetNaCl (-O2) :: _crypto_verify_32_tweet`** | `88B → 40B` | `-54.5%` | `mem64` (`2^512`) | `1.69 → 1.16` | **`1.46×`** `[1.42, 1.46]` | `CONFIRMED_M1_WIN` |
| **`Monocypher 4.0.2 (-O2) :: _chacha20_rounds`** | `472B → 464B` | `-1.7%` | `loop_ind` (`K=10`) | `215.60 → 164.01` | **`1.31×`** `[1.30, 1.34]` | `CONFIRMED_M1_WIN` |
| **`FEAT_SHA3 :: Keccak theta+chi (rax1.2d + bcax.16b)`** | `60B → 36B` | `-40.0%` | `mem64` (`2^512`) | `1.35 → 1.09` | **`1.24×`** `[1.24, 1.24]` | `CONFIRMED_M1_WIN` |
| **`Monocypher 4.0.2 (-O2) :: _crypto_verify64`** | `76B → 64B` | `-15.8%` | `mem64` (`2^512`) | `4.36 → 3.76` | **`1.16×`** `[1.16, 1.17]` | `CONFIRMED_M1_WIN` |
| **`Monocypher 4.0.2 (-O2) :: _crypto_verify32`** | `52B → 40B` | `-23.1%` | `mem64` (`2^512`) | `3.22 → 2.91` | **`1.10×`** `[1.01, 1.13]` | `TIE_OR_SIZE_ONLY` |
| **`TweetNaCl (-O2) :: _crypto_verify_16_tweet`** | `60B → 32B` | `-46.7%` | `mem64` (`2^512`) | `1.26 → 1.16` | **`1.08×`** `[1.08, 1.08]` | `CONFIRMED_M1_WIN` |
| **`Monocypher 4.0.2 (-O2) :: _crypto_verify16`** | `40B → 32B` | `-20.0%` | `mem64` (`2^512`) | `3.02 → 2.91` | **`1.04×`** `[1.04, 1.04]` | `CONFIRMED_M1_WIN` |

---

## Round 9 (`exp80`) NEON & `mem64` CEGIS Synthesizer (`mlx_compiler/cegis_neon.py`, `./anc cegis-neon`)
Closed-loop counterexample-guided (`Z3 SAT` → surgical `PATCH` / semantic repair → `Z3 UNSAT` + static CT + optional `Bitwuzla --strict-cert`) synthesis engine for `arm64-neon128-leaf` (`2^512`) and `arm64-mem64-leaf` (`2^512`..`2^1536` 3-buffer kernels):
- **Deterministic Stage 1 + Pluggable Neural Stage 2:** Repairs NEON `xar.2d` rotations, `Q`/`U`/size mismatches, `ext.16b` indices, ChaCha20 quarter-round `ror` immediates, 3-buffer 256-bit `adds`/`adcs` carry bugs, and Monocypher AEAD `stur` offsets (`8/8` CPU tests passing in `tests/test_cegis_neon.py`, including dual-solver `Bitwuzla` replay).
- **Colab GPU Training Harness (`colab/train_round9_exp80_neon_cegis.py`):** Synthesizes Z3-grounded `(buggy_draft, Z3 SAT counterexample) -> PATCH` SFT + Z3-rewarded GRPO datasets directly from the `21` shipped NEON superopt wins and `6` `mem64` crypto seeds (`27` seed kernels).



