# FiniteLoop (`finiteloop`) — Apple Silicon Neural Compiler & Formal CT Studio

> *A pun on 1 Infinite Loop — proving bounded, finite-path, constant-time Apple Silicon ARM64 execution.*

An end-to-end offline neural-compiler pipeline that trains `Qwen2.5-Coder-0.5B` LoRA models via **SFT + Constant-Time GRPO RLVR** (Karpathy `autoresearch` loop on Google Colab GPU) to compile **`x86_64` leaf functions** and **natural-language English specifications** directly into **raw executable Apple Silicon ARM64 machine-code bytes** (`uint32` little-endian instruction words, zero external assembler), verified natively on **Apple M1 (`MAP_JIT` + `fork()` + `dudect`)** and **mathematically proved across all `2^384` inputs via Z3 SMT bitvectors**.

---

## Architecture & Pipeline

1. **Native Apple Silicon ARM64 JIT Verifier + Live `dudect` CT Auditor (`verifier/`)**
   - `verifier/arm64_jit_verifier.c`: Persistent worker process using `mmap(MAP_JIT)`, `pthread_jit_write_protect_np`, `sys_icache_invalidate`, `fork()` + `alarm()` sandboxing, `mach_absolute_time()` nanosecond benchmarking, and a live `DUDECT` Welch's `t`-test (`|t| < 4.5`) side-channel timing auditor.
   - `verifier/arm64_lifter.py`: Deterministic pure-leaf ARM64 → SSA C lifter (`629/629` M1 `selfcheck` pass rate) and **Z3 SMT `2^384` formal equivalence prover** (`prove_arm64_equiv_z3`), proving bit-exact equivalence or synthesizing an exact single-point counterexample.
   - `verifier/client.py` & `verifier/server.py`: Static pure-leaf + constant-time screener, persistent worker pool, and FastAPI HTTP RPC server (`/health`, `/verify_batch`, `/verify_interleaved`).
2. **Real Apple `dyld_shared_cache` + Universal Mach-O Corpus (`pipeline/`, 6,702 M1-verified functions)**
   - **3,374 real Apple `dyld_shared_cache` framework leaves** mined zero-copy via `mmap` across 3,225 macOS system frameworks (`extract_dyld_cache_leaves.py`: `AppKit`, `WebCore`, `WebKitLegacy`, `Photos`, `Intents`, `ANECompiler`, `IOKit`, `PassKitCore`, `AuthenticationServices`, etc.).
   - **487 real Apple Universal Mach-O leaf functions** mined from macOS/Xcode Universal binaries (`extract_universal_leaves.py`) + **2,347 `$0` Apple Clang `-O2` procedural/synthetic kernels**.
   - **2,567 M1-verified English specs + unseen paraphrases** (including 427 new Gemini 4 Neon v2 real Mach-O specs, `synthesize_specs_neon_v2.py`).
   - **Round 6 Hardened Split (`data/colab_bundle/`):** `train=5,351` (**3,465 real Mach-O**, `9.1×` Round 5), `val=652`, frozen `test=307` (containing the exact 255 original Round 1–5 held-out functions with zero leakage), and strictly held-out `test_dsc=392` unseen Apple `dyld_shared_cache` functions.
   - **Multi-register & pairwise constant-boundary hardening** (`harden_test_vectors.py`): injects `{c-1, c, c+1}` and pairwise constant sums across `x0..x2` to eliminate sparse-predicate reward hacking.
3. **Karpathy `autoresearch` SFT + Constant-Time GRPO RLVR (`autoresearch/`, `colab/`)**
   - `autoresearch/train.py`: Wall-clock-budgeted `completion_only_loss` SFT + live execution GRPO RLVR (`ANC_W_CT=0.10` constant-time bonus, `--resume-adapter` warm-starting, `ANC_AUG_PARA=true`).
4. **Interleaved Anti-Noise M1 Benchmarking + DVFS Guard (`eval/m1_interleaved_qd.py`)**
   - Strict multi-register admission gate → alternating paired M1 timing rounds under `fcntl.flock` + `pmset -g therm` & `<=3%` half-split DVFS drift guard → MAP-Elites archive (`runs/map_elites_archive.json`, **176/188 Z3-proved** held-out elites).

---

## Round 6 Verified Held-Out Results (Native Apple M1 + Z3 `2^384` Formal Proof)

All numbers below are verified natively on Apple Silicon M1 (`MAP_JIT`) and checked across all **`2^384` inputs** by Z3 (`eval/verify_round6_local.py`, `runs/round6_t4/m1_z3_verified_round6_report.json`):

### 1. Direct Apples-to-Apples Progression on Frozen Round 1–5 Held-Out Benchmarks
| Task & Split | Round 3–5 SOTA (`Pass@1 → Pass@16`) | **Round 6 SOTA (`Pass@1 → Pass@16`)** | Gain (`Pass@16`) | **Z3 `2^384`-Proved** |
|---|---:|---:|---:|---:|
| **`x86 -> arm64` ALL (`n=255`)** | `59.2% → 69.0%` (`176`, `exp41`) | **`68.2% → 77.3%` (`197`, `exp52`)** | **`+8.3pp`** | **`194/197`** |
| **`x86 -> arm64` Real Mach-O (`n=56`)** | `23.2% → 25.0%` (`14`, `exp41`) | **`35.7% → 44.6%` (`25`, `exp52`)** | **`+19.6pp` (~2×)** | **`25/25` (`100%`)** |
| **`spec -> arm64` Seen (`n=251`)** | `45.4% → 55.8%` (`140`, `exp20`) | **`56.6% → 65.3%` (`164`, `exp51`)** | **`+9.5pp`** | **`163/164`** |
| **`spec -> arm64` Unseen Paraphrases (`n=251`)** | `13.6% → 32.3%` (`81`, `exp40`) | **`27.9% → 41.4%` (`104`, `exp51`)** | **`+9.1pp` (2.05× P@1)** | **`103/104`** |
| **`spec -> arm64` Unseen Para Real Mach-O (`n=52`)** | `5.8% → 13.5%` (`7`, `exp40`) | **`13.5% → 26.9%` (`14`, `exp51`)** | **`+13.4pp` (2.0×)** | **`14/14` (`100%`)** |

### 2. Full Round 6 Benchmarks Including Unseen Apple `dyld_shared_cache` Frameworks
| Checkpoint & Benchmark | `pass@1` | `pass@4` | `pass@8` | **`pass@16`** | **Z3 `2^384`-Proved** |
|---|---:|---:|---:|---:|---:|
| **`exp52`** `x86 -> arm64` full `test.jsonl` (`n=307`) | `62.2%` (`191`) | `67.4%` (`207`) | `71.0%` (`218`) | **`72.3%` (`222`)** | `217/222` |
| **`exp52`** `x86 -> arm64` full `test.jsonl` Mach-O (`n=108`) | `34.3%` (`37`) | `40.7%` (`44`) | `45.4%` (`49`) | **`46.3%` (`50`)** | `48/50` |
| **`exp52`** `x86 -> arm64` unseen `dyld_shared_cache` (`n=392`) | `21.9%` (`86`) | `26.8%` (`105`) | `29.8%` (`117`) | **`31.4%` (`123`)** | `118/123` |
| **`exp51`** `spec -> arm64` seen (`n=297`) | `50.5%` (`150`) | `55.9%` (`166`) | `56.9%` (`169`) | **`59.6%` (`177`)** | `174/177` |
| **`exp51`** `spec -> arm64` unseen paraphrases (`n=297`) | `26.3%` (`78`) | `31.3%` (`93`) | `35.7%` (`106`) | **`40.1%` (`119`)** | `116/119` |
| **`exp51`** `spec -> arm64` unseen para Mach-O (`n=98`) | `15.3%` (`15`) | `18.4%` (`18`) | `25.5%` (`25`) | **`29.6%` (`29`)** | `27/29` |

---

## Round 7 & Track 1 Breakthroughs (128-bit NEON, CEGIS, 1.5B Scaling, & 99 Shipped macOS Superopt Wins)

All Round 7 results are verified natively on Apple Silicon (`MAP_JIT`) and checked by our **hardened Z3 SMT provers (`2^384` scalar / `2^512` 128-bit NEON)** with **symbolic uninitialized scratch registers (`x6..x30`, `v4..v31`) & symbolic initial `NZCV` flags** (`runs/round7_colab/m1_z3_verified_round7_report.json`):

### 1. Round 7 Experiment Scorecard (`exp60`, `exp61`, `exp62` + Stage-1 CEGIS)
| Experiment / Benchmark | `Pass@1` | **`Pass@16`** | **+ CEGIS** | **Z3 Proved** | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **`exp60`** 128-bit SSE4.2 → NEON Clang (`n=80`) | `50.0%` (`40`) | **`71.3%` (`57`)** | — | **`57/57` (`100%` `2^512`)** | Zero-to-one SIMD neural compiler + `2×` smaller `rotl_u64_32` (`rev64.4s`) |
| **`exp60`** Real Apple `dyld_shared_cache` NEON (`n=84`) | `11.9%` (`10`) | **`26.2%` (`22`)** | — | `12/22` (`2^512`) | First neural compiler translating real macOS system SIMD leaves (`48.2%` overall) |
| **`exp52` + CEGIS** Scalar `test.jsonl` (`n=307`) | `62.2%` (`191`) | `72.3%` (`222`) | **`73.9%` (`227`)** | `222/227` (`2^384`) | **New SOTA:** Stage-1 CEGIS rescues `+5` zero-GPU (`+1.63pp`) |
| **`exp52` + CEGIS** Unseen Apple DSC (`n=392`) | `21.9%` (`86`) | `31.4%` (`123`) | **`32.4%` (`127`)** | `122/127` (`2^384`) | **New SOTA:** `exp61` (`+1`) + Stage-1 CEGIS (`+3`) = `+1.02pp` |
| **`exp62`** `Qwen2.5-Coder-1.5B` SFT `test.jsonl` (`n=307`) | `33.6%` (`103`) | `52.1%` (`160`) | `56.4%` (`173`) | `152/160` (`2^384`) | `0.69`-epoch cold `1.5B` trails RLVR-polished `0.5B` by `-18pp` at 3× latency |
| **`exp62`** `Qwen2.5-Coder-1.5B` SFT Apple DSC (`n=392`) | `15.6%` (`61`) | `24.2%` (`95`) | `27.0%` (`106`) | `87/95` (`2^384`) | Stage-1 CEGIS adds `+2.8pp` to `1.5B`; `1` smaller Z3-proved DSC win |

*Diagnostic note on `exp61` Neural CEGIS:* Training on synthetic 1-instruction mutations dropped SFT loss to `0.0449` (`99.7%` token acc), teaching the adapter to copy the draft (`0/81` on `test`, `1/252` on `test_dsc`). Real neural repair requires on-policy failed drafts, whereas deterministic Stage-1 CEGIS (`mlx_compiler/cegis.py`) yields consistent `+1.0pp` to `+4.2pp` lifts at zero GPU cost.

### 2. 99 Hardened Z3-Proved Superoptimizations Over Shipped macOS & Apple Clang (`./anc verify-mac-wins`)
Re-prove every single win live on your own Mac (Apple M1–M5) in **< 3 seconds** with zero LLM cost:
```bash
./anc verify-mac-wins
# Scalar ARM64 (Z3 2^384): 78/78 MAP_JIT | 78/78 Z3-proved | -352B (77 shipped macOS)
# 128-bit NEON (Z3 2^512): 21/21 MAP_JIT | 21/21 Z3-proved | -88B (15 shipped macOS)
# TOTAL: 99/99 formally re-proved on-device in 2.86s (status=PASS)
```
Plus **8/8 live standalone Apple Clang `-O2` & `-O3` C/NEON reproducers** compiled live by `/usr/bin/clang` (`python3 eval/reproduce_llvm_bugs.py` → `runs/superopt_catalog/LLVM_REPRODUCERS.md`):
- **128-bit NEON XOR+Rotate (`FEAT_SHA3` `xar.2d` missed even with `-march=armv8.2-a+sha3`):** `20B → 8B` (**`-60.0%`**, 2.5× smaller, Z3 `2^512`)
- **128-bit NEON 64-bit rotate-by-32 (`rev64.4s` missed):** `16B → 8B` (**`-50.0%`**, 2× smaller, Z3 `2^512`)
- **`AppleMediaServices` 2-bit switch identity (`paidPasswordSettingFromServerValue:`):** `24B → 8B` (**`-66.7%`**, 3× smaller, Z3 `2^384`)
- **`git-remote-testsvn::_date_overflows` redundant `-1` check:** `16B → 8B` (**`-50.0%`**, 2× smaller, Z3 `2^384`)
- **`smbd::__Z12update_owneryy` redundant `x0 == x1` guard:** `20B → 12B` (**`-40.0%`**, Z3 `2^384`)
- **`GraphComputeRT::abs(Expr)` `mask+orr+csel → tst+cinc`:** `20B → 12B` (**`-40.0%`**, Z3 `2^384`)
- **`CMCapture::_BWShiftedValueWithBitmask` dead `ctz(0)` guard before `& w1`:** `28B → 20B` (**`-28.6%`**, Z3 `2^384`)
- **`ExpansionSlotSupport::_calculate_fom` ARM64 shift-mod-32 identity:** `40B → 32B` (**`-20.0%`**, Z3 `2^384`)

---

## Track 3: Breaking the Leaf-ABI Ceiling (`./anc verify-mem`)

Extends native Apple Silicon `MAP_JIT` execution, live `dudect` timing audits, and Z3 SMT formal verification beyond single-register pure leaves (`verifier/extended_jit_verifier.c`, `verifier/extended_client.py`, `verifier/mem_lifter.py`, `eval/track3_mem_multireg_suite.py`):
- **`arm64-u128-pair` (`(x0, x1)` multi-register scalar returns):** `4/4` Z3 `2^384`-proved (`__uint128_t` add/sub with carry/borrow, `64×64→128` widening multiply, macOS Foundation `NSRange` intersection).
- **`arm64-hfa4` (`(v0, v1)` 256-bit NEON pairs & CoreGraphics `CGRect` `d0..d3`):** `3/3` Z3-proved, including `-66.7%` (`36B → 12B`) `FEAT_SHA3` `xar.2d` & `-72.7%` (`44B → 12B`) `rev64.4s` 256-bit pair superopts (`2^512`) and non-identical-bytes `CGRectInset` IEEE-754 exact proof (`2^768`).
- **`arm64-mem64-leaf` (Guard-paged 64B RO `in_buf` + 64B RW `out_buf` + bounded loops):** `5/5` Z3 `2^512` equivalence + memory-bounds-safety proved + live Apple Silicon `dudect`:
  - **`ct_memcmp_32`**: Leaky 32-iteration early-exit loop (`33` paths, `base_ct_static=False`, `dudect t > +500`) → branchless NEON (`1` path, `cand_ct_static=True`, `dudect |t| < 2.0`), **`-54.5%` smaller (`88B → 40B`)**, **`~13×` faster**!
  - **`chacha20_col_round_64`**: Full RFC 8439 ChaCha20 4-column round scalar loop → NEON 4-lane vectorized (`-27.6%`, `2.8×` faster, `dudect t = -0.36`, Z3 `2^512` proved!).
  - **`bswap32_16_loop` (`7.5×` faster)**, **`xar_mix64_sha3_superopt` (`-37.5%`, `1.2×` faster)**, and **`xor_stream64_dynamic_x2` (`20×` faster, `2^576` domain)**.
- **Adversarial safety & soundness traps (`4/4` caught):** Hardware `PROT_NONE` guard-page `SIGBUS` + Z3 `memory_oob_violation` on OOB reads & RO `in_buf` writes, exact Z3 counterexample at byte `[31]` on an off-by-one loop bug, and multi-reg `(x0, x1)` catching a missing-carry bug that single-reg `x0` misses.

```bash
./anc verify-mem   # Live 16/16 Track 3 MAP_JIT + PROT_NONE guard-page + Z3 + dudect verification (~6s)
```

---

## Track 2: CryptoGate — Apple Silicon Constant-Time Certification & CI Gate (`./anc cryptogate`)

Defense-in-depth 3-layer certification (`cryptogate/engine.py`, `cryptogate/repair.py`, `cryptogate/cli.py`, `eval/cryptogate_benchmark.py`) for ARM64 cryptographic kernels (`scalar`, `neon`, `mem64`), emitting deterministic SHA-256 JSON CT certificates (`cryptogate-cert-v1`) and semantic CI exit codes (`0` = `CERTIFIED_CT` / `PASS`, `2` = `REJECTED_*` / `FAIL`):
- **Layer 1 (Static ISA + Z3 Secret-Taint & Memory-Bounds Proof):** Rejects secret-dependent branches, secret-indexed memory addresses (S-box cache-timing leaks), OOB accesses, and variable-time hardware dividers (`udiv`/`sdiv`).
- **Layer 2 (Live Apple Silicon `MAP_JIT` + `dudect` Welch's `t`-test):** Guard-paged execution + statistical side-channel audit (`|t| <= 4.5`).
- **Layer 3 (Formal Z3 SMT Equivalence Proof):** Proves bit-exact functional equivalence across all `2^384` (scalar) / `2^512` (NEON & 64B memory) inputs.
- **18/18 Live Apple Silicon M1 Suite (`./anc cryptogate suite`):**
  - `6/6` real crypto kernels certified (`chacha20_col_round_64`, `sha3_keccak_xar_64`, `ct_memcmp_32_neon`, `ct_cswap_32_neon`, `ct_sbox16_tbl_neon`, `ct_poly_select_u64`).
  - `6/6` vulnerabilities caught (`leaky_early_exit_memcmp_32`, `leaky_secret_sbox_mem_lookup`, `leaky_secret_branch_cswap`, `leaky_scalar_udiv_mod`, `unsafe_oob_read_crypto_buf`, `buggy_non_equiv_ct_mac`).
  - `4/4` automated leaky-to-CT repairs proved & certified (`memcmp` **`13.8×`** faster, `dudect t = +656 → +0.71`; cache-leaky S-box → NEON `tbl.16b` **`16.5×`** faster; secret-branch `cswap` → NEON `bsl.16b` **`10.6×`** faster; branched scalar `cbz` select → `cmp+csel`, Z3 `2^384`).
  - `2/2` compiled Mach-O `.o` CI gate checks (`PASS` on clean `.o`, `FAIL` on dirty `.o`) + drop-in `cryptogate/github-actions-cryptogate.yml`.

```bash
./anc cryptogate suite                                         # Run live 18/18 Apple Silicon CryptoGate suite (~10s)
./anc cryptogate audit --obj build/crypto.o --abi mem64 --json # CI gate on compiled Mach-O `.o` (exit 0=PASS, 2=FAIL)
./anc cryptogate repair --c-file leaky.c --emit-obj ct.o       # Auto-repair leaky kernel -> Z3+dudect certified `.o`
python3 eval/real_crypto_audit.py                              # Apple Silicon FEAT_AES/PMULL/DIT + Clang -O1..-Os CT matrix
```

### Real-World Apple Silicon Crypto Audit (`runs/cryptogate/REAL_CRYPTO_AUDIT.md`)
- **`5/5` Hardware Crypto & 256-Bit X25519/P-256 Limb Certifications (Z3 `2^512` + Live M1 `dudect`):**
  - 256-bit 4-limb `u256_add` (`96B → 48B`, `-50.0%`, **`1.77×`** faster) & `u256_sub` (`124B → 48B`, `-61.3%`, **`1.88×`** faster) beating Apple Clang `-O2` missed `adcs`/`sbcs` chains.
  - Hardware `FEAT_DIT` (`msr dit, #1 ... msr dit, #0`), `FEAT_PMULL` (`pmull.8h`, `84B → 20B`, **`52.0×`** faster), and `FEAT_AES` (`aese.16b + aesmc.16b`) FIPS-197 Z3 `2^512` certified.
- **Real Apple Clang 16.0.0 `-O2` → `-O3` Constant-Time Regression Caught:** `cswap32_ternary_if_idiom` compiles branchless at `-O1`/`-Os` (`csel`) and `-O2` (NEON `bsl`/`bif`), but Clang `-O3` silently inserts a secret-dependent branch (`tbnz w2, #0`) — caught automatically by CryptoGate Layer 1 Z3 taint.

---

## Drop-In ARM64 Mach-O Object-File Superoptimizer (`./anc-opt` & `CC=./anc-cc`)

Binary-rewriting post-compilation pass (`anc_opt/macho_rewriter.py`, `anc_opt/optimizer.py`, `./anc-opt`, `./anc-cc`, `./anc opt`) that scans compiled ARM64 Mach-O `.o` object files, skips any function containing relocations or non-leaf calls untouched, formally proves wins via Z3 (`2^384`/`2^512`) + Apple Silicon `MAP_JIT` + CryptoGate CT checks (plus optional `--neural` on-device MLX `exp52` scalar superoptimization), patches verified replacements in-place with ARM64 `nop` tail-padding, and emits a SHA-256 proof manifest (`anc-opt-manifest-v1`):
- **End-to-End Native macOS Executable Demo (`python3 eval/anc_opt_e2e_demo.py`, `runs/anc_opt/ANC_OPT_REPORT.md`):**
  - `7/8` leaf symbols formally Z3 `2^512` proved & patched (`3` CT leaks repaired + `4` superopts, `368B` active code saved); non-leaf caller `_demo_library_pipeline` (7 external relocations) preserved untouched & linked cleanly.
  - Real native macOS executable wall-clock speedups (`CC=./anc-cc` vs Apple Clang `-O2`, 250k iters, bit-exact checksums): `u256_add` **`1.47×`**, `u256_sub` **`1.77×`**, `gf256_pmull8` **`27.87×`**, `auth_memcmp32` **`13.56×`**, `sbox16_apply` **`5.91×`**, `cswap32` **`1.42×`**, `sha3_xar` **`1.96×`**, and full end-to-end pipeline **`7.22×` faster**!
- **Upstream Open-Source Cryptography Audits (`UPSTREAM_CRYPTO_AUDIT.md`, `LLVM_BUG_REPORTS.md`):**
  - **Wave 1 (`eval/upstream_crypto_audit.py`):** Audited, Z3-proved, and patched unmodified **`kokke/tiny-AES-c`**, **`TweetNaCl 20140427`**, and **`LoupVaillant/Monocypher`** across `-O1`/`-O2`/`-O3`/`-Os` (`5/5` verify kernels auto-patched via `CC=./anc-cc -O2`, cross-library binary proof `TweetNaCl ≡ Monocypher`, `Monocypher::_fe_cswap` `384B → 92B` `4.17×` smaller with `0` stack spills, and `tiny-AES-c` `FEAT_AES` `16.5×` faster with `0` S-box loads).
  - **Wave 2 (`eval/upstream_crypto_audit_v2.py`, `runs/upstream_crypto_audit_v2.json`):** `12/12` Z3-proved (`UNSAT`), `12/12` `dudect |t| <= 1.53` wins on tier-1 production libraries:
    - **`jedisct1/libsodium`** (`crypto_verify_{16,32,64}`): Missing ARM64 NEON path (`verify.c` is SSE2-only) → verified NEON `umaxv.4s` cuts size **`-50.0%` to `-75.0%`** and runs **`34.9×`–`111.6×` faster** on Apple Silicon M1 (`135.0 → 1.21 ns` for `verify_64`).
    - **`bitcoin-core/secp256k1`**: `secp256k1_scalar_cmov` (`116B → 40B`, `-65.5%`, **`1.73×`** faster, `0` stack spills, `dudect |t|=0.03`), `secp256k1_fe_cmov` (`140B → 64B`, `-54.3%`, **`1.58×`**), `secp256k1_fe_add` (`76B → 40B`, **`1.33×`**), `secp256k1_scalar_eq` (`48B → 40B`, replacing LLVM's `cmeq/uzp1/mvn/xtn/umaxv.4h` chain), and `secp256k1_scalar_is_zero` (`32B → 28B`).
    - **`Mbed-TLS/mbedtls` v3.6.2**: ARM64 `FEAT_DIT` `cmp + csetm` replaces multi-instruction bit-twiddling across `mbedtls_ct_uint_lt` (`36B → 12B`, **`2.10×`**), `mbedtls_ct_uint_eq` (`32B → 12B`, **`2.33×`**), `mbedtls_ct_bool` (`20B → 12B`, **`1.67×`**), and `mbedtls_ct_uint_if` (`28B → 16B`, **`1.36×`**).
  - **Standalone Issue Pack (`LLVM_BUG_REPORTS.md`):** Submission-ready reproducers, Apple Clang 16 ARM64 disassembly, Z3 SMT proofs, and M1 `dudect` metrics for `llvm-project`, `libsodium`, `bitcoin-core/secp256k1`, and `Mbed-TLS`.

```bash
./anc-opt build/crypto.o -o build/crypto.opt.o --neural --manifest proof.json  # Rewrite `.o` (+ optional MLX superopt)
CC=./anc-cc make                                                               # Drop-in Clang wrapper (auto Z3-verified `.o` patching)
python3 eval/upstream_crypto_audit.py && python3 eval/upstream_crypto_audit_v2.py
```

---

## FiniteLoop Studio — In-Browser Z3-Wasm ARM64 Verifier & `.o` Auto-Patcher (`studio/`)

A 100% client-side, zero-backend static web workbench (`Vite + React + TypeScript + z3-solver 4.16 WebAssembly`) configured for 1-command static hosting (`_headers`, `vercel.json`, `coi-serviceworker.js`, `base: './'`) with a pure TypeScript ARM64 Mach-O `.o` parser/rewriter, disassembler, static ISA side-channel highlighter, and live in-browser Z3 SMT equivalence & branch-taint prover:
- **10 Real Compiled Apple Clang 16 Presets (`studio/src/data/presets.json`):** 1-click live Z3-Wasm proofs covering `TweetNaCl ≡ Monocypher`, `TweetNaCl verify32`, `Monocypher::_fe_cswap`, `Apple Clang 16 -O2 → -O3` secret-branch leak (`tbnz w2, #0`), `tiny-AES-c` S-box vs `FEAT_AES`, `AppleMediaServices`, `FEAT_SHA3` `xar.2d`, **`libsodium::crypto_verify_32` (`70×`)**, **`bitcoin-core/secp256k1::scalar_cmov` (`-65.5%`)**, and **`Mbed-TLS::ct_uint_lt` (`2.1×`)**.
- **Live 1-Bit Bug Injection & Editable Hex Words:** Mutate any ARM64 instruction word in the browser and watch Z3-Wasm immediately refute equivalence and synthesize a concrete `SAT` counterexample.
- **Drag-and-Drop Mach-O `.o` Inspector & In-Browser Auto-Patcher (`[2] mach-o .o`):** Drop any local Apple Silicon `.o` file (or load bundled `monocypher_O2.o`, `secp256k1_O2.o`, `tweetnacl_O2.o`, `tinyaes_O2.o`), click **`auto-patch with z3`** to verify and rewrite reloc-free leaves in-place via Z3-Wasm (`monocypher_O2.o`: 4 syms `-324B`; `secp256k1_O2.o`: 3 syms `-156B`; `tweetnacl_O2.o`: 2 syms `-76B`), and download the patched `.opt.o` + SHA-256 `proof.json` manifest — 100% locally in the browser.

```bash
cd studio && npm install && npm run dev   # Opens locally with COOP/COEP headers for Z3-Wasm
```

---

## Offline Apple Silicon CLI (`./anc`) & Hybrid 12+1 Code Mode MCP Server (`./anc-mcp`)

See `AGENTS.md` for full agent integration details (`--json` strict stdout, semantic exit codes `0`/`2`/`1`, zero-LLM `./anc verify`, and warm MCP server usage):

```bash
# 1. Self-describe live Apple Silicon chip/ISA (M1-M5), ABI, and ready MLX adapters
./anc capabilities --json

# 2. Re-prove all 99 shipped macOS & Apple Clang -O2 scalar + NEON wins live on this Mac
./anc verify-mac-wins

# 3. Compile 128-bit x86_64 SSE4.2/AVX -> Apple Silicon NEON offline (Round 7 exp60 + Z3 2^512)
./anc compile-neon --x86-asm "paddd xmm0, xmm1; pxor xmm0, xmm2; ret" \
  --baseline-words "4ea18400 6e221c00 d65f03c0" --n 4 --json

# 4. Compile plain English + verification oracle -> raw ARM64 machine code (Round 6 exp51 + auto CEGIS)
./anc compile-spec "Return the 64-bit unsigned sum of x0 and 16 (modulo 2^64)." \
  --verify-c "uint64_t fn(uint64_t x0) { return x0 + 16; }" --n 4 --json

# 5. Translate C/x86_64 -> raw ARM64 machine code (Round 6 exp52 + auto CEGIS)
./anc compile-x86 --c-code "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 ^ x1) + 7; }" --n 4 --json

# 6. Directly verify, Z3-prove, disassemble, benchmark vs Clang -O2, and emit Mach-O .o (zero LLM cost)
./anc verify "b3681c20 d65f03c0" \
  --verify-c "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 & ~(0xffULL << 24)) | ((x1 & 0xffULL) << 24); }" \
  --emit-obj /tmp/bfi.o --json

# 7. Start warm stdio MCP server (12 typed tools + `anc_run` Seatbelt-sandboxed Python Code Mode)
./anc-mcp
```

### Hybrid 12+1 Code Mode MCP (`./anc-mcp`, `mlx_compiler/mcp_server.py` + `mlx_compiler/code_mode.py`)
- Exposes **12 zero-overhead typed tools** (`anc_capabilities`, `anc_verify`, `anc_verify_mem`, `anc_prove_equiv`, `anc_lift_c`, `anc_audit_ct`, `anc_cryptogate_audit`, `anc_cryptogate_repair`, `anc_opt_obj`, `anc_compile_spec`, `anc_compile_x86`, `anc_compile_with_repair`) backed by a single-slot warm 8-bit MLX cache (`256 MiB` Metal cap) and persistent verifier worker pools.
- Adds **`anc_run(code, timeout_s=30)`** — a zero-bloat Python Code Mode tool running inside a short-lived `python3 -I` child wrapped in macOS **Seatbelt (`/usr/bin/sandbox-exec`)** (`(deny network*)`, `(deny file-write*)`, `(deny process-fork)`) over an inherited Unix `socketpair` RPC, exposing scalar, 128-bit NEON, `mem64` (`anc.verify_mem`), CryptoGate (`anc.cryptogate_audit`/`repair`), and Mach-O rewriting (`anc.opt_obj`) in **1 turn** under strict Mac safety caps (`<= 24` script-wide MLX samples, allowlisted `emit_obj` directories, `<= 16 KB` output).

---

## Saved Local Artifacts & Tests
- `mlx_adapters/`: Native `mlx-lm` adapters — Round 6 (`exp52_r6_x86_to_arm64`, `exp51_r6_spec_to_arm64`) + Round 7 (`exp60_r7_sse_to_neon`, `exp61_r7_cegis_repair`).
- `runs/round7_colab/`: Round 7 `exp60`/`exp61`/`exp62` artifacts and `m1_z3_verified_round7_report.json`.
- `runs/superopt_catalog/`: Hardened catalogs (`apple_clang_superopt_wins.json`, `apple_neon_superopt_wins.json`, `APPLE_CLANG_SUPEROPT_REPORT.md`, `APPLE_NEON_SUPEROPT_REPORT.md`, `LLVM_REPRODUCERS.md`).
- `UPSTREAM_CRYPTO_AUDIT.md`, `LLVM_BUG_REPORTS.md`, `runs/upstream_crypto_audit.json`, & `runs/upstream_crypto_audit_v2.json`: Full reproducible Wave 1 + Wave 2 audits (`tiny-AES-c`, `TweetNaCl`, `Monocypher`, `libsodium`, `bitcoin-core/secp256k1`, `Mbed-TLS v3.6.2`) + standalone LLVM/upstream issue pack.
- `runs/map_elites_archive.json` & `data/map_elites_selfplay.jsonl`: **188 held-out verified ARM64 elites (`176/188` Z3 `2^384`-proved)**.
- CPU-only test suite (zero GPU load, 18 tests covering Z3 `2^384`/`2^512`/`2^640`, symbolic uninit-reg/flag & balanced-SP hardening, `dudect`, CryptoGate, `./anc-opt` / `CC=./anc-cc` on unmodified TweetNaCl & Monocypher, and Hybrid 12+1 `anc_run` Seatbelt sandbox):
  ```bash
  pytest -q tests/test_anc.py
  ```
