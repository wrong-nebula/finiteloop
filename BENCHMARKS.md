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
  - **`bitcoin-core/secp256k1`**: `scalar_cmov` (`116B → 40B`, `-65.5%`, `1.73×`, `0` spills), `fe_cmov` (`140B → 64B`, `1.58×`), `fe_add` (`76B → 40B`, `1.33×`), `scalar_eq`, `scalar_is_zero`.
  - **`Mbed-TLS/mbedtls` v3.6.2**: `FEAT_DIT` `cmp + csetm` across `ct_uint_lt` (`2.10×`), `ct_uint_eq` (`2.33×`), `ct_bool` (`1.67×`), `ct_uint_if` (`1.36×`).

---

## Round 8 (`exp70`) Surgical `PATCH` Repair & Empirical Ablation (`runs/round8_exp70/exp70_report.json`)

Warm-merged from `exp52` (`Qwen2.5-Coder-0.5B`, LoRA `r=64, alpha=128`) on Colab NVIDIA L4 (`bf16`), verified by Z3 SMT (`2^384` scalar / `2^512` mem64):

| Checkpoint | `val_patch_240` (`pass@1 → pass@8`) | `onpolicy_exp52_333` (`pass@1 → pass@8`) | `upstream_crypto_9` (`pass@8`) | Key Finding |
|---|---:|---:|---:|---|
| **`exp70` Stage 1 Surgical `PATCH` SFT** | **`51.25%` (`123`) → `77.50%` (`186`)** | `0.30%` (`1`) → `0.30%` (`1`) | **`11.11%` (`1/9`)** | Zero-shot Z3-proved `AppleMediaServices` superopt (`PATCH 2 3 / 1a9f3000 / END`); `63` Dark-Memory items (`p8 & !p1`) |
| **`exp70` Stage 2 Untriaged GRPO (75 steps)** | `44.17%` (`106`) → `67.92%` (`163`) | `0.30%` (`1`) → `0.30%` (`1`) | `0.00%` (`0/9`) | Untriaged pool had `frac_reward_zero_std = 0.4–0.8`, collapsing entropy (`0.097 → 0.018`) |

**Takeaways directly applied in Round 8.5 (`exp71`):**
1. Shipped `exp70` Stage 1 SFT as exact stacked rank-96 MLX adapter (`mlx_adapters/exp70_r8_surgical_patch_sft`, `max_err = 2.5e-5`).
2. `exp71` replaces untriaged GRPO with **live on-policy Dark-Memory triage** (`0 < k < 6` Z3 passes), protects `exp52` compilation with **`NullSpaceSFTTrainer`** (`λ = 0.15` across 48 `o_proj`/`down_proj` layers), and adds **4–20 word midblock & full-rewrite `PATCH 0 N`** training data (`data/round8_5_exp71/`, `4,700` zero-leakage rows).

