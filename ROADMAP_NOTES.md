# Apple Neural Compiler — Roadmap & Engineering Notes

## Concrete Transferable Takeaways for `apple-neural-compiler` (from `alesha-pro/llm.asm` / `ZeroApp-2B`)

### 1. Adopt Surgical Indexed `PATCH <idx_start> <idx_end>` in CEGIS Instead of Full-Kernel Regeneration
- `llm.asm`'s strongest empirical signal is the chasm between whole-program generation (`24.7% pass@6`) and localized surgical `PATCH` (`83–100%` at `11.8` tokens).
- ARM64's fixed 32-bit `u32_words` gives us something cleaner than x86-64's `uasm_lookup_line` table: exact O(1) instruction indexing (`idx = (fault_pc - jit_base) >> 2`).
- When CEGIS catches a `PROT_NONE` fault, Z3 counterexample, or `dudect` timing leak, feed a compact `Observation:` naming the exact failing instruction index / basic block + Z3 witness or secret-dependent branch/load site, and train a dedicated repair LoRA to output strict `PATCH <i0> <i1> ... END` edits over numbered ARM64 instructions/words instead of regenerating the full routine.

### 2. Exploit Append-Only Prompt Layouts + MLX Prefix KV-Cache for Sub-100ms CEGIS Loops
- `llm.asm`'s `142.8x` speedup (`13.3s -> 93 ms`) is purely a prompt-layout discipline: immutable context (ISA/ABI rules + reference IR + numbered baseline function) goes first, and the tiny dynamic `Observation:` goes at the very end.
- In `apple-neural-compiler`, keep our MLX `KVCache` warm across CEGIS iterations for a given Mach-O `.o` function by holding the baseline spec + numbered ARM64 listing constant as the prefix and appending only the Z3/`dudect`/`PROT_NONE` diagnostic tail. Avoid mutating early lines of the prompt between retries (or cache per-function prefix snapshots before branching).

### 3. Run Short-Horizon GRPO on Our Unhackable Oracle—and Guard Against Step-90 → Step-120 Collapse
- `llm.asm` demonstrates that for 2B–3B assembly models, pure SFT hits severe exposure bias/repetition failure (`0/32`), while short GRPO interleaved across `generate` and `patch` batches (`train/v2_grpo_train.py`) rapidly fixes structural validity—but over-running GRPO past ~60–90 steps collapses generalization (`24.7% -> 15.1%`).
- Because `./anc` / `CryptoGate` has a dense, unhackable staged reward, GRPO on Qwen2.5-Coder-3B MLX LoRAs should work far better than on QEMU pixels:
  1. Valid ARM64 encoding & Mach-O ABI compliance (`+0.15`)
  2. `MAP_JIT` execution without `PROT_NONE` / alignment / stack-canary fault (`+0.15`)
  3. Randomized concrete test vectors match (`+0.20`)
  4. Z3 SMT bit-exact equivalence (`2^384` / `2^512`) (`+0.50`)
  5. `dudect` constant-time pass (`+0.25`, or hard gate for `CryptoGate`)
  6. Cycle/uop reduction (`./anc-opt`) as continuous shaping reward **only after** Z3 + `dudect` pass.
- Keep KL penalty (`beta >= 0.02–0.04`), track entropy, and checkpoint strictly on a true held-out suite every 15–20 steps so we catch policy collapse early.

---

## Browser WebGPU + Wasm Architecture Notes (from `unkernel` / `https://lo0.web.app`)

### Key Findings on `lo0.web.app` & `unkernel`
- **`lo0.web.app` Stack:** Custom WGSL GGUF engine (`WgslLfmEngine`, `Qwen3.5-0.8B-Q4_0` 507 MB cached in OPFS, `enable subgroups` + `subgroupAdd`) + `fx` Zig coding agent (`fx-term.wasm`, Wasm JSPI) + **`unkernel`** (`pithings/unkernel`: real Linux 7.x compiled to ~10 MB Wasm with Sv48 MMU + `kwemu` Zig `aarch64→Wasm` JIT supporting ARMv8.0-A + AdvSIMD/NEON + AES/PMULL/SHA1/SHA2/SHA512/SHA3/CRC32/LSE).
- **COOP/COEP Recipe:** Serve `Cross-Origin-Opener-Policy: same-origin` + **`Cross-Origin-Embedder-Policy: credentialless`** to enable `SharedArrayBuffer` (needed by `z3-solver` Wasm & `unkernel` SMP) while still allowing cross-origin `fetch()` to Hugging Face / R2.
- **Hard Browser Limits:** `unkernel` requires Wasm JSPI (`Chrome/Edge 137+`, `Firefox 153+`, `Safari 27+`); Wasm32 memory ceiling is ~2–4 GB per instance; **real hardware `dudect` Welch's `t`-test is impossible in-browser** (Spectre timer clamping to ~5 µs + emulated Wasm timing noise ≠ Apple Silicon microarchitecture). Never fake `dudect` in Wasm.

### "ANC Web / CryptoGate Studio" Phased Architecture
1. **MVP — Zero-JSPI, Universal Browser Demo (Safari 26+, Chrome, Firefox, <1.2 GB tab RAM):**
   - Drop a Mach-O `.o` (or pick preloaded crypto/superopt demos) — zero backend required.
   - Pure-TS/Pyodide `anc_opt/macho_rewriter.py` + **`capstone.wasm`** (~1.5 MB, replacing `/usr/bin/objdump` via pluggable `disassemble_fn`) + **Z3 Wasm (`z3-built.wasm`, ~17 MB)** in a dedicated Web Worker (`2^384` / `2^512` proofs in ~60–500 ms).
   - Pre-assembled static `u32_words` template banks (eliminating runtime `/usr/bin/clang` calls) + **WebLLM (`q4f16_1-MLC`)** running our LoRA-fused **`Qwen2.5-Coder-0.5B`** (`exp51`/`exp52`/`exp60`, only **~350–400 MB** in OPFS — smaller than `lo0.web.app`'s 507 MB model!) for Best-of-8 WebGPU synthesis/superopt.
   - Client-side export of **patched Mach-O `.o`** + deterministic **SHA-256 `cryptogate-cert-v1` / `anc-opt-manifest-v1`**.
2. **Phase 2 — Optional `unkernel` "Paste C & Live `aarch64` Sandbox" Toggle (JSPI browsers):**
   - Lazy-load `unkernel.wasm` + tiny Alpine `aarch64` image with `clang` + Linux-ported `arm64_jit_verifier.c` (`mmap(PROT_READ|PROT_WRITE|PROT_EXEC)` + `mprotect(PROT_NONE)` guard pages) for live C→ARM64 compilation & functional test-vector execution on `kwemu`.
3. **Phase 3 — Optional Local Apple Silicon Hardware Bridge (`./anc serve-bridge` on `127.0.0.1:8765`):**
   - Browser auto-detects local bridge (with CORS + session token) to upgrade badges from **`FORMALLY PROVED (Z3 2^512, Browser)`** to **`HARDWARE CERTIFIED (Apple M-series MAP_JIT + dudect |t| <= 4.5 + Z3 2^512)`**.

---

## Upcoming Milestones
- [x] **Upstream Open-Source Crypto Audit (Wave 1 + Wave 2):** Verified `Monocypher`, `TweetNaCl`, `tiny-AES-c`, `jedisct1/libsodium`, `bitcoin-core/secp256k1`, and `Mbed-TLS/mbedtls` v3.6.2 (`12/12` Z3-proved + M1 timed + `dudect |t| <= 1.53`, standalone `LLVM_BUG_REPORTS.md`).
- [x] **FiniteLoop Studio (`studio/`, Phase 1 Static + Phase 2 Local Bridge):** Zero-backend static Z3-Wasm `.o` auto-patcher (`studio/dist/`, `coi-serviceworker.js`, `_headers`, `vercel.json`), optional Brain-vs-Hands local `./anc bridge` (`127.0.0.1:8765`, live `MAP_JIT` + `dudect`), and `mlx_compiler/export_webgpu_onnx.py` `exp52-q4f16` WebGPU ONNX scaffold.
- [x] **Round 8 (`exp70`) Dataset, Surgical `PATCH` Grammar, & Colab GRPO Pipeline:** Built `mlx_compiler/surgical_patch.py`, `data/round8_exp70/` (`3,200` train + `240` val + `333` on-policy `exp52` + `9` upstream crypto CT rows, `80.5%` word reduction), staged Z3 reward oracle (`colab/train_round8_exp70_grpo.py`, `9/9` dry-run pass), and `colab/round8_exp70_surgical_patch_grpo.ipynb` — ready for Colab GPU execution.
- [x] **Round 8 (`exp70`) & Round 8.5 (`exp71`) Colab L4 GPU Runs Completed:** Executed on NVIDIA L4 (`runs/round8_exp70/exp70_report.json`: Stage 1 SFT `val_patch` `pass@1=51.25%` / `pass@8=77.5%`, converted to native MLX adapter `mlx_adapters/exp70_r8_surgical_patch_sft` and verified `ready: true` via `./anc capabilities --json`; `runs/round8_5_exp71/exp71_report.json`: nullspace-constrained GRPO + dark-memory triage avoiding `48.59%` zero-variance steps, `100.0%` valid patch syntax).
- [x] **Append-Only MLX Prefix KV-Cache (`mlx_compiler/kv_prefix_cache.py`) & `ct-diff` CLI/MCP:** Wired O(1)-trim `MLXPrefixKVCache` + fused `BatchGenerator` Best-of-N decode into `generate_candidates`, multi-round `run_surgical_patch_repair`, and `cegis_neon.make_mlx_cegis_proposer` (live M1 benchmark on `exp70`: `2.42x` faster 2-round Best-of-8 `6926ms -> 2860ms`, `3.23x` faster Round 2 `3595ms -> 1114ms`, `81.98%` KV prefix hit rate, `50.8ms` delta prefill); exposed `./anc ct-diff` and `anc_ct_diff_binary` MCP tool (TCB-isolated).
- [x] **Published GitHub Release (`wrong-nebula/finiteloop` `v1.5.0`):** Pushed `main` (`d3213ca`), verified all 3 CI jobs green (Linux ELF64, Studio 48-case Z3-Wasm, macOS Apple Silicon + Bitwuzla), tagged `v1.5.0`, and published https://github.com/wrong-nebula/finiteloop/releases/tag/v1.5.0.
- [ ] **Submit Upstream LLVM / libsodium / secp256k1 Issues & PRs:** Re-verified reproducers staged in `docs/llvm_reports/UPSTREAM_FILING_PACK.md` from `LLVM_BUG_REPORTS.md` (ready for user sign-off & submission).
