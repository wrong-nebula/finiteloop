# Apple Silicon Neural Compiler — Agent Guide

Offline Apple Silicon neural compiler (`./anc`) that translates `x86_64` leaf functions or plain-English specs directly into raw ARM64 machine code (`u32_words`, zero external assembler), verified live on native Apple Silicon (`MAP_JIT`).

## Quick Agent Entrypoint (`--json` mode)
Always pass `--json` when calling from an LLM/coding agent:
- **Stdout:** single strict JSON object (all progress bars and diagnostics suppressed).
- **Semantic exit codes:** `0` = verified pass, `2` = no candidate passed (retryable — inspect `diagnostics.top_candidates`), `1` = runtime/usage error.

```bash
# 1. Self-describe ABI contract, ready MLX adapters, and CLI commands
./anc capabilities --json

# 2. Compile plain English + unit tests -> verified ARM64 (+ optional Mach-O .o)
./anc compile-spec "Return x0 + 16." \
  --tests-json '[{"inputs":[0,0,0,0,0,0],"expected":16},{"inputs":[42,0,0,0,0,0],"expected":58}]' \
  --n 8 --emit-obj /tmp/add16.o --json

# 3. Translate a C leaf function (or raw --x86-asm) -> verified ARM64 + interleaved M1 bench vs Clang -O2
./anc compile-x86 \
  --c-code "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 ^ x1) + 7; }" \
  --n 8 --emit-obj /tmp/xor7.o --json

# 4. Direct M1 verify / disassemble / benchmark / emit-obj for any raw ARM64 u32_words (zero LLM cost)
./anc verify "ca010008 91001d00 d65f03c0" \
  --verify-c "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 ^ x1) + 7; }" \
  --emit-obj /tmp/xor7.o --json

# 5. Surgical PATCH repair on a failing ARM64 draft (uses stacked `surgical_patch` MLX adapter)
./anc patch-repair --draft-words "91003000 d65f03c0" \
  --c-code "uint64_t fn(uint64_t x0) { return x0 + 16; }" --n 4 --json
```

## Agentic Generate → Diagnose → Patch → Verify Loop
When `compile-spec` or `compile-x86` exits with code `2`:
1. Read `diagnostics.top_candidates[0]` — it contains `u32_words`, `disassembly`, `passed`/`total`, and `first_failure` (`{inputs, expected, actual}`).
2. Either retry with higher `--n` / `--temperature 0.95` (or `--adapter spec_para_to_arm64` for paraphrased English specs), **or** patch the offending ARM64 instruction word directly and validate via `./anc verify "<patched u32_words>" ... --json`.

## ABI Contract (`arm64-u64-reg`)
- Signature: `uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5)`
- Pure register-only leaf function ending in `ret` (`0xd65f03c0`). No stack frame, no memory loads/stores, no external calls or syscalls.
- Encoding: space-separated little-endian 32-bit ARM64 instruction words (`u32_words`).

## macOS Resource Hygiene (Important)
- Single-function CLI calls (`./anc compile-spec`, `./anc compile-x86`, `./anc verify`) are lightweight and cap MLX Metal cache at 256 MB.
- **Never** run large batched Metal GPU sweeps (`batch_size > 4`) locally on an interactive Mac — saturating unified memory/Metal starves CoreAudio and WindowServer. Run multi-hundred-function `Best-of-N` sweeps either on remote Colab GPU or gently with `--batch-size 4` only when requested.

## Warm Agentic MCP Server (`./anc-mcp`, `mlx_compiler/mcp_server.py`)
For OpenCode / Claude Code / MCP-compatible agents, run the warm stdio MCP server (keeps at most 1 fused 8-bit MLX adapter in RAM, caps Metal cache at 256 MiB, reuses a persistent 2-worker `ARM64VerifierPool`, caps per-call `n_samples <= 12` and script-wide `anc_run` MLX samples `<= 24`):
```bash
./anc-mcp
```
Hybrid 12+1 tools:
- **Zero-LLM tools:** `anc_capabilities`, `anc_verify` (supports `prove_equiv=True`), `anc_verify_mem` (`arm64-mem64-leaf` guard-page JIT + Z3 `2^512`), `anc_prove_equiv` (Z3 `2^384`), `anc_lift_c` (ARM64 → SSA C), `anc_audit_ct` (static + live M1 `dudect` Welch's `t`-test), `anc_cryptogate_audit` (3-layer CI gate for C / Mach-O `.o` / raw words), `anc_cryptogate_repair` (leaky → Z3-proved CT repair + `.o` emit), `anc_opt_obj` (in-place Mach-O `.o` binary superoptimizer & CT hardener with optional `neural=True`).
- **Neural compile tools (MLX adapters `exp52` & `exp51`):** `anc_compile_spec`, `anc_compile_x86`, `anc_compile_with_repair`.
- **Code Mode (`anc_run`):** Sandboxed Python runner (`sandbox-exec` Seatbelt: no network, no direct file writes, no fork; parent `socketpair` RPC exposing `anc.verify_batch`, `anc.verify_mem`, `anc.prove_equiv`, `anc.audit_ct`, `anc.cryptogate_audit`, `anc.cryptogate_repair`, `anc.opt_obj`, `anc.lift_c`, `anc.disassemble`, allowlisted `anc.emit_obj`, `anc.compile_spec`, `anc.compile_x86`) for multi-step synthesis, peephole mutation search, Mach-O rewriting, and certification loops in ONE turn.

### Optional Companion Binary Recon (`zword-mcp` alongside `./anc-mcp`)
For whole-binary triage on stripped Mach-O/ELF/PE binaries or Apple `dyld_shared_cache` images, run [`zword-mcp`](https://github.com/sai2fast/zword) alongside `./anc-mcp`:
- **`zword-mcp` (Recon, outside TCB):** Fast function discovery, `callers`/`callees`, `diff_binaries`, string xrefs, and inferred C pseudocode.
- **`./anc-mcp` (Proof & Repair, TCB):** Bit-exact Z3/Bitwuzla equivalence, 2-safety relational CT verification, live M1 `MAP_JIT` + `dudect`, and verified in-place `.o` patching.

> **Port note:** `./anc bridge` defaults to `127.0.0.1:8765`. If you run `zword-mcp` over Streamable HTTP alongside `./anc bridge`, bind `zword-mcp` to a distinct loopback port (e.g., `8767` with a `0600` `--http-token-file`) or use stdio transport:
```bash
# Stdio (recommended per-client; zero port collision)
claude mcp add zword -- /abs/path/to/zword-mcp --store ~/zword/store --import-root ~/zword/samples --tools compact

# Or shared loopback HTTP on port 8767 with persistent token (keeps 8765 free for `./anc bridge`)
zword-mcp --listen 127.0.0.1:8767 --http-token-file ~/zword/http.token --store ~/zword/store --import-root ~/zword/samples --tools compact
```

## Test Suite (CPU-Only, Zero GPU Load)
```bash
# Fast unit/security/CLI subset (~10–20s on Apple Silicon)
pytest -q -m "not slow" tests/test_security_and_hardening.py tests/test_anc.py

# Full tests/test_anc.py including Track 2/3 & Mach-O end-to-end (~1–2 min)
pytest -q tests/test_anc.py

# Entire repository test suite (~10–12 min across all Z3/M1 suites)
pytest -q
```

## Key Modules
- `anc` / `mlx_compiler/anc_cli.py`: Offline MLX Best-of-N compiler & verifier CLI (`--json`, `--tests-json`, `--verify-c`, `--x86-asm`, `--emit-obj`).
- `mlx_compiler/convert_peft_to_mlx.py`: Converts HF PEFT LoRAs -> native `mlx-lm` adapters (`mlx_adapters/`).
- `verifier/arm64_jit_verifier.c` & `verifier/server.py`: Native M1 `MAP_JIT` sandbox + FastAPI RPC (`/verify_batch`, `/verify_interleaved`).
- `eval/m1_interleaved_qd.py`: Paired alternating anti-noise M1 benchmarker + MAP-Elites archive (`runs/map_elites_archive.json`).
- `eval/bench_best_of_n_m1.py`: Local M1 Test-Time Compute (`pass@1 -> pass@8 / pass@16`) benchmark & STaR self-play exporter (`data/map_elites_selfplay.jsonl`).
