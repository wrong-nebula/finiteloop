# FiniteLoop (`v1.5.0`)

Offline Apple Silicon ARM64 neural compiler, constant-time verifier & regression hunter, Mach-O & Linux AArch64 ELF64 `.o` binary superoptimizer, IEEE-754 scientific correctness verifier (`sci-audit`), Apple Silicon ANE `QF_BV` Ozaki verifier, and in-browser Z3-Wasm Studio.

FiniteLoop translates `x86_64` leaf functions and plain-English specifications directly into raw ARM64 machine code (`uint32` instruction words, zero external assembler), repairs failing drafts via append-only MLX prefix KV-cached surgical `PATCH` CEGIS (`2.42×` faster 2-round Best-of-8 on M1), verifies them natively on Apple Silicon (`MAP_JIT` + `dudect`), and proves bit-exact equivalence, IEEE-754 invariants, and constant-time safety via Z3 SMT + Bitwuzla.

---

## Quickstart

### CLI (`./anc`)
```bash
# Inspect hardware capabilities, ABI, and installed MLX adapters
./anc capabilities --json

# Verify, Z3-prove, disassemble, benchmark vs Clang -O2, and emit Mach-O .o (zero LLM cost)
./anc verify "ca010008 91001d00 d65f03c0" \
  --verify-c "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 ^ x1) + 7; }" \
  --emit-obj /tmp/xor7.o --json

# Compile plain English or C/x86_64 directly to verified ARM64 machine code
./anc compile-spec "Return x0 + 16." \
  --verify-c "uint64_t fn(uint64_t x0) { return x0 + 16; }" --n 4 --json
./anc compile-x86 \
  --c-code "uint64_t fn(uint64_t x0, uint64_t x1) { return (x0 ^ x1) + 7; }" --n 4 --json

# Surgically PATCH a failing ARM64 draft against a C or x86_64 reference (with MLX prefix KV-cache)
./anc patch-repair --draft-words "91003000 d65f03c0" \
  --c-code "uint64_t fn(uint64_t x0) { return x0 + 16; }" --n 4 --max-rounds 2 --json
```

### IEEE-754 Scientific Correctness Auditing (`./anc sci-audit`)
TCB-isolated ARM64 scalar/vector IEEE-754 CFG verifier (`verifier/sci_fp_z3.py`) with Bitwuzla dual-solver replay and live Apple Silicon witness confirmation:
```bash
# Synthesize bit-exact IEEE-754 counterexamples (`nan_propagates`, `symmetric_2`, `finite_on_bounded`, `unit_interval`, `no_nan_to_zero_int`)
./anc sci-audit check-spec \
  --c-code "double my_min(double a, double b) { return a < b ? a : b; }" \
  --n-fp-args 2 --spec nan_propagates --json

# Catch `-O2 -fno-fast-math` vs `-O3 -ffast-math` / FMA contraction divergences on ARM64
./anc sci-audit diff-c \
  --c-code "float fma_test(float a, float b, float c) { return a * b + c; }" \
  --n-fp-args 3 --fp-width 32 --ret-type f32 \
  --ref-flags="-O2 -ffp-contract=off" --tgt-flags="-O2 -ffp-contract=fast" --json
```

### Build-to-Build Constant-Time Regression Diff (`./anc ct-diff` & `ct_hunter`)
Compares two ARM64 builds of your software using optional non-TCB `zword diff` matching (`tcb: false`) paired with FiniteLoop's Capstone CT detectors and Z3 2-safety relational proofs:
```bash
# CI gate: exit 2 if any newly introduced CT branch / csel-load / table-load / variable-div regression is detected
./anc ct-diff --target mylib-v1-vs-v2 \
  --old build-v1/libcrypto.dylib --new build-v2/libcrypto.dylib \
  --zword --fail-on-regression
```

### Mach-O & Linux ELF64 `.o` Superoptimizer & Constant-Time Gate (`./anc-opt`, `./anc-cc`)
```bash
# Audit a compiled Mach-O or Linux AArch64 ELF64 .o for CT violations (exit 0 = PASS, 2 = FAIL)
./anc cryptogate audit --obj build/crypto.o --abi mem64 --json

# Rewrite verified leaf functions & auto-repair csel->ldr / tbz CT leaks in-place
./anc-opt build/crypto.o -o build/crypto.opt.o --manifest proof.json

# Clean-room standalone re-verification (isolated subprocess, optional Bitwuzla replay)
./anc verify-obj-equiv build/crypto.o build/crypto.opt.o --require-ct

# Or drop into any C build as a Clang wrapper
CC=./anc-cc make
```

### Apple Silicon ANE Numerics & Ozaki Exactness Verifier (`./anc ane-check`)
```bash
# Formally prove ML-KEM (k=256, q=3329) tiled 4-bit Ozaki exactness on Apple M1/M2 ANE (Z3 + Bitwuzla)
./anc ane-check --preset mlkem-tiled --replay-bitwuzla

# Run live Apple Silicon M1/M2 ANE signature probes + 2.48x-CPU verified ML-KEM matmul benchmark (macOS)
python3 scripts/probe_ane_numerics.py --bench-iters 15
```

### Browser Studio (`studio/`)
Zero-backend Z3 WebAssembly ARM64 prover, drag-and-drop Mach-O / Linux ELF64 `.o` CT auto-patcher, interactive ANE Numerics & Ozaki Lab, and **Sci-Audit IEEE-754 Lab**.
```bash
cd studio && npm install && npm run dev
```
Optionally connect the local Apple Silicon bridge (`127.0.0.1:8765`) for live `MAP_JIT` + `dudect` timing checks and C-level `sci-audit` verification:
```bash
./anc bridge --port 8765
```

### Agent MCP Server (`./anc-mcp`)
Starts a stdio MCP server exposing 15 typed verification/compilation/auditing tools (`anc_sci_audit`, `anc_ct_diff_binary`, `anc_cryptogate_*`, `anc_verify*`, `anc_prove_equiv`, `anc_compile_*`) plus a Seatbelt-sandboxed Python Code Mode runner (`anc_run`). See [`AGENTS.md`](AGENTS.md).

---

## Project Layout

| Directory | Purpose |
|---|---|
| `verifier/` | Native Apple Silicon `MAP_JIT` + `dudect` runners (`C`), Z3 SMT ARM64 lifters (`scalar`, `neon`, `mem64`), IEEE-754 `sci_fp_z3.py`, and Apple Silicon ANE `QF_BV` Ozaki verifier (`ane_numerics_z3.py`). |
| `cryptogate/` | 3-layer constant-time certification engine, leaky-to-CT repair, and CI gate (`cryptogate-cert-v1`). |
| `ct_hunter/` | Multi-compiler constant-time regression scanner (`scan-objs`, `scan-binary`, `diff-binary` / `./anc ct-diff`) with optional non-TCB Zword enrichment (`zword_bridge.py`). |
| `anc_opt/` | In-place Mach-O & Linux ELF64 `.o` binary parser/rewriter (`./anc-opt`, `./anc-cc`), `csel -> ldr` CT repair, and local Studio bridge server. |
| `mlx_compiler/` | Offline MLX compiler CLI (`./anc`), MCP server (`./anc-mcp`), surgical `PATCH` tooling, append-only MLX prefix KV-cache (`kv_prefix_cache.py`), and Rex OSC 7501 status reporting. |
| `studio/` | Client-side Vite + React + TypeScript Z3-Wasm Studio ([`studio/README.md`](studio/README.md)). |
| `colab/` & `autoresearch/` | Remote GPU SFT + Z3-guided GRPO training scripts (`exp70`, `exp71`, `exp80`) and experiment harnesses. |
| `tests/` | Fast CPU/verifier test suite (`test_anc.py`, `test_sci_fp_z3.py`, `test_ct_hunter_zword.py`, `test_kv_prefix_cache.py`, `test_canaries.py`, etc.). |

---

## Tests

```bash
pytest -q -m "not slow" tests/test_security_and_hardening.py tests/test_csel_load_repair.py tests/test_ane_numerics_z3.py tests/test_sci_fp_z3.py tests/test_ct_hunter_zword.py tests/test_kv_prefix_cache.py tests/test_anc.py
```

---

## Further Reading

- [`BENCHMARKS.md`](BENCHMARKS.md) — Held-out evaluation results, training rounds, superopt catalogs, and upstream crypto audits.
- [`studio/README.md`](studio/README.md) — FiniteLoop Studio setup and static deployment guide.
- [`AGENTS.md`](AGENTS.md) — Agent CLI (`--json`), MCP server, and optional Zword MCP companion guide.
- [`docs/sci_reports/`](docs/sci_reports/) — Verified IEEE-754 scientific correctness audit reports (`sci-audit`).
- [`LLVM_BUG_REPORTS.md`](LLVM_BUG_REPORTS.md) & [`docs/llvm_reports/`](docs/llvm_reports/README.md) — Standalone C/Rust reproducers (`repro_llvm_csel_ldr.sh`), upstream filing pack, real-world 10-library crypto audit (`REAL_CRYPTO_AUDIT_2026.md`), and dual-solver Z3 + Bitwuzla `.smt2` certificates.
- [`docs/ane_numerics/M1_H13_HARDWARE_REPORT.md`](docs/ane_numerics/M1_H13_HARDWARE_REPORT.md) — Live Apple M1 (`H13 / t8103`) ANE fixed-point MAC measurements and Z3-verified ML-KEM (`q=3329`) Ozaki benchmark.
