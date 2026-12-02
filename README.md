# FiniteLoop

Offline Apple Silicon ARM64 neural compiler, constant-time verifier, Mach-O & Linux AArch64 ELF64 `.o` binary superoptimizer, Apple Silicon ANE `QF_BV` Ozaki verifier, and in-browser Z3-Wasm Studio.

FiniteLoop translates `x86_64` leaf functions and plain-English specifications directly into raw ARM64 machine code (`uint32` instruction words, zero external assembler), verifies them natively on Apple Silicon (`MAP_JIT` + `dudect`), and proves bit-exact equivalence and constant-time safety via Z3 SMT.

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

# Surgically PATCH a failing ARM64 draft against a C or x86_64 reference
./anc patch-repair --draft-words "91003000 d65f03c0" \
  --c-code "uint64_t fn(uint64_t x0) { return x0 + 16; }" --n 4 --json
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
Zero-backend Z3 WebAssembly ARM64 prover, drag-and-drop Mach-O / Linux ELF64 `.o` CT auto-patcher, and interactive ANE Numerics & Ozaki Lab.
```bash
cd studio && npm install && npm run dev
```
Optionally connect the local Apple Silicon bridge (`127.0.0.1:8765`) for live `MAP_JIT` + `dudect` timing checks:
```bash
./anc bridge --port 8765
```

### Agent MCP Server (`./anc-mcp`)
Starts a stdio MCP server exposing 12 typed verification/compilation tools plus a Seatbelt-sandboxed Python Code Mode runner (`anc_run`). See [`AGENTS.md`](AGENTS.md).

---

## Project Layout

| Directory | Purpose |
|---|---|
| `verifier/` | Native Apple Silicon `MAP_JIT` + `dudect` runners (`C`), Z3 SMT ARM64 lifters (`scalar`, `neon`, `mem64`), and Apple Silicon ANE `QF_BV` Ozaki verifier (`ane_numerics_z3.py`). |
| `cryptogate/` | 3-layer constant-time certification engine, leaky-to-CT repair, and CI gate (`cryptogate-cert-v1`). |
| `anc_opt/` | In-place Mach-O & Linux ELF64 `.o` binary parser/rewriter (`./anc-opt`, `./anc-cc`), `csel -> ldr` CT repair, and local Studio bridge server. |
| `mlx_compiler/` | Offline MLX compiler CLI (`./anc`), MCP server (`./anc-mcp`), surgical `PATCH` tooling, and training guards. |
| `studio/` | Client-side Vite + React + TypeScript Z3-Wasm Studio ([`studio/README.md`](studio/README.md)). |
| `colab/` & `autoresearch/` | Remote GPU SFT + Z3-guided GRPO training scripts and experiment harnesses. |
| `tests/` | CPU-only test suite (zero GPU load). |

---

## Tests

```bash
pytest -q tests/test_anc.py tests/test_canaries.py
```

---

## Further Reading

- [`BENCHMARKS.md`](BENCHMARKS.md) — Held-out evaluation results, training rounds, superopt catalogs, and upstream crypto audits.
- [`studio/README.md`](studio/README.md) — FiniteLoop Studio setup and static deployment guide.
- [`AGENTS.md`](AGENTS.md) — Agent CLI (`--json`) and MCP server guide.
- [`LLVM_BUG_REPORTS.md`](LLVM_BUG_REPORTS.md) & [`docs/llvm_reports/`](docs/llvm_reports/README.md) — Standalone C/Rust reproducers (`repro_llvm_csel_ldr.sh`), real-world 10-library crypto audit (`REAL_CRYPTO_AUDIT_2026.md`), and dual-solver Z3 + Bitwuzla `.smt2` certificates.
- [`docs/ane_numerics/M1_H13_HARDWARE_REPORT.md`](docs/ane_numerics/M1_H13_HARDWARE_REPORT.md) — Live Apple M1 (`H13 / t8103`) ANE fixed-point MAC measurements and Z3-verified ML-KEM (`q=3329`) Ozaki benchmark.
