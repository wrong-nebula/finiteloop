# FiniteLoop Soundness Boundary & Departures Ledger (`SPEC_LIMITS.md`)

Modeled on the explicit trust-boundary discipline in [`anthropics/formal-math/lattices/docs/departures.md`](https://github.com/anthropics/formal-math/tree/main/lattices): this document states **exactly** what FiniteLoop formally proves, what is checked empirically on Apple Silicon M1, and what lies outside the Trusted Computing Base (TCB).

Machine-readable mirror: `verifier/trust_boundary.py` (`get_assumptions_and_departures()`), embedded automatically in `--json` outputs from `./anc capabilities`, `./anc verify-obj-equiv`, `anc_cryptogate_audit`, and `anc_opt_obj`.

---

## 1. Trusted Computing Base (TCB) vs. Untrusted Synthesis

| Layer | Components | Trusted? | Role |
|---|---|---|---|
| **TCB (Verifier Kernel)** | `verifier/arm64_lifter.py`, `verifier/neon_lifter.py`, `verifier/mem_lifter.py`, `verifier/recheck_obj.py`, `verifier/smt_cert.py`, Z3 (+ optional `bitwuzla` / `cvc5`) | **Yes** | Instruction decoding, bitvector SMT lifting, deterministic `rlimit` budgets, clean-room Mach-O `.o` symbol/relocation extraction, and SMT-LIB2 certificate replay. |
| **Untrusted Synthesis** | MLX adapters (`mlx_adapters/`), neural CLI (`anc_cli.py`), peephole/superopt search (`anc_opt/optimizer.py`), Mach-O patcher (`anc_opt/macho_rewriter.py`), CT repair (`cryptogate/repair.py`) | **No** | Generates candidate ARM64 sequences or patched `.o` files. Every winning transformation must be re-verified by the TCB from scratch. |

Clean-room verification (`./anc verify-obj-equiv orig.o opt.o`) executes `verifier/recheck_obj.py` in a **fresh isolated subprocess** that never imports `anc_opt/optimizer.py`, `cryptogate/repair.py`, or any MLX module.

---

## 2. What Is Formally Proved

1. **Scalar Pure-Register Leaf Equivalence (`arm64-u64-reg`, `verifier/arm64_lifter.py`):**
   - Proves `base(x0..x5) == cand(x0..x5)` across all $2^{384}$ 64-bit input states (or `(x0, x1)` for 128-bit pair returns) with deterministic Z3 `rlimit = 20,000,000`.
   - Rejects (fail-closed): `SP`/`WSP` reads or writes (`rn == 31` in `addsub_imm`/`addsub_ext`, non-flag `rd == 31` in `addsub_imm`/`addsub_ext`/`logic_imm`), unallocated `op1 == 0b011` FEAT_MTE encodings, and any write to Darwin platform/callee-saved/FP/LR registers (`x18..x30`).
2. **128-Bit NEON AdvSIMD / HFA4 Equivalence (`verifier/neon_lifter.py`):**
   - Proves `base(v0..v3) == cand(v0..v3)` across all $2^{512}$ vector states with deterministic Z3 `rlimit = 50,000,000`.
3. **Bounded-Memory & Bounded-Loop Equivalence + Safety (`arm64-mem64-leaf`, `verifier/mem_lifter.py`):**
   - Proves (a) **memory bounds safety** — every load/store remains strictly inside `in_buf[0..63]`, `out_buf[0..63]`, or the bounded local stack frame — and (b) **bit-exact equivalence** of `x0` and all 64 `out_buf` bytes (plus `in_buf` when `in_rw=True`) across all $2^{512}$ buffer states with deterministic Z3 `rlimit = 100,000,000`.
4. **Static Architectural Constant-Time (`ct_static`):**
   - Proves zero secret-dependent control-flow branches, zero secret-dependent load/store addresses, and zero variable-latency hardware divisions (`udiv`, `sdiv`, `fdiv`, `fsqrt`).

---

## 3. Explicit Departures & Out-of-Scope Threats

1. **Microarchitectural & Speculative Side Channels:**
   - Z3 models architectural ISA semantics only. Apple Silicon microarchitectural effects — including the Data Memory-Dependent Prefetcher (DMP / GoFetch), Spectre v1/v2 speculative execution, power/EM leakage, and cache-bank contention — are **out of scope** for formal Z3 proof.
   - Live M1 `dudect` Welch's $|t| < 4.5$ provides empirical timing evidence only, not a mathematical proof of microarchitectural constant-time. Use `MSR DIT, #1` where hardware Data Independent Timing is required.
2. **Pointer Aliasing in `arm64-mem64-leaf`:**
   - `in_buf` (`x0`) and `out_buf` (`x1`) are modeled as disjoint 64-byte buffers (`IN_BASE` vs `OUT_BASE`). Callers passing aliased/overlapping pointers violate the `mem64` proof assumption unless explicitly checked.
3. **Bounded Loop Unrolling (`max_steps = 1024`, `max_paths = 128`):**
   - Loops or control-flow graphs exceeding these limits fail closed (`bounded_unroll_truncated`); they are never assumed equivalent.
4. **IEEE-754 NaN Payload Canonicalization (NEON FP lanes):**
   - In floating-point NEON proofs (`QF_BVFP`), non-NaN lanes are encoded via standard SMT-LIB2 v2.6 `((_ to_fp eb sb) r) = fp` witness axioms (portable across Z3, Bitwuzla, and cvc5), while NaN lanes canonicalize to ARM64 quiet NaN (`0x7fc00000` / `0x7ff8000000000000`); silicon NaN payload bit-identity is not guaranteed when inputs contain signaling or non-canonical NaNs.
5. **Mach-O In-Place Rewriting Scope:**
   - Only relocation-free leaf functions in `__TEXT,__text` whose verified replacement fits within the original symbol's allocated byte slot are rewritten in-place. Functions with Mach-O relocations, external `bl` calls, or unsupported instructions fail closed and are left untouched.
6. **Hardware Lifter Fidelity:**
   - Lifter semantics (`arm64_lifter.py`, `neon_lifter.py`, `mem_lifter.py`, `studio/src/engine/z3Prover.ts`) are validated by a 114,000-execution differential consistency suite against native Apple Silicon M1 (`MAP_JIT`, `eval/fuzz_lifter_soundness.py`) rather than formally derived from ARM ASL in Lean 4 / Coq.
7. **Single-Solver vs. Dual-Solver Replay:**
   - By default, UNSAT proofs are checked by Z3. Passing `--emit-smt2 <dir>` (or clicking `export .smt2` in Studio) exports portable SMT-LIB2 v2.6 (`QF_BV`/`QF_ABV`/`QF_BVFP`) certificates with SHA-256 digests; passing `--strict-cert` requires an independent second solver (`bitwuzla` or `cvc5`) to confirm `unsat` (`125/125` CLI catalog & crypto object proofs + `9/9` Studio browser presets confirmed by `bitwuzla 0.11.0`).
