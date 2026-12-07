"""Explicit Soundness Boundary & Departures Ledger (`verifier/trust_boundary.py`).

Modeled on Palomar / `anthropics/formal-math/lattices/docs/departures.md`:
every machine-readable verification report (`anc capabilities --json`,
`anc verify-obj-equiv --json`, `anc_cryptogate_audit`, `anc_opt_obj`) embeds
this canonical manifest so auditors know *exactly* what is formally proved,
what is tested empirically on silicon, and what lies outside the trust boundary.
"""

from __future__ import annotations

from typing import Any

from verifier.arm64_lifter import DEFAULT_Z3_RLIMIT
from verifier.mem_lifter import DEFAULT_MEM64_Z3_RLIMIT
from verifier.neon_lifter import DEFAULT_NEON_Z3_RLIMIT

TRUST_BOUNDARY_VERSION = "1.0"


def get_assumptions_and_departures() -> dict[str, Any]:
    """Return the canonical structured trust-boundary and departures ledger."""
    return {
        "schema": "anc-trust-boundary-v1",
        "version": TRUST_BOUNDARY_VERSION,
        "reference_doc": "SPEC_LIMITS.md",
        "tcb_components": [
            "verifier/arm64_lifter.py (scalar ARM64 decoder + Z3 QF_BV lifter)",
            "verifier/neon_lifter.py (128-bit AdvSIMD/FP Z3 QF_BV/QF_FPBV lifter)",
            "verifier/mem_lifter.py (bounded-memory/loop Z3 QF_BV/QF_ABV lifter)",
            "verifier/recheck_obj.py (clean-room standalone Mach-O .o re-checker)",
            "verifier/sci_fp_z3.py (scalar/vector IEEE-754 QF_BVFP scientific correctness verifier & SAT witness synthesizer)",
            "verifier/smt_cert.py (portable SMT-LIB2 certificate exporter & external solver replay)",
            "Z3 SMT solver (plus optional independent secondary solver: bitwuzla / cvc5)",
        ],
        "deterministic_budgets": {
            "scalar_z3_rlimit": DEFAULT_Z3_RLIMIT,
            "neon_z3_rlimit": DEFAULT_NEON_Z3_RLIMIT,
            "mem64_z3_rlimit": DEFAULT_MEM64_Z3_RLIMIT,
            "mem64_max_steps": 1024,
            "mem64_max_paths": 128,
        },
        "what_is_formally_proved": [
            "Scalar `arm64-u64-reg`: bit-exact functional equivalence of `x0` (or `x0,x1` for u128 pairs) over all 2^384 `(x0..x5)` inputs, rejecting SP/WSP accesses, FEAT_MTE op1=0b011 encodings, and writes to Darwin platform/callee-saved/FP/LR registers (`x18..x30`).",
            "NEON `arm64-v128-reg` / `arm64-hfa4`: bit-exact equivalence over all 2^512 `(v0..v3)` inputs (with IEEE-754 qNaN payload canonicalization only where explicitly documented for FP lanes).",
            "Bounded-memory `arm64-mem64-leaf`: memory-bounds safety, AAPCS64/Darwin callee-saved (`x18..x30`, `d8..d15`) and stack-pointer preservation, AND bit-exact equivalence of `x0` and memory over all 2^512 buffer states (`recheck_obj.py` defaults to `alias_mode=partitions` covering exact aliasing `x0==x1` and disjoint layouts; `--alias-mode any` covers arbitrary partial byte-shifted overlaps; `--alias-mode disjoint` opts into restrict/disjoint-buffer ABI).",
            "Static architectural constant-time (`ct_static`): zero secret-dependent control-flow branches, zero secret-dependent load/store addresses, and zero variable-latency hardware division (`udiv`/`sdiv`/`fdiv`/`fsqrt`).",
        ],
        "explicit_departures_and_out_of_scope": [
            "Microarchitectural & speculative side channels: Apple Silicon Data Memory-Dependent Prefetcher (DMP / GoFetch), Spectre v1/v2, power/EM, and cache-bank conflicts are NOT modeled by Z3; `dudect` Welch's |t| < 4.5 provides empirical timing evidence only and is not a formal microarchitectural proof (use `MSR DIT, #1` where hardware DIT is required).",
            "Buffer aliasing in `mem64`: `in_buf` (`x0`) and `out_buf` (`x1`) are modeled as disjoint 64-byte regions (`IN_BASE` vs `OUT_BASE`). Callers passing overlapping `in_buf == out_buf` pointers are outside the `mem64` proof assumption unless explicitly checked.",
            "Bounded unrolling in `mem64`: loops exceeding `max_steps=1024` or `max_paths=128` return `bounded_unroll_truncated` (fail-closed, never assumed equivalent).",
            "Mach-O object rewriting scope: only relocation-free leaf functions inside `__TEXT,__text` whose replacement fits within the original symbol's allocated byte slot (or safe NOP padding) are eligible for in-place patching; symbols with Mach-O relocations or external calls are skipped fail-closed.",
            "Instruction subset: unsupported ARM64/SVE/SME/PAC/MTE/system instructions fail closed (`unsupported_insn` / `unsupported_mem64`).",
            "Hardware lifter fidelity: Z3 lifter semantics are validated differentially against native Apple Silicon M1 (`MAP_JIT`) via `eval/fuzz_lifter_soundness.py` (110k+ checks, 0 mismatches), not formally mechanized against ARM ASL in Lean/Coq.",
        ],
    }
