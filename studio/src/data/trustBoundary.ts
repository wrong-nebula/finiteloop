/**
 * Canonical Trust-Boundary & Departures Ledger (`studio/src/data/trustBoundary.ts`).
 *
 * Mirrors `verifier/trust_boundary.py` (`anc-trust-boundary-v1`) and `SPEC_LIMITS.md`
 * so browser users and external auditors see exactly what Z3-Wasm proves, what is
 * independently replayable via `bitwuzla`/`cvc5`, and what lies outside the TCB.
 */

export interface TrustBoundaryManifest {
  schema: string;
  version: string;
  referenceDoc: string;
  dualSolverAudit: string;
  hardwareFuzzing: string;
  tcbComponents: string[];
  deterministicBudgets: Record<string, string | number>;
  formallyProved: {
    id: 'scalar' | 'neon' | 'mem64' | 'loop_ind' | 'region' | 'ct_static';
    label: string;
    detail: string;
  }[];
  explicitDepartures: {
    title: string;
    detail: string;
  }[];
}

export const TRUST_BOUNDARY: TrustBoundaryManifest = {
  schema: 'anc-trust-boundary-v1',
  version: '1.0',
  referenceDoc: 'SPEC_LIMITS.md',
  dualSolverAudit: '125/125 (100%) independently confirmed UNSAT by Z3 + Bitwuzla 0.11.0',
  hardwareFuzzing: '114,000+ differential checks vs native Apple Silicon M1 MAP_JIT (0 mismatches)',
  tcbComponents: [
    'studio/src/engine/z3Prover.ts (in-browser ARM64 decoder + Z3-Wasm QF_BV lifter)',
    'verifier/recheck_obj.py (clean-room standalone Mach-O .o re-checker, zero MLX/opt imports)',
    'verifier/arm64_lifter.py, neon_lifter.py, mem_lifter.py (CLI Z3 QF_BV / QF_ABV / QF_BVFP lifters)',
    'Z3 4.16 WebAssembly solver + portable SMT-LIB2 v2.6 export for Bitwuzla / cvc5 / native Z3',
  ],
  deterministicBudgets: {
    browser_z3_timeout_ms: 15000,
    cli_scalar_rlimit: 2500000,
    cli_neon_rlimit: 5000000,
    cli_mem64_rlimit: 8000000,
    mem64_max_steps: 1024,
    mem64_max_paths: 128,
  },
  formallyProved: [
    {
      id: 'scalar',
      label: 'Scalar arm64-u64-reg (2^384)',
      detail:
        'Bit-exact equivalence of x0 over all 2^384 (x0..x5) states; rejects unallocated encodings, FEAT_MTE op1=0b011, SP/WSP misuse, and Darwin platform/callee-saved register clobbers.',
    },
    {
      id: 'neon',
      label: '128-bit NEON arm64-v128-reg (2^512)',
      detail:
        'Bit-exact equivalence of v0 over all 2^512 (v0..v3) 128-bit SIMD states (including FEAT_SHA3 xar.2d, bsl, umaxv, rev64).',
    },
    {
      id: 'mem64',
      label: 'Bounded-memory arm64-mem64-leaf (2^512 – 2^640)',
      detail:
        'Memory-bounds safety (strictly within in_buf[0..63], out_buf[0..63], or balanced stack frame) plus bit-exact equivalence of x0 and all touched output bytes (and in_buf when in_rw=true).',
    },
    {
      id: 'loop_ind',
      label: 'Lockstep Loop Induction (O(1), gcd-grouped + RO x2 table)',
      detail:
        'Proves fixed-trip loops without full unrolling via 3 Z3 obligations (Base prologue, gcd-grouped Inductive Step kB× vs kC×, and Epilogue), including x2 round-constant pointer stride & [0, stride) over-read soundness.',
    },
    {
      id: 'region',
      label: 'Relocation-Safe Straight-Line Regions (x0..x30 + v0..v31 + NZCV)',
      detail:
        'Proves branch-free basic blocks inside larger non-leaf functions bit-exact across all GP registers, SIMD vectors, NZCV flags, and memory bytes (including FEAT_SHA3 eor3/bcax/rax1/xar fusions).',
    },
    {
      id: 'ct_static',
      label: 'Symbolic Constant-Time Path Audit',
      detail:
        'Zero secret-dependent control-flow branches (proved via dual-path feasibility), zero secret-indexed S-box table loads, and zero variable-latency division instructions (udiv/sdiv/fdiv/fsqrt).',
    },
  ],
  explicitDepartures: [
    {
      title: 'Microarchitectural & speculative side channels',
      detail:
        'Apple Silicon DMP (GoFetch), Spectre v1/v2, power/EM, and cache-bank conflicts are NOT modeled by Z3. dudect Welch |t| < 4.5 is empirical silicon evidence only — enable MSR DIT, #1 where hardware DIT is required.',
    },
    {
      title: 'Disjoint-buffer ABI assumption in mem64',
      detail:
        'in_buf (x0) and out_buf (x1) are modeled as disjoint 64B buffers (IN_BASE vs OUT_BASE). Overlapping in_buf == out_buf calls are outside the mem64 proof unless checked separately.',
    },
    {
      title: 'Bounded unrolling & unsupported ISA instructions',
      detail:
        'Loops exceeding step/path caps or unsupported SVE/SME/PAC/MTE/system opcodes fail closed (ERROR / UNSUPPORTED) and are never treated as equivalent.',
    },
    {
      title: 'Mach-O in-place rewriting boundary',
      detail:
        'Only relocation-free leaf functions inside __TEXT,__text whose replacement fits within the original symbol slot (+ NOP padding) are patched; symbols with relocations or external calls are untouched.',
    },
    {
      title: 'Differential vs mechanized ISA semantics',
      detail:
        'ARM64 lifter semantics are validated differentially against native Apple Silicon M1 MAP_JIT (114,000+ checks, 0 mismatches) and 24/24 Node+Z3-Wasm regressions, not formally mechanized against ARM ASL in Lean/Coq.',
    },
  ],
};
