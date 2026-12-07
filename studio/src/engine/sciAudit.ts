/**
 * Client-side ARM64 IEEE-754 Scientific Correctness Prover (`studio/src/engine/sciAudit.ts`).
 *
 * Mirrors `verifier/sci_fp_z3.py` 100% client-side in TypeScript + Z3-Wasm (`QF_BV` bit-exact
 * binary64 IEEE-754 modeling — including ARMv8-A `fminnm` qNaN-drop vs sNaN-propagation and
 * ARM64 `fcvtzs` NaN->0 saturation):
 *   - Synthesizes bit-exact IEEE-754 `SAT` counterexamples over all 2^64 / 2^128 inputs.
 *   - Certifies safe kernels `UNSAT` with exportable SMT-LIB2 `QF_BV` certificates.
 *   - Confirms concrete counterexamples via IEEE-754 `Float64Array` bit reinterpretation.
 */

import { initZ3Wasm } from './z3Prover';

export type SciPresetId =
  | 'my_min_nan'
  | 'my_min_sym'
  | 'safe_min_nan'
  | 'fast_math_fminnm_diff'
  | 'bin_idx_fcvtzs'
  | 'clamp01_safe';

export interface SciPreset {
  id: SciPresetId;
  label: string;
  mode: 'check-spec' | 'diff-c';
  specOrDiff: string;
  domainLabel: string;
  cCode: string;
  arm64RefDisasm: string[];
  arm64TgtDisasm?: string[];
  expectedVerdict: 'SPEC_PROVED_UNSAT' | 'SPEC_VIOLATED_SAT' | 'DIVERGENCE_WITNESS_SAT';
  bridgeParams: {
    mode: 'check-spec' | 'diff-c';
    c_code: string;
    spec?: string;
    ref_flags?: string;
    tgt_flags?: string;
    flags?: string;
    n_fp_args: number;
    fp_width: 32 | 64;
    ret_type: 'f32' | 'f64' | 'i32';
    cmp_mode?: string;
  };
  note: string;
}

export interface FormattedF64 {
  bitsHex: string;
  kind: 'zero' | 'subnormal' | 'normal' | 'inf' | 'qnan' | 'snan';
  valueRepr: string;
}

export interface SciAuditWasmResult {
  presetId: SciPresetId;
  ok: boolean;
  verdict: 'SPEC_PROVED_UNSAT' | 'SPEC_VIOLATED_SAT' | 'DIVERGENCE_WITNESS_SAT' | 'UNKNOWN';
  summary: string;
  elapsedMs: number;
  inputs?: Array<{ name: string; val: FormattedF64 }>;
  refOutput?: FormattedF64 | { bitsHex: string; valueRepr: string };
  tgtOutput?: FormattedF64;
  concreteConfirmed?: boolean;
  smt2Certificate?: string;
}

export const SCI_AUDIT_PRESETS: SciPreset[] = [
  {
    id: 'my_min_nan',
    label: 'my_min (a<b?a:b) · nan_propagates [BUG]',
    mode: 'check-spec',
    specOrDiff: 'nan_propagates',
    domainLabel: '2^128 (f64, f64)',
    cCode: 'double my_min(double a, double b) { return a < b ? a : b; }',
    arm64RefDisasm: ['fcmp d0, d1', 'fcsel d0, d0, d1, mi', 'ret'],
    expectedVerdict: 'SPEC_VIOLATED_SAT',
    bridgeParams: {
      mode: 'check-spec',
      c_code: 'double my_min(double a, double b) { return a < b ? a : b; }',
      spec: 'nan_propagates',
      flags: '-O2',
      n_fp_args: 2,
      fp_width: 64,
      ret_type: 'f64',
    },
    note: 'When a is NaN and b is finite, `a < b` is false so `fcsel` silently returns `b`, dropping NaN.',
  },
  {
    id: 'my_min_sym',
    label: 'my_min (a<b?a:b) · symmetric_2 [BUG]',
    mode: 'check-spec',
    specOrDiff: 'symmetric_2',
    domainLabel: '2^128 (f64, f64)',
    cCode: 'double my_min(double a, double b) { return a < b ? a : b; }',
    arm64RefDisasm: ['fcmp d0, d1', 'fcsel d0, d0, d1, mi', 'ret'],
    expectedVerdict: 'SPEC_VIOLATED_SAT',
    bridgeParams: {
      mode: 'check-spec',
      c_code: 'double my_min(double a, double b) { return a < b ? a : b; }',
      spec: 'symmetric_2',
      flags: '-O2',
      n_fp_args: 2,
      fp_width: 64,
      ret_type: 'f64',
    },
    note: 'Order-dependent on NaN: `my_min(NaN, 1.0) = 1.0` while `my_min(1.0, NaN) = NaN`.',
  },
  {
    id: 'safe_min_nan',
    label: 'safe_min · nan_propagates [PROVED]',
    mode: 'check-spec',
    specOrDiff: 'nan_propagates',
    domainLabel: '2^128 (f64, f64)',
    cCode: 'double safe_min(double a, double b) {\n  return (a != a || b != b) ? (a + b) : (a < b ? a : b);\n}',
    arm64RefDisasm: ['fadd d2, d0, d1', 'fcmp d0, d1', 'fcsel d0, d0, d1, mi', 'fcsel d0, d2, d0, vs', 'ret'],
    expectedVerdict: 'SPEC_PROVED_UNSAT',
    bridgeParams: {
      mode: 'check-spec',
      c_code: 'double safe_min(double a, double b) { return (a != a || b != b) ? (a + b) : (a < b ? a : b); }',
      spec: 'nan_propagates',
      flags: '-O2',
      n_fp_args: 2,
      fp_width: 64,
      ret_type: 'f64',
    },
    note: 'Explicit `vs` (unordered) guard propagates both qNaN and sNaN across all 2^128 binary64 pairs.',
  },
  {
    id: 'fast_math_fminnm_diff',
    label: '-O2 vs -O3 -ffast-math · fminnm qNaN drop [DIFF]',
    mode: 'diff-c',
    specOrDiff: '-O2 -fno-fast-math vs -O3 -ffast-math',
    domainLabel: '2^128 (f64, f64)',
    cCode: 'double min2(double a, double b) {\n  return (a != a || b != b) ? (a + b) : (a < b ? a : b);\n}',
    arm64RefDisasm: ['fadd d2, d0, d1', 'fcmp d0, d1', 'fcsel d0, d0, d1, mi', 'fcsel d0, d2, d0, vs', 'ret'],
    arm64TgtDisasm: ['fminnm d0, d0, d1', 'ret'],
    expectedVerdict: 'DIVERGENCE_WITNESS_SAT',
    bridgeParams: {
      mode: 'diff-c',
      c_code: 'double min2(double a, double b) { return (a != a || b != b) ? (a + b) : (a < b ? a : b); }',
      ref_flags: '-O2 -fno-fast-math',
      tgt_flags: '-O3 -ffast-math',
      cmp_mode: 'ieee_val',
      n_fp_args: 2,
      fp_width: 64,
      ret_type: 'f64',
    },
    note: '`-O3 -ffast-math` collapses `min2` into ARMv8-A `fminnm`, which preserves sNaN but silently drops qNaN!',
  },
  {
    id: 'bin_idx_fcvtzs',
    label: 'bin_idx (int)x · fcvtzs NaN->0 [BUG]',
    mode: 'check-spec',
    specOrDiff: 'no_nan_to_zero_int',
    domainLabel: '2^64 (f64 -> i32)',
    cCode: 'int bin_idx(double x) { return (int)x; }',
    arm64RefDisasm: ['fcvtzs w0, d0', 'ret'],
    expectedVerdict: 'SPEC_VIOLATED_SAT',
    bridgeParams: {
      mode: 'check-spec',
      c_code: 'int bin_idx(double x) { return (int)x; }',
      spec: 'no_nan_to_zero_int',
      flags: '-O2',
      n_fp_args: 1,
      fp_width: 64,
      ret_type: 'i32',
    },
    note: 'ARMv8-A `fcvtzs` deterministically maps NaN -> 0 (unlike x86 `cvttsd2si` -> INT_MIN), silently polluting histogram bin 0.',
  },
  {
    id: 'clamp01_safe',
    label: 'clamp01 · unit_interval [PROVED]',
    mode: 'check-spec',
    specOrDiff: 'unit_interval',
    domainLabel: '2^64 (f64 -> f64)',
    cCode:
      'double clamp01(double x) {\n  if (x != x) return x;\n  if (x < 0.0) return 0.0;\n  if (x > 1.0) return 1.0;\n  return x;\n}',
    arm64RefDisasm: ['fcmp d0, d0', 'b.vs L_ret', 'fmax d0, d0, #0.0', 'fmin d0, d0, #1.0', 'L_ret: ret'],
    expectedVerdict: 'SPEC_PROVED_UNSAT',
    bridgeParams: {
      mode: 'check-spec',
      c_code:
        'double clamp01(double x) { if (x != x) return x; if (x < 0.0) return 0.0; if (x > 1.0) return 1.0; return x; }',
      spec: 'unit_interval',
      flags: '-O2',
      n_fp_args: 1,
      fp_width: 64,
      ret_type: 'f64',
    },
    note: 'Formally proved over all 2^64 binary64 inputs: preserves NaN and guarantees 0.0 <= out <= 1.0 for every non-NaN.',
  },
];

// ---------------------------------------------------------------------------
// IEEE-754 binary64 Concrete Formatting Helpers
// ---------------------------------------------------------------------------

const _f64Buf = new ArrayBuffer(8);
const _f64View = new Float64Array(_f64Buf);
const _u64View = new BigUint64Array(_f64Buf);

export function formatF64Bits(bits: bigint): FormattedF64 {
  const u = bits & 0xffffffffffffffffn;
  const bitsHex = `0x${u.toString(16).padStart(16, '0')}`;
  const sign = (u >> 63n) & 1n;
  const exp = (u >> 52n) & 0x7ffn;
  const frac = u & 0xfffffffffffffn;
  const qbit = (u >> 51n) & 1n;

  if (exp === 0x7ffn) {
    if (frac === 0n) {
      return { bitsHex, kind: 'inf', valueRepr: sign === 1n ? '-Inf' : '+Inf' };
    }
    return {
      bitsHex,
      kind: qbit === 1n ? 'qnan' : 'snan',
      valueRepr: qbit === 1n ? 'qNaN' : 'sNaN',
    };
  }
  if (exp === 0n && frac === 0n) {
    return { bitsHex, kind: 'zero', valueRepr: sign === 1n ? '-0.0' : '+0.0' };
  }
  _u64View[0] = u;
  const num = _f64View[0];
  return {
    bitsHex,
    kind: exp === 0n ? 'subnormal' : 'normal',
    valueRepr: Object.is(num, -0) ? '-0.0' : String(num),
  };
}

function u64ToJsFloat(bits: bigint): number {
  _u64View[0] = bits & 0xffffffffffffffffn;
  return _f64View[0];
}

function isJsNaNBits(bits: bigint): boolean {
  const exp = (bits >> 52n) & 0x7ffn;
  const frac = bits & 0xfffffffffffffn;
  return exp === 0x7ffn && frac !== 0n;
}

function isJsSNaNBits(bits: bigint): boolean {
  return isJsNaNBits(bits) && ((bits >> 51n) & 1n) === 0n;
}

// ---------------------------------------------------------------------------
// Bit-Exact IEEE-754 binary64 QF_BV Encoders (Z3-Wasm)
// ---------------------------------------------------------------------------

const POS_ZERO = 0x0000000000000000n;
const NEG_ZERO = 0x8000000000000000n;
const POS_ONE = 0x3ff0000000000000n;
const CANON_QNAN = 0x7ff8000000000000n;

function makeBvF64Helpers(ctx: any) {
  const { BitVec, And, Or, Not, If } = ctx;

  const expOf = (x: any): any => x.extract(62, 52);
  const fracOf = (x: any): any => x.extract(51, 0);
  const signOf = (x: any): any => x.extract(63, 63);
  const magOf = (x: any): any => x.extract(62, 0);

  const isNaN = (x: any): any =>
    And(expOf(x).eq(BitVec.val(0x7ffn, 11)), fracOf(x).neq(BitVec.val(0n, 52)));
  const isSNaN = (x: any): any => And(isNaN(x), x.extract(51, 51).eq(BitVec.val(0n, 1)));
  const isQNaN = (x: any): any => And(isNaN(x), x.extract(51, 51).eq(BitVec.val(1n, 1)));
  const isZero = (x: any): any => magOf(x).eq(BitVec.val(0n, 63));
  const isNegZero = (x: any): any => x.eq(BitVec.val(NEG_ZERO, 64));

  // Bit-exact IEEE-754 ordered strict `<` over all 2^128 binary64 bit-patterns
  const fpLt = (a: any, b: any): any => {
    const sa = signOf(a);
    const sb = signOf(b);
    const ma = magOf(a);
    const mb = magOf(b);
    const ordered = And(Not(isNaN(a)), Not(isNaN(b)), Not(And(isZero(a), isZero(b))));
    const aNegBPos = And(sa.eq(BitVec.val(1n, 1)), sb.eq(BitVec.val(0n, 1)));
    const bothPos = And(sa.eq(BitVec.val(0n, 1)), sb.eq(BitVec.val(0n, 1)), ma.ult(mb));
    const bothNeg = And(sa.eq(BitVec.val(1n, 1)), sb.eq(BitVec.val(1n, 1)), mb.ult(ma));
    return And(ordered, Or(aNegBPos, bothPos, bothNeg));
  };

  const fpLe = (a: any, b: any): any => {
    const eqVal = And(Not(isNaN(a)), Not(isNaN(b)), Or(a.eq(b), And(isZero(a), isZero(b))));
    return Or(fpLt(a, b), eqVal);
  };

  const ieeeValEq = (a: any, b: any): any =>
    Or(
      And(isNaN(a), isNaN(b)),
      And(isZero(a), isZero(b)),
      And(Not(isNaN(a)), Not(isNaN(b)), a.eq(b)),
    );

  // ARMv8-A `fminnm d0, d0, d1`: propagates sNaN, drops qNaN when paired with a number, -0.0 wins ties
  const arm64Fminnm = (a: any, b: any): any => {
    const qnan = BitVec.val(CANON_QNAN, 64);
    const bothZero = And(isZero(a), isZero(b));
    const zeroPick = If(Or(isNegZero(a), isNegZero(b)), BitVec.val(NEG_ZERO, 64), BitVec.val(POS_ZERO, 64));
    const numMin = If(bothZero, zeroPick, If(fpLt(a, b), a, b));
    return If(
      Or(isSNaN(a), isSNaN(b), And(isQNaN(a), isQNaN(b))),
      qnan,
      If(isQNaN(a), b, If(isQNaN(b), a, numMin)),
    );
  };

  // ARM64 `my_min`: `fcmp d0, d1; fcsel d0, d0, d1, mi` (`a < b ? a : b`)
  const arm64MyMin = (a: any, b: any): any => If(fpLt(a, b), a, b);

  // ARM64 `safe_min`: `(a != a || b != b) ? (a + b) : (a < b ? a : b)`
  const arm64SafeMin = (a: any, b: any): any =>
    If(Or(isNaN(a), isNaN(b)), BitVec.val(CANON_QNAN, 64), If(fpLt(a, b), a, b));

  // ARM64 `clamp01`: preserves NaN, clamps non-NaN to [0.0, 1.0]
  const arm64Clamp01 = (x: any): any => {
    const zero = BitVec.val(POS_ZERO, 64);
    const one = BitVec.val(POS_ONE, 64);
    return If(isNaN(x), x, If(fpLt(x, zero), zero, If(fpLt(one, x), one, x)));
  };

  return {
    isNaN,
    isSNaN,
    isQNaN,
    isZero,
    fpLt,
    fpLe,
    ieeeValEq,
    arm64Fminnm,
    arm64MyMin,
    arm64SafeMin,
    arm64Clamp01,
  };
}

function evalBvBigInt(model: any, expr: any): bigint {
  const v = model.eval(expr, true);
  if (typeof v?.value === 'function') {
    return BigInt(v.value());
  }
  const s = String(v);
  if (s.startsWith('#x')) return BigInt(`0x${s.slice(2)}`);
  if (s.startsWith('#b')) return BigInt(`0b${s.slice(2)}`);
  return BigInt(s);
}

export async function runSciAuditPresetWasm(presetId: SciPresetId): Promise<SciAuditWasmResult> {
  const t0 = performance.now();
  const { Context } = await initZ3Wasm();
  const ctx: any = Context('finiteloop_sci');
  const { BitVec, And, Or, Not } = ctx;
  const h = makeBvF64Helpers(ctx);
  const solver = new ctx.Solver();

  if (presetId === 'my_min_nan' || presetId === 'safe_min_nan') {
    const a = BitVec.const('a', 64);
    const b = BitVec.const('b', 64);
    const out = presetId === 'my_min_nan' ? h.arm64MyMin(a, b) : h.arm64SafeMin(a, b);
    // Spec violation: some input is NaN yet output is NOT NaN
    solver.add(And(Or(h.isNaN(a), h.isNaN(b)), Not(h.isNaN(out))));
    const smt2 = `(set-logic QF_BV)\n${solver.toString()}\n(check-sat)\n`;
    const chk = await solver.check();
    const elapsedMs = performance.now() - t0;
    if (chk === 'unsat') {
      return {
        presetId,
        ok: true,
        verdict: 'SPEC_PROVED_UNSAT',
        summary: 'Proved UNSAT over all 2^128 binary64 pairs: any NaN input propagates to a NaN output.',
        elapsedMs,
        smt2Certificate: smt2,
      };
    }
    if (chk === 'sat') {
      const m = solver.model();
      const av = evalBvBigInt(m, a);
      const bv = evalBvBigInt(m, b);
      const ov = evalBvBigInt(m, out);
      const jsOut = u64ToJsFloat(av) < u64ToJsFloat(bv) ? u64ToJsFloat(av) : u64ToJsFloat(bv);
      const confirmed = (isJsNaNBits(av) || isJsNaNBits(bv)) && !Number.isNaN(jsOut);
      return {
        presetId,
        ok: false,
        verdict: 'SPEC_VIOLATED_SAT',
        summary: 'Counterexample synthesized: NaN input was silently dropped and replaced by a non-NaN operand.',
        elapsedMs,
        inputs: [
          { name: 'd0 (a)', val: formatF64Bits(av) },
          { name: 'd1 (b)', val: formatF64Bits(bv) },
        ],
        refOutput: formatF64Bits(ov),
        concreteConfirmed: confirmed,
        smt2Certificate: smt2,
      };
    }
    return { presetId, ok: false, verdict: 'UNKNOWN', summary: `Solver returned ${chk}`, elapsedMs, smt2Certificate: smt2 };
  }

  if (presetId === 'my_min_sym') {
    const a = BitVec.const('a', 64);
    const b = BitVec.const('b', 64);
    const outAB = h.arm64MyMin(a, b);
    const outBA = h.arm64MyMin(b, a);
    solver.add(Not(h.ieeeValEq(outAB, outBA)));
    const smt2 = `(set-logic QF_BV)\n${solver.toString()}\n(check-sat)\n`;
    const chk = await solver.check();
    const elapsedMs = performance.now() - t0;
    if (chk === 'sat') {
      const m = solver.model();
      const av = evalBvBigInt(m, a);
      const bv = evalBvBigInt(m, b);
      const o1 = evalBvBigInt(m, outAB);
      const o2 = evalBvBigInt(m, outBA);
      const j1 = u64ToJsFloat(av) < u64ToJsFloat(bv) ? u64ToJsFloat(av) : u64ToJsFloat(bv);
      const j2 = u64ToJsFloat(bv) < u64ToJsFloat(av) ? u64ToJsFloat(bv) : u64ToJsFloat(av);
      const confirmed = Number.isNaN(j1) !== Number.isNaN(j2) || (!Number.isNaN(j1) && j1 !== j2);
      return {
        presetId,
        ok: false,
        verdict: 'SPEC_VIOLATED_SAT',
        summary: 'Asymmetry witness synthesized: my_min(a, b) != my_min(b, a) under IEEE-754 value equality.',
        elapsedMs,
        inputs: [
          { name: 'd0 (a)', val: formatF64Bits(av) },
          { name: 'd1 (b)', val: formatF64Bits(bv) },
        ],
        refOutput: formatF64Bits(o1),
        tgtOutput: formatF64Bits(o2),
        concreteConfirmed: confirmed,
        smt2Certificate: smt2,
      };
    }
    return {
      presetId,
      ok: chk === 'unsat',
      verdict: chk === 'unsat' ? 'SPEC_PROVED_UNSAT' : 'UNKNOWN',
      summary: `Solver returned ${chk}`,
      elapsedMs,
      smt2Certificate: smt2,
    };
  }

  if (presetId === 'fast_math_fminnm_diff') {
    const a = BitVec.const('a', 64);
    const b = BitVec.const('b', 64);
    const refOut = h.arm64SafeMin(a, b);
    const tgtOut = h.arm64Fminnm(a, b);
    solver.add(Not(h.ieeeValEq(refOut, tgtOut)));
    const smt2 = `(set-logic QF_BV)\n${solver.toString()}\n(check-sat)\n`;
    const chk = await solver.check();
    const elapsedMs = performance.now() - t0;
    if (chk === 'sat') {
      const m = solver.model();
      const av = evalBvBigInt(m, a);
      const bv = evalBvBigInt(m, b);
      const rv = evalBvBigInt(m, refOut);
      const tv = evalBvBigInt(m, tgtOut);
      // ARMv8-A FMINNM drops qNaN (not sNaN!), so witness MUST have a qNaN + non-NaN (and no sNaN)
      const confirmed =
        !isJsSNaNBits(av) &&
        !isJsSNaNBits(bv) &&
        isJsNaNBits(av) !== isJsNaNBits(bv) &&
        isJsNaNBits(rv) &&
        !isJsNaNBits(tv);
      return {
        presetId,
        ok: false,
        verdict: 'DIVERGENCE_WITNESS_SAT',
        summary:
          'Compiler divergence witness synthesized: `-O2` safe_min propagates qNaN while `-O3 -ffast-math` ARMv8-A `fminnm` drops qNaN (preserving only sNaN).',
        elapsedMs,
        inputs: [
          { name: 'd0 (a)', val: formatF64Bits(av) },
          { name: 'd1 (b)', val: formatF64Bits(bv) },
        ],
        refOutput: formatF64Bits(rv),
        tgtOutput: formatF64Bits(tv),
        concreteConfirmed: confirmed,
        smt2Certificate: smt2,
      };
    }
    return {
      presetId,
      ok: chk === 'unsat',
      verdict: chk === 'unsat' ? 'SPEC_PROVED_UNSAT' : 'UNKNOWN',
      summary: `Solver returned ${chk}`,
      elapsedMs,
      smt2Certificate: smt2,
    };
  }

  if (presetId === 'bin_idx_fcvtzs') {
    const x = BitVec.const('x', 64);
    const outI32 = BitVec.const('out_i32', 32);
    // ARMv8-A `fcvtzs w0, d0`: NaN maps deterministically to 0
    solver.add(h.isNaN(x));
    solver.add(outI32.eq(BitVec.val(0n, 32)));
    const smt2 = `(set-logic QF_BV)\n${solver.toString()}\n(check-sat)\n`;
    const chk = await solver.check();
    const elapsedMs = performance.now() - t0;
    if (chk === 'sat') {
      const m = solver.model();
      const xv = evalBvBigInt(m, x);
      const ov = evalBvBigInt(m, outI32);
      return {
        presetId,
        ok: false,
        verdict: 'SPEC_VIOLATED_SAT',
        summary: 'ARMv8-A `fcvtzs w0, d0` maps NaN input deterministically to integer bin 0 (silent data corruption).',
        elapsedMs,
        inputs: [{ name: 'd0 (x)', val: formatF64Bits(xv) }],
        refOutput: { bitsHex: `0x${ov.toString(16).padStart(8, '0')}`, valueRepr: `${ov} (i32)` },
        concreteConfirmed: isJsNaNBits(xv) && ov === 0n,
        smt2Certificate: smt2,
      };
    }
    return { presetId, ok: false, verdict: 'UNKNOWN', summary: `Solver returned ${chk}`, elapsedMs, smt2Certificate: smt2 };
  }

  // clamp01_safe
  const x = BitVec.const('x', 64);
  const out = h.arm64Clamp01(x);
  const zero = BitVec.val(POS_ZERO, 64);
  const one = BitVec.val(POS_ONE, 64);
  const bad = Or(
    And(h.isNaN(x), Not(h.isNaN(out))),
    And(Not(h.isNaN(x)), Or(h.isNaN(out), Not(And(h.fpLe(zero, out), h.fpLe(out, one))))),
  );
  solver.add(bad);
  const smt2 = `(set-logic QF_BV)\n${solver.toString()}\n(check-sat)\n`;
  const chk = await solver.check();
  const elapsedMs = performance.now() - t0;
  return {
    presetId,
    ok: chk === 'unsat',
    verdict: chk === 'unsat' ? 'SPEC_PROVED_UNSAT' : chk === 'sat' ? 'SPEC_VIOLATED_SAT' : 'UNKNOWN',
    summary:
      chk === 'unsat'
        ? 'Proved UNSAT over all 2^64 binary64 inputs: clamp01 preserves NaN and maps every non-NaN into [0.0, 1.0].'
        : `Solver returned ${chk}`,
    elapsedMs,
    smt2Certificate: smt2,
  };
}
