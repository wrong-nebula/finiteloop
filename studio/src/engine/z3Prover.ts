/**
 * Real in-browser Z3-Wasm (`z3-solver`) symbolic ARM64 lifter, formal equivalence prover,
 * and symbolic constant-time branch-taint verifier.
 *
 * Mirrors `verifier/z3_equiv.py`, `verifier/neon_lifter.py`, and `verifier/mem_lifter.py`
 * directly in TypeScript + WebAssembly with zero server calls.
 */

import { decodeBitmaskImm, decodeArm64Word } from './arm64Decoder';
import { gcdInt, parseFixedTripLoop } from './loopAndRegion';

export type ProofAbi = 'scalar' | 'neon' | 'mem64' | 'loop_ind' | 'region' | 'audit_only';

export interface LoopObligationResult {
  name: 'prologue' | 'inductive_step' | 'epilogue';
  label: string;
  z3Result: 'unsat' | 'sat' | 'unknown';
  elapsedMs: number;
}

export interface LoopInductionReport {
  baseTripCount: number;
  candTripCount: number;
  gcdGroups: number;
  baseStepCopies: number;
  candStepCopies: number;
  baseCtrReg: number;
  candCtrReg: number;
  x2StrideBytes: number | null;
  obligations: LoopObligationResult[];
}

export interface CounterexampleField {
  label: string;
  value: string;
}

export interface SecretBranchFinding {
  side: 'baseline' | 'candidate';
  offset: number;
  hex: string;
  disasm: string;
  witness: string;
}

export interface ProofResult {
  status: 'PROVED' | 'COUNTEREXAMPLE' | 'ERROR' | 'UNSUPPORTED';
  abi: ProofAbi;
  domain: string;
  elapsedMs: number;
  z3Result: 'unsat' | 'sat' | 'unknown' | 'n/a';
  summary: string;
  details: string[];
  counterexample?: {
    inputs: CounterexampleField[];
    baselineOut: string;
    candidateOut: string;
  };
  baselinePaths: number;
  candidatePaths: number;
  secretBranches: SecretBranchFinding[];
  baselineSpBalanced: boolean;
  candidateSpBalanced: boolean;
  smt2Certificate?: string;
  smt2Logic?: 'QF_BV';
  loopInduction?: LoopInductionReport;
}

import type { BitVec, Bool, Context, Model } from 'z3-solver';

type Z3Module = Awaited<ReturnType<typeof import('z3-solver').init>>;
type Z3Ctx = Context<'finiteloop'>;
type BV = BitVec<number, 'finiteloop'>;
type Z3Bool = Bool<'finiteloop'>;
type Z3Model = Model<'finiteloop'>;

let z3Promise: Promise<Z3Module> | null = null;

async function ensureZ3ScriptLoaded(): Promise<void> {
  const g = globalThis as Record<string, unknown>;
  if (typeof g.initZ3 === 'function' || typeof document === 'undefined') return;
  await new Promise<void>((resolve, reject) => {
    const existing = document.querySelector('script[data-z3-built="1"]');
    if (existing) {
      const check = () => {
        if (typeof g.initZ3 === 'function') resolve();
        else setTimeout(check, 25);
      };
      check();
      return;
    }
    const script = document.createElement('script');
    script.src = '/z3-built.js';
    script.async = true;
    script.dataset.z3Built = '1';
    script.onload = () => {
      if (typeof g.initZ3 === 'function') resolve();
      else reject(new Error('z3-built.js loaded but window.initZ3 is missing.'));
    };
    script.onerror = () => reject(new Error('Failed to load /z3-built.js (Z3 WebAssembly runtime).'));
    document.head.appendChild(script);
  });
}

export async function initZ3Wasm(): Promise<Z3Module> {
  if (!z3Promise) {
    z3Promise = (async () => {
      await ensureZ3ScriptLoaded();
      const mod = await import('z3-solver');
      return await mod.init();
    })();
  }
  return z3Promise;
}

const IN_BASE = 0x10000n;
const OUT_BASE = 0x20000n;
const AUX_BASE = 0x40000n;
const SP_BASE = 0x80000n;
const SP_SIZE = 256;
const SP_TOP = SP_BASE + BigInt(SP_SIZE);
const BUF_SIZE = 64;

interface Flags {
  N: Z3Bool;
  Z: Z3Bool;
  C: Z3Bool;
  V: Z3Bool;
}

interface SymState {
  pc: number;
  steps: number;
  gp: BV[]; // 0..30 = x0..x30, 31 = sp
  simd: BV[]; // 0..31 = 128-bit v0..v31
  flags: Flags;
  inMem: BV[]; // 64 bytes
  outMem: BV[]; // 64 bytes
  auxMem: BV[]; // 64 bytes (3rd RO buffer when x2IsBuf=true)
  stackMem: BV[]; // 256 bytes
  concreteStack: (number | null)[];
  inWritten: Set<number>;
  outWritten: Set<number>;
  auxReadOffsets: Set<number>;
  pathCond: Z3Bool;
  concreteGp: (bigint | null)[];
  conditionalGp: ({ cond: Z3Bool; t: bigint; f: bigint } | null)[];
  concreteFlags: { N: boolean; Z: boolean; C: boolean; V: boolean } | null;
}

interface ExecPathResult {
  pathCond: Z3Bool;
  retX0: BV;
  retV0: BV;
  gp: BV[];
  simd: BV[];
  flags: Flags;
  concreteGp: (bigint | null)[];
  inMem: BV[];
  outMem: BV[];
  inWritten: Set<number>;
  outWritten: Set<number>;
  auxReadOffsets: Set<number>;
  spBalanced: boolean;
}

interface LiftOutput {
  paths: ExecPathResult[];
  secretBranches: { offset: number; word: number; cond: Z3Bool; pathCond: Z3Bool }[];
}

function signExtNum(val: number, bits: number): number {
  const sh = 32 - bits;
  return (val << sh) >> sh;
}

function mask64(v: bigint): bigint {
  return v & 0xffffffffffffffffn;
}

function mask32(v: bigint): bigint {
  return v & 0xffffffffn;
}

function cloneState(s: SymState, nextPc: number, pathCond: Z3Bool): SymState {
  return {
    pc: nextPc,
    steps: s.steps,
    gp: s.gp.slice(),
    simd: s.simd.slice(),
    flags: { ...s.flags },
    inMem: s.inMem.slice(),
    outMem: s.outMem.slice(),
    auxMem: s.auxMem.slice(),
    stackMem: s.stackMem.slice(),
    concreteStack: s.concreteStack.slice(),
    inWritten: new Set(s.inWritten),
    outWritten: new Set(s.outWritten),
    auxReadOffsets: new Set(s.auxReadOffsets),
    pathCond,
    concreteGp: s.concreteGp.slice(),
    conditionalGp: s.conditionalGp.slice(),
    concreteFlags: s.concreteFlags ? { ...s.concreteFlags } : null,
  };
}

class Arm64Z3Lifter {
  ctx: Z3Ctx;
  abi: ProofAbi;
  inRw: boolean;
  x2IsBuf: boolean;
  zero64: BV;
  zero32: BV;
  zero128: BV;

  constructor(ctx: Z3Ctx, abi: ProofAbi, inRw: boolean, x2IsBuf = false) {
    this.ctx = ctx;
    this.abi = abi;
    this.inRw = inRw;
    this.x2IsBuf = x2IsBuf;
    this.zero64 = ctx.BitVec.val(0n, 64);
    this.zero32 = ctx.BitVec.val(0n, 32);
    this.zero128 = ctx.BitVec.val(0n, 128);
  }

  bvVal(v: bigint | number, bits: number): BV {
    const big = typeof v === 'bigint' ? v : BigInt(v);
    const mask = (1n << BigInt(bits)) - 1n;
    return this.ctx.BitVec.val(big & mask, bits);
  }

  readGp(s: SymState, idx: number, is64: boolean, spFor31 = false): BV {
    let v: BV;
    if (idx === 31) {
      v = spFor31 ? s.gp[31] : this.zero64;
    } else {
      v = s.gp[idx];
    }
    return is64 ? v : v.extract(31, 0);
  }

  readConcreteGp(s: SymState, idx: number, spFor31 = false): bigint | null {
    if (idx === 31) return spFor31 ? s.concreteGp[31] : 0n;
    return s.concreteGp[idx];
  }

  writeGp(s: SymState, idx: number, val: BV, is64: boolean, spFor31 = false, concrete: bigint | null = null): void {
    if (idx === 31 && !spFor31) return;
    s.conditionalGp[idx] = null;
    if (is64) {
      s.gp[idx] = val;
      s.concreteGp[idx] = concrete !== null ? mask64(concrete) : null;
    } else {
      const low32 = val.size() === 32 ? val : val.extract(31, 0);
      s.gp[idx] = low32.zeroExt(32);
      s.concreteGp[idx] = concrete !== null ? mask32(concrete) : null;
    }
  }

  evalCond(flags: Flags, cond: number): Z3Bool {
    const { N, Z, C, V } = flags;
    const { And, Or, Not } = this.ctx;
    switch (cond & 0xf) {
      case 0x0: return Z; // eq
      case 0x1: return Not(Z); // ne
      case 0x2: return C; // hs/cs
      case 0x3: return Not(C); // lo/cc
      case 0x4: return N; // mi
      case 0x5: return Not(N); // pl
      case 0x6: return V; // vs
      case 0x7: return Not(V); // vc
      case 0x8: return And(C, Not(Z)); // hi
      case 0x9: return Or(Not(C), Z); // ls
      case 0xa: return N.eq(V); // ge
      case 0xb: return Not(N.eq(V)); // lt
      case 0xc: return And(Not(Z), N.eq(V)); // gt
      case 0xd: return Or(Z, Not(N.eq(V))); // le
      case 0xe: return this.ctx.Bool.val(true); // al
      default: return this.ctx.Bool.val(false);
    }
  }

  addSubFlags(a: BV, b: BV, isSub: boolean, bits: number, carryIn?: Z3Bool): { res: BV; flags: Flags } {
    const z1 = this.bvVal(0n, 1);
    const aExt = a.zeroExt(1);
    const bEff = isSub ? b.not() : b;
    const bExt = bEff.zeroExt(1);
    const cInit = carryIn
      ? this.ctx.If(carryIn, this.bvVal(1n, bits + 1), this.bvVal(0n, bits + 1))
      : this.bvVal(isSub ? 1n : 0n, bits + 1);
    const sumExt = aExt.add(bExt).add(cInit);
    const res = sumExt.extract(bits - 1, 0);
    const carryOut = sumExt.extract(bits, bits).eq(this.bvVal(1n, 1));
    const msbA = a.extract(bits - 1, bits - 1);
    const msbB = bEff.extract(bits - 1, bits - 1);
    const msbR = res.extract(bits - 1, bits - 1);
    const overflow = this.ctx.And(msbA.eq(msbB), this.ctx.Not(msbA.eq(msbR)));
    const N = msbR.eq(this.bvVal(1n, 1));
    const Z = res.eq(this.bvVal(0n, bits));
    void z1;
    return { res, flags: { N, Z, C: carryOut, V: overflow } };
  }

  applyShift(val: BV, shiftType: number, amt: number, bits: number): BV {
    if (amt === 0) return val;
    const sh = this.bvVal(amt, bits);
    if (shiftType === 0) return val.shl(sh);
    if (shiftType === 1) return val.lshr(sh);
    if (shiftType === 2) return val.shr(sh); // arithmetic shift right
    // ror
    const r = amt % bits;
    if (r === 0) return val;
    return this.ctx.Concat(val.extract(r - 1, 0), val.extract(bits - 1, r));
  }

  applyConcreteShift(val: bigint, shiftType: number, amt: number, bits: number): bigint {
    const mask = bits === 64 ? 0xffffffffffffffffn : 0xffffffffn;
    const v = val & mask;
    if (amt === 0) return v;
    if (shiftType === 0) return (v << BigInt(amt)) & mask;
    if (shiftType === 1) return v >> BigInt(amt);
    if (shiftType === 2) {
      const signBit = 1n << BigInt(bits - 1);
      const signed = (v & signBit) !== 0n ? v - (1n << BigInt(bits)) : v;
      return (signed >> BigInt(amt)) & mask;
    }
    const r = BigInt(amt % bits);
    return ((v >> r) | (v << (BigInt(bits) - r))) & mask;
  }

  loadBytes(s: SymState, addr: bigint, count: number): BV {
    const bytes: BV[] = [];
    for (let i = 0; i < count; i++) {
      const a = addr + BigInt(i);
      if (a >= IN_BASE && a < IN_BASE + BigInt(BUF_SIZE)) {
        bytes.push(s.inMem[Number(a - IN_BASE)]);
      } else if (a >= OUT_BASE && a < OUT_BASE + BigInt(BUF_SIZE)) {
        bytes.push(s.outMem[Number(a - OUT_BASE)]);
      } else if (this.x2IsBuf && a >= AUX_BASE && a < AUX_BASE + BigInt(BUF_SIZE)) {
        const off = Number(a - AUX_BASE);
        s.auxReadOffsets.add(off);
        bytes.push(s.auxMem[off]);
      } else if (a >= SP_BASE && a < SP_TOP) {
        bytes.push(s.stackMem[Number(a - SP_BASE)]);
      } else {
        throw new Error(`Out-of-bounds memory load at 0x${a.toString(16)} (${count}B)`);
      }
    }
    if (bytes.length === 1) return bytes[0];
    // Little-endian: highest byte is MSB
    return this.ctx.Concat(...bytes.slice().reverse());
  }

  loadConcreteStack(s: SymState, addr: bigint, count: number): bigint | null {
    if (addr < SP_BASE || addr + BigInt(count) > SP_TOP) return null;
    let out = 0n;
    for (let i = 0; i < count; i++) {
      const b = s.concreteStack[Number(addr - SP_BASE) + i];
      if (b === null) return null;
      out |= BigInt(b & 0xff) << BigInt(i * 8);
    }
    return out;
  }

  storeBytes(s: SymState, addr: bigint, val: BV, count: number, concreteVal: bigint | null = null): void {
    for (let i = 0; i < count; i++) {
      const byteVal = val.extract(i * 8 + 7, i * 8);
      const a = addr + BigInt(i);
      if (a >= OUT_BASE && a < OUT_BASE + BigInt(BUF_SIZE)) {
        const idx = Number(a - OUT_BASE);
        s.outMem[idx] = byteVal;
        s.outWritten.add(idx);
      } else if (a >= IN_BASE && a < IN_BASE + BigInt(BUF_SIZE)) {
        if (!this.inRw) {
          throw new Error(`Write to read-only input buffer [x0 + 0x${(a - IN_BASE).toString(16)}] (enable inRw for in-place functions)`);
        }
        const idx = Number(a - IN_BASE);
        s.inMem[idx] = byteVal;
        s.inWritten.add(idx);
      } else if (a >= SP_BASE && a < SP_TOP) {
        const idx = Number(a - SP_BASE);
        s.stackMem[idx] = byteVal;
        s.concreteStack[idx] = concreteVal !== null ? Number((concreteVal >> BigInt(i * 8)) & 0xffn) : null;
      } else {
        throw new Error(`Out-of-bounds memory store at 0x${a.toString(16)} (${count}B)`);
      }
    }
  }

  /** Try evaluating a concrete boolean on a branch condition via Z3 simplify. */
  async tryConcreteCond(cond: Z3Bool): Promise<boolean | null> {
    if (this.ctx.isTrue(cond)) return true;
    if (this.ctx.isFalse(cond)) return false;
    const simplified = await this.ctx.simplify(cond);
    if (this.ctx.isTrue(simplified)) return true;
    if (this.ctx.isFalse(simplified)) return false;
    return null;
  }

  async liftProgram(words: number[], initState: SymState): Promise<LiftOutput> {
    const MAX_PATHS = 24;
    const MAX_STEPS = 1200;
    const queue: SymState[] = [initState];
    const finished: ExecPathResult[] = [];
    const secretBranches: { offset: number; word: number; cond: Z3Bool; pathCond: Z3Bool }[] = [];
    const seenBranchOffsets = new Set<number>();

    while (queue.length > 0) {
      const s = queue.shift()!;
      while (true) {
        if (s.steps >= MAX_STEPS) {
          throw new Error(`Symbolic execution exceeded ${MAX_STEPS} instructions (possible unbounded loop).`);
        }
        const idx = s.pc >>> 2;
        if (idx < 0 || idx >= words.length) {
          throw new Error(`PC 0x${s.pc.toString(16)} jumped outside function bounds.`);
        }
        const u = words[idx] >>> 0;
        s.steps++;

        // `ret`
        if (u === 0xd65f03c0) {
          const spNow = s.concreteGp[31];
          finished.push({
            pathCond: s.pathCond,
            retX0: s.gp[0],
            retV0: s.simd[0],
            gp: s.gp.slice(),
            simd: s.simd.slice(),
            flags: { ...s.flags },
            concreteGp: s.concreteGp.slice(),
            inMem: s.inMem,
            outMem: s.outMem,
            inWritten: s.inWritten,
            outWritten: s.outWritten,
            auxReadOffsets: new Set(s.auxReadOffsets),
            spBalanced: spNow === SP_TOP,
          });
          break;
        }

        // `nop` / `bti` / `msr dit`
        if (
          u === 0xd503201f ||
          ((u & 0xffffff3f) >>> 0) === 0xd503241f ||
          ((u & 0xfffff0ff) >>> 0) === 0xd503405f
        ) {
          s.pc += 4;
          continue;
        }

        // Unconditional `b`
        if (((u & 0xfc000000) >>> 0) === 0x14000000) {
          const imm26 = signExtNum(u & 0x03ffffff, 26) * 4;
          s.pc += imm26;
          continue;
        }

        // Conditional branches: `b.<cond>`, `cbz`/`cbnz`, `tbz`/`tbnz`
        let branchTarget: number | null = null;
        let branchCond: Z3Bool | null = null;

        if ((u & 0xff000010) === 0x54000000) {
          const cond = u & 0xf;
          const imm19 = signExtNum((u >>> 5) & 0x7ffff, 19) * 4;
          branchTarget = s.pc + imm19;
          branchCond = this.evalCond(s.flags, cond);
        } else if ((u & 0x7e000000) === 0x34000000) {
          const is64 = (u >>> 31) === 1;
          const isNz = ((u >>> 24) & 1) === 1;
          const rt = u & 0x1f;
          const imm19 = signExtNum((u >>> 5) & 0x7ffff, 19) * 4;
          branchTarget = s.pc + imm19;
          const v = this.readGp(s, rt, is64);
          const zero = is64 ? this.zero64 : this.zero32;
          branchCond = isNz ? v.neq(zero) : v.eq(zero);
        } else if ((u & 0x7e000000) === 0x36000000) {
          const b5 = (u >>> 31) & 1;
          const isNz = ((u >>> 24) & 1) === 1;
          const b40 = (u >>> 19) & 0x1f;
          const bit = (b5 << 5) | b40;
          const imm14 = signExtNum((u >>> 5) & 0x3fff, 14) * 4;
          const rt = u & 0x1f;
          branchTarget = s.pc + imm14;
          const v = this.readGp(s, rt, true);
          const bitVal = v.extract(bit, bit);
          branchCond = isNz ? bitVal.eq(this.bvVal(1n, 1)) : bitVal.eq(this.bvVal(0n, 1));
        }

        if (branchTarget !== null && branchCond !== null) {
          const concreteDir = await this.tryConcreteCond(branchCond);
          if (concreteDir === true) {
            s.pc = branchTarget;
            continue;
          }
          if (concreteDir === false) {
            s.pc += 4;
            continue;
          }
          // Symbolic branch! Record for CT check & fork both feasible paths.
          if (!seenBranchOffsets.has(s.pc)) {
            seenBranchOffsets.add(s.pc);
            secretBranches.push({ offset: s.pc, word: u, cond: branchCond, pathCond: s.pathCond });
          }
          if (queue.length + finished.length >= MAX_PATHS) {
            throw new Error(`Symbolic path explosion (> ${MAX_PATHS} paths) at 0x${s.pc.toString(16)}.`);
          }
          const takenState = cloneState(s, branchTarget, this.ctx.And(s.pathCond, branchCond));
          const fallState = cloneState(s, s.pc + 4, this.ctx.And(s.pathCond, this.ctx.Not(branchCond)));
          queue.push(takenState, fallState);
          break;
        }

        // Execute non-branch instruction
        await this.stepInstruction(s, u, secretBranches, seenBranchOffsets);
        s.pc += 4;
      }
    }

    if (finished.length === 0) {
      throw new Error('Program reached no valid `ret` path.');
    }
    return { paths: finished, secretBranches };
  }

  async stepInstruction(
    s: SymState,
    u: number,
    secretBranches?: { offset: number; word: number; cond: Z3Bool; pathCond: Z3Bool }[],
    seenBranchOffsets?: Set<number>,
  ): Promise<void> {
    // 1. Add/Sub immediate (`add`, `adds`, `sub`, `subs`, `cmp`, `cmn`) — bit 23 must be 0 (bit 23=1 is MTE ADDG/SUBG)
    if ((u & 0x1f800000) === 0x11000000) {
      const is64 = (u >>> 31) === 1;
      const isSub = ((u >>> 30) & 1) === 1;
      const setFlags = ((u >>> 29) & 1) === 1;
      const sh = ((u >>> 22) & 1) ? 12 : 0;
      const imm12 = BigInt(((u >>> 10) & 0xfff) << sh);
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const a = this.readGp(s, rn, is64, true);
      const b = this.bvVal(imm12, bits);
      const ca = this.readConcreteGp(s, rn, true);
      const cRes = ca !== null ? (isSub ? ca - imm12 : ca + imm12) : null;
      if (setFlags) {
        const { res, flags } = this.addSubFlags(a, b, isSub, bits);
        s.flags = flags;
        if (rd !== 31) this.writeGp(s, rd, res, is64, false, cRes);
      } else {
        const res = isSub ? a.sub(b) : a.add(b);
        this.writeGp(s, rd, res, is64, true, cRes);
      }
      return;
    }

    // 2. Logical immediate (`and`, `orr`, `eor`, `ands`, `tst`, `mov`)
    if ((u & 0x1f800000) === 0x12000000) {
      const is64 = (u >>> 31) === 1;
      const opc = (u >>> 29) & 3;
      const nBit = (u >>> 22) & 1;
      const immr = (u >>> 16) & 0x3f;
      const imms = (u >>> 10) & 0x3f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const imm = decodeBitmaskImm(nBit, imms, immr, is64);
      if (imm === null) throw new Error(`Invalid bitmask immediate in 0x${u.toString(16)}`);
      const a = this.readGp(s, rn, is64);
      const b = this.bvVal(imm, bits);
      const ca = this.readConcreteGp(s, rn);
      let res: BV;
      let cRes: bigint | null = null;
      if (opc === 0 || opc === 3) {
        res = a.and(b);
        if (ca !== null) cRes = ca & imm;
      } else if (opc === 1) {
        res = a.or(b);
        if (ca !== null) cRes = ca | imm;
      } else {
        res = a.xor(b);
        if (ca !== null) cRes = ca ^ imm;
      }
      if (opc === 3) {
        s.flags = {
          N: res.extract(bits - 1, bits - 1).eq(this.bvVal(1n, 1)),
          Z: res.eq(this.bvVal(0n, bits)),
          C: this.ctx.Bool.val(false),
          V: this.ctx.Bool.val(false),
        };
        if (rd !== 31) this.writeGp(s, rd, res, is64, false, cRes);
      } else {
        this.writeGp(s, rd, res, is64, true, cRes);
      }
      return;
    }

    // 3. Move wide immediate (`movn`, `movz`, `movk`)
    if ((u & 0x1f800000) === 0x12800000) {
      const is64 = (u >>> 31) === 1;
      const opc = (u >>> 29) & 3;
      const hwField = (u >>> 21) & 3;
      if (opc === 1 || (!is64 && hwField >= 2)) {
        throw new Error(`Unallocated move-wide encoding 0x${u.toString(16)}`);
      }
      const hw = hwField * 16;
      const imm16 = BigInt((u >>> 5) & 0xffff);
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const shifted = imm16 << BigInt(hw);
      if (opc === 2) {
        this.writeGp(s, rd, this.bvVal(shifted, bits), is64, false, shifted);
      } else if (opc === 0) {
        const mask = is64 ? 0xffffffffffffffffn : 0xffffffffn;
        const val = (~shifted) & mask;
        this.writeGp(s, rd, this.bvVal(val, bits), is64, false, val);
      } else if (opc === 3) {
        const cur = this.readGp(s, rd, is64);
        const clearMask = ~(0xffffn << BigInt(hw));
        const res = cur.and(this.bvVal(clearMask, bits)).or(this.bvVal(shifted, bits));
        const curC = this.readConcreteGp(s, rd);
        const cRes = curC !== null ? (curC & clearMask) | shifted : null;
        this.writeGp(s, rd, res, is64, false, cRes);
      }
      return;
    }

    // 4. Bitfield (`sbfm`, `bfm`, `ubfm` -> `lsr`, `lsl`, `asr`, `ubfx`, `sbfx`, `bfi`)
    if ((u & 0x1f800000) === 0x13000000) {
      const is64 = (u >>> 31) === 1;
      const opc = (u >>> 29) & 3;
      const nBit = (u >>> 22) & 1;
      const immr = (u >>> 16) & 0x3f;
      const imms = (u >>> 10) & 0x3f;
      if (opc === 3 || nBit !== (is64 ? 1 : 0) || (!is64 && (immr >= 32 || imms >= 32))) {
        throw new Error(`Unallocated bitfield encoding 0x${u.toString(16)}`);
      }
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const src = this.readGp(s, rn, is64);
      const cSrc = this.readConcreteGp(s, rn);

      if (opc === 2) {
        // UBFM
        if (imms >= immr) {
          const width = imms - immr + 1;
          const field = src.extract(imms, immr);
          const res = width < bits ? field.zeroExt(bits - width) : field;
          const cRes = cSrc !== null ? (cSrc >> BigInt(immr)) & ((1n << BigInt(width)) - 1n) : null;
          this.writeGp(s, rd, res, is64, false, cRes);
        } else {
          const lshift = bits - immr;
          const width = imms + 1;
          const field = src.extract(width - 1, 0);
          const res = (width < bits ? field.zeroExt(bits - width) : field).shl(this.bvVal(lshift, bits));
          const cRes = cSrc !== null ? (cSrc & ((1n << BigInt(width)) - 1n)) << BigInt(lshift) : null;
          this.writeGp(s, rd, res, is64, false, cRes);
        }
        return;
      }
      if (opc === 0) {
        // SBFM
        if (imms >= immr) {
          const width = imms - immr + 1;
          const field = src.extract(imms, immr);
          const res = width < bits ? field.signExt(bits - width) : field;
          this.writeGp(s, rd, res, is64, false, null);
        } else {
          const lshift = bits - immr;
          const width = imms + 1;
          const field = src.extract(width - 1, 0);
          const res = (width < bits ? field.signExt(bits - width) : field).shl(this.bvVal(lshift, bits));
          this.writeGp(s, rd, res, is64, false, null);
        }
        return;
      }
      if (opc === 1) {
        // BFM (`bfi` / `bfxil`)
        const dst = this.readGp(s, rd, is64);
        if (imms < immr) {
          const lsb = bits - immr;
          const width = imms + 1;
          const mask = ((1n << BigInt(width)) - 1n) << BigInt(lsb);
          const ins = src.and(this.bvVal((1n << BigInt(width)) - 1n, bits)).shl(this.bvVal(lsb, bits));
          const res = dst.and(this.bvVal(~mask, bits)).or(ins);
          this.writeGp(s, rd, res, is64, false, null);
        } else {
          const width = imms - immr + 1;
          const mask = (1n << BigInt(width)) - 1n;
          const ins = src.lshr(this.bvVal(immr, bits)).and(this.bvVal(mask, bits));
          const res = dst.and(this.bvVal(~mask, bits)).or(ins);
          this.writeGp(s, rd, res, is64, false, null);
        }
        return;
      }
    }

    // 5. Extract (`extr` / `ror`)
    if ((u & 0x7fa00000) === 0x13800000) {
      const is64 = (u >>> 31) === 1;
      const nBit = (u >>> 22) & 1;
      const rm = (u >>> 16) & 0x1f;
      const imms = (u >>> 10) & 0x3f;
      if (nBit !== (is64 ? 1 : 0) || (!is64 && imms >= 32)) {
        throw new Error(`Unallocated extr encoding 0x${u.toString(16)}`);
      }
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const hi = this.readGp(s, rn, is64);
      const lo = this.readGp(s, rm, is64);
      const cat = this.ctx.Concat(hi, lo);
      const res = cat.extract(imms + bits - 1, imms);
      this.writeGp(s, rd, res, is64, false, null);
      return;
    }

    // 6. Logical shifted register
    if ((u & 0x1f000000) === 0x0a000000) {
      const is64 = (u >>> 31) === 1;
      const opc = (u >>> 29) & 3;
      const shift = (u >>> 22) & 3;
      const inv = (u >>> 21) & 1;
      const rm = (u >>> 16) & 0x1f;
      const imm6 = (u >>> 10) & 0x3f;
      if (!is64 && imm6 >= 32) {
        throw new Error(`Unallocated 32-bit logical shift imm6=${imm6} in 0x${u.toString(16)}`);
      }
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const a = this.readGp(s, rn, is64);
      let b = this.applyShift(this.readGp(s, rm, is64), shift, imm6, bits);
      if (inv) b = b.not();
      const ca = this.readConcreteGp(s, rn);
      const cbRaw = this.readConcreteGp(s, rm);
      let cb = cbRaw !== null ? this.applyConcreteShift(cbRaw, shift, imm6, bits) : null;
      if (cb !== null && inv) cb = ~cb;
      let res: BV;
      let cRes: bigint | null = null;
      if (opc === 0 || opc === 3) {
        res = a.and(b);
        if (ca !== null && cb !== null) cRes = ca & cb;
      } else if (opc === 1) {
        res = a.or(b);
        if (ca !== null && cb !== null) cRes = ca | cb;
      } else {
        res = a.xor(b);
        if (ca !== null && cb !== null) cRes = ca ^ cb;
      }
      if (opc === 3) {
        s.flags = {
          N: res.extract(bits - 1, bits - 1).eq(this.bvVal(1n, 1)),
          Z: res.eq(this.bvVal(0n, bits)),
          C: this.ctx.Bool.val(false),
          V: this.ctx.Bool.val(false),
        };
        if (rd !== 31) this.writeGp(s, rd, res, is64, false, cRes);
      } else {
        this.writeGp(s, rd, res, is64, false, cRes);
      }
      return;
    }

    // 7. Add/Sub shifted register
    if ((u & 0x1f200000) === 0x0b000000) {
      const is64 = (u >>> 31) === 1;
      const isSub = ((u >>> 30) & 1) === 1;
      const setFlags = ((u >>> 29) & 1) === 1;
      const shift = (u >>> 22) & 3;
      const rm = (u >>> 16) & 0x1f;
      const imm6 = (u >>> 10) & 0x3f;
      if (shift === 3 || (!is64 && imm6 >= 32)) {
        throw new Error(`Unallocated addsub_reg shift=${shift} imm6=${imm6} in 0x${u.toString(16)}`);
      }
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const a = this.readGp(s, rn, is64);
      const b = this.applyShift(this.readGp(s, rm, is64), shift, imm6, bits);
      const ca = this.readConcreteGp(s, rn);
      const cbRaw = this.readConcreteGp(s, rm);
      const cb = cbRaw !== null ? this.applyConcreteShift(cbRaw, shift, imm6, bits) : null;
      const cRes = ca !== null && cb !== null ? (isSub ? ca - cb : ca + cb) : null;
      if (setFlags) {
        const { res, flags } = this.addSubFlags(a, b, isSub, bits);
        s.flags = flags;
        if (rd !== 31) this.writeGp(s, rd, res, is64, false, cRes);
      } else {
        const res = isSub ? a.sub(b) : a.add(b);
        this.writeGp(s, rd, res, is64, false, cRes);
      }
      return;
    }

    // 8. Add/Sub with carry (`adc`, `adcs`, `sbc`, `sbcs`)
    if ((u & 0x1fe0fc00) === 0x1a000000) {
      const is64 = (u >>> 31) === 1;
      const isSub = ((u >>> 30) & 1) === 1;
      const setFlags = ((u >>> 29) & 1) === 1;
      const rm = (u >>> 16) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const a = this.readGp(s, rn, is64);
      const b = this.readGp(s, rm, is64);
      const { res, flags } = this.addSubFlags(a, b, isSub, bits, s.flags.C);
      if (setFlags) s.flags = flags;
      if (rd !== 31) this.writeGp(s, rd, res, is64, false, null);
      return;
    }

    // 9. Conditional compare (`ccmp`, `ccmn`) — bit 29 must be 1
    if ((u & 0x3fe00410) === 0x3a400000) {
      const is64 = (u >>> 31) === 1;
      const isSub = ((u >>> 30) & 1) === 1;
      const isImm = ((u >>> 11) & 1) === 1;
      const rmOrImm = (u >>> 16) & 0x1f;
      const cond = (u >>> 12) & 0xf;
      const rn = (u >>> 5) & 0x1f;
      const nzcv = u & 0xf;
      const bits = is64 ? 64 : 32;
      const condHolds = this.evalCond(s.flags, cond);
      const a = this.readGp(s, rn, is64);
      const b = isImm ? this.bvVal(rmOrImm, bits) : this.readGp(s, rmOrImm, is64);
      const { flags: cmpFlags } = this.addSubFlags(a, b, isSub, bits);
      const fN = this.ctx.Bool.val(((nzcv >>> 3) & 1) === 1);
      const fZ = this.ctx.Bool.val(((nzcv >>> 2) & 1) === 1);
      const fC = this.ctx.Bool.val(((nzcv >>> 1) & 1) === 1);
      const fV = this.ctx.Bool.val((nzcv & 1) === 1);
      const concreteCond = await this.tryConcreteCond(condHolds);
      if (concreteCond === true) {
        s.flags = cmpFlags;
      } else if (concreteCond === false) {
        s.flags = { N: fN, Z: fZ, C: fC, V: fV };
      } else {
        s.flags = {
          N: this.ctx.If(condHolds, cmpFlags.N, fN),
          Z: this.ctx.If(condHolds, cmpFlags.Z, fZ),
          C: this.ctx.If(condHolds, cmpFlags.C, fC),
          V: this.ctx.If(condHolds, cmpFlags.V, fV),
        };
      }
      return;
    }

    // 10. Conditional select (`csel`, `csinc`, `csinv`, `csneg`, `cset`, `csetm`) — bit 29 must be 0
    if ((u & 0x3fe00800) === 0x1a800000) {
      const is64 = (u >>> 31) === 1;
      const op = (u >>> 30) & 1;
      const op2 = (u >>> 10) & 3;
      const rm = (u >>> 16) & 0x1f;
      const condIdx = (u >>> 12) & 0xf;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const condHolds = this.evalCond(s.flags, condIdx);
      const a = this.readGp(s, rn, is64);
      let b = this.readGp(s, rm, is64);
      if (op === 1) b = b.not();
      if (op2 === 1) b = b.add(this.bvVal(1n, bits));
      const res = this.ctx.If(condHolds, a, b);
      const ca = is64 && op === 0 && op2 === 0 ? this.readConcreteGp(s, rn, false) : null;
      const cb = is64 && op === 0 && op2 === 0 ? this.readConcreteGp(s, rm, false) : null;
      if (ca !== null && cb !== null && ca === cb) {
        this.writeGp(s, rd, res, is64, false, ca);
      } else {
        this.writeGp(s, rd, res, is64, false, null);
        if (ca !== null && cb !== null && rd !== 31) {
          s.conditionalGp[rd] = { cond: condHolds, t: ca, f: cb };
        }
      }
      return;
    }

    // 11. Data-processing 2-source (`udiv`, `sdiv`, `lsl`, `lsr`, `asr`, `ror`) — bits 30:29 must be 00
    if ((u & 0x7fe00000) === 0x1ac00000) {
      const is64 = (u >>> 31) === 1;
      const rm = (u >>> 16) & 0x1f;
      const opcode = (u >>> 10) & 0x3f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = is64 ? 64 : 32;
      const a = this.readGp(s, rn, is64);
      const b = this.readGp(s, rm, is64);
      const shMask = this.bvVal(bits - 1, bits);
      const sh = b.and(shMask);
      let res: BV;
      if (opcode === 0x02) res = this.ctx.If(b.eq(this.bvVal(0n, bits)), this.bvVal(0n, bits), a.udiv(b));
      else if (opcode === 0x03) res = this.ctx.If(b.eq(this.bvVal(0n, bits)), this.bvVal(0n, bits), a.sdiv(b));
      else if (opcode === 0x08) res = a.shl(sh);
      else if (opcode === 0x09) res = a.lshr(sh);
      else if (opcode === 0x0a) res = a.shr(sh);
      else if (opcode === 0x0b) res = a.lshr(sh).or(a.shl(this.bvVal(bits, bits).sub(sh)));
      else throw new Error(`Unsupported 2-source op 0x${opcode.toString(16)}`);
      this.writeGp(s, rd, res, is64, false, null);
      return;
    }

    // 12. Multiply (`mul`, `madd`, `msub`)
    if ((u & 0x7fe00000) === 0x1b000000) {
      const is64 = (u >>> 31) === 1;
      const rm = (u >>> 16) & 0x1f;
      const o0 = (u >>> 15) & 1;
      const ra = (u >>> 10) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const a = this.readGp(s, rn, is64);
      const b = this.readGp(s, rm, is64);
      const acc = this.readGp(s, ra, is64);
      const prod = a.mul(b);
      const res = o0 ? acc.sub(prod) : acc.add(prod);
      this.writeGp(s, rd, res, is64, false, null);
      return;
    }

    // 13. Load/Store Pair (`ldp`, `stp` — GP 32/64 & SIMD s/d/q)
    if ((u & 0x3a000000) === 0x28000000) {
      const opc = (u >>> 30) & 3;
      const isSimd = ((u >>> 26) & 1) === 1;
      const mode = (u >>> 23) & 3;
      const isLoad = ((u >>> 22) & 1) === 1;
      const imm7 = signExtNum((u >>> 15) & 0x7f, 7);
      const rt2 = (u >>> 10) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rt = u & 0x1f;
      const base = this.readConcreteGp(s, rn, true);
      if (base === null) throw new Error(`Symbolic base pointer in ldp/stp at 0x${s.pc.toString(16)}`);
      const elemBytes = isSimd ? (opc === 0 ? 4 : opc === 1 ? 8 : 16) : (opc === 2 ? 8 : 4);
      const off = BigInt(imm7 * elemBytes);
      const addr = mode === 1 ? base : base + off;
      if (isLoad) {
        const v1 = this.loadBytes(s, addr, elemBytes);
        const v2 = this.loadBytes(s, addr + BigInt(elemBytes), elemBytes);
        if (isSimd) {
          s.simd[rt] = elemBytes === 16 ? v1 : v1.zeroExt(128 - elemBytes * 8);
          s.simd[rt2] = elemBytes === 16 ? v2 : v2.zeroExt(128 - elemBytes * 8);
        } else {
          this.writeGp(s, rt, v1, elemBytes === 8, false, null);
          this.writeGp(s, rt2, v2, elemBytes === 8, false, null);
        }
      } else {
        if (isSimd) {
          const v1 = elemBytes === 16 ? s.simd[rt] : s.simd[rt].extract(elemBytes * 8 - 1, 0);
          const v2 = elemBytes === 16 ? s.simd[rt2] : s.simd[rt2].extract(elemBytes * 8 - 1, 0);
          this.storeBytes(s, addr, v1, elemBytes);
          this.storeBytes(s, addr + BigInt(elemBytes), v2, elemBytes);
        } else {
          this.storeBytes(s, addr, this.readGp(s, rt, elemBytes === 8), elemBytes);
          this.storeBytes(s, addr + BigInt(elemBytes), this.readGp(s, rt2, elemBytes === 8), elemBytes);
        }
      }
      if (mode === 1 || mode === 3) {
        const nextBase = base + off;
        this.writeGp(s, rn, this.bvVal(nextBase, 64), true, true, nextBase);
      }
      return;
    }

    // 14. Load/Store unsigned immediate (`ldr`, `str`, `ldrb`, `strb`, `ldrh`, `strh`, SIMD `ldr/str q/d/s`)
    if ((u & 0x3b000000) === 0x39000000) {
      const size = (u >>> 30) & 3;
      const isSimd = ((u >>> 26) & 1) === 1;
      const opc = (u >>> 22) & 3;
      const imm12 = (u >>> 10) & 0xfff;
      const rn = (u >>> 5) & 0x1f;
      const rt = u & 0x1f;
      const base = this.readConcreteGp(s, rn, true);
      const condBase = base === null && rn !== 31 ? s.conditionalGp[rn] : null;
      if (base === null && condBase === null) {
        throw new Error(`Symbolic base pointer in ldr/str at 0x${s.pc.toString(16)}`);
      }
      if (isSimd) {
        const isLoad = (opc & 1) === 1;
        const is128 = (opc & 2) !== 0 && size === 0;
        const nBytes = is128 ? 16 : 1 << size;
        const off = BigInt(imm12 * nBytes);
        if (isLoad) {
          let v: BV;
          if (base !== null) {
            v = this.loadBytes(s, base + off, nBytes);
          } else {
            const cp = condBase!;
            if (secretBranches && seenBranchOffsets && !seenBranchOffsets.has(s.pc)) {
              seenBranchOffsets.add(s.pc);
              secretBranches.push({ offset: s.pc, word: u, cond: cp.cond, pathCond: s.pathCond });
            }
            const vt = this.loadBytes(s, cp.t + off, nBytes);
            const vf = this.loadBytes(s, cp.f + off, nBytes);
            v = this.ctx.If(cp.cond, vt, vf);
          }
          s.simd[rt] = nBytes === 16 ? v : v.zeroExt(128 - nBytes * 8);
        } else {
          if (base === null) throw new Error(`Symbolic base pointer in SIMD str at 0x${s.pc.toString(16)}`);
          const v = nBytes === 16 ? s.simd[rt] : s.simd[rt].extract(nBytes * 8 - 1, 0);
          this.storeBytes(s, base + off, v, nBytes);
        }
      } else {
        const nBytes = 1 << size;
        const off = BigInt(imm12 * nBytes);
        const isLoad = opc !== 0;
        if (isLoad) {
          let raw: BV;
          let cLoad: bigint | null = null;
          if (base !== null) {
            const addr = base + off;
            raw = this.loadBytes(s, addr, nBytes);
            cLoad = this.loadConcreteStack(s, addr, nBytes);
          } else {
            const cp = condBase!;
            if (secretBranches && seenBranchOffsets && !seenBranchOffsets.has(s.pc)) {
              seenBranchOffsets.add(s.pc);
              secretBranches.push({ offset: s.pc, word: u, cond: cp.cond, pathCond: s.pathCond });
            }
            const vt = this.loadBytes(s, cp.t + off, nBytes);
            const vf = this.loadBytes(s, cp.f + off, nBytes);
            raw = this.ctx.If(cp.cond, vt, vf);
          }
          const is64 = size === 3 || opc === 2;
          const targetBits = is64 ? 64 : 32;
          const signed = opc >= 2;
          const ext = nBytes * 8 < targetBits
            ? (signed ? raw.signExt(targetBits - nBytes * 8) : raw.zeroExt(targetBits - nBytes * 8))
            : raw;
          if (cLoad !== null && signed && nBytes * 8 < targetBits) {
            const signBit = 1n << BigInt(nBytes * 8 - 1);
            if ((cLoad & signBit) !== 0n) {
              const mask = (1n << BigInt(targetBits)) - 1n;
              cLoad = (cLoad | (~((1n << BigInt(nBytes * 8)) - 1n))) & mask;
            }
          }
          this.writeGp(s, rt, ext, is64, false, cLoad);
        } else {
          if (base === null) throw new Error(`Symbolic base pointer in str at 0x${s.pc.toString(16)}`);
          const addr = base + off;
          const val = this.readGp(s, rt, size === 3);
          const slice = nBytes * 8 < val.size() ? val.extract(nBytes * 8 - 1, 0) : val;
          const cStore = this.readConcreteGp(s, rt, false);
          this.storeBytes(s, addr, slice, nBytes, cStore);
        }
      }
      return;
    }

    // 14b. Load/Store register offset (`ldrb/ldrh/ldr/strb/strh/str rt, [rn, rm{, lsl/uxtw/sxtw}]`)
    if (((u & 0x3b200c00) >>> 0) === 0x38200800) {
      const size = (u >>> 30) & 3;
      const isSimd = ((u >>> 26) & 1) === 1;
      const opc = (u >>> 22) & 3;
      const rm = (u >>> 16) & 0x1f;
      const option = (u >>> 13) & 7;
      const sBit = (u >>> 12) & 1;
      const rn = (u >>> 5) & 0x1f;
      const rt = u & 0x1f;
      const base = this.readConcreteGp(s, rn, true);
      const idxRaw = this.readConcreteGp(s, rm, false);
      if (base === null || idxRaw === null) {
        throw new Error(`Symbolic base or index in register-offset ldr/str at 0x${s.pc.toString(16)}`);
      }
      const nBytes = isSimd ? ((opc & 2) !== 0 && size === 0 ? 16 : 1 << size) : 1 << size;
      const scale = sBit ? (nBytes === 16 ? 4 : size) : 0;
      let idx = idxRaw;
      if (option === 2) idx = mask32(idx); // uxtw
      else if (option === 6) idx = BigInt.asIntN(32, idx); // sxtw
      const addr = base + (idx << BigInt(scale));
      if (isSimd) {
        const isLoad = (opc & 1) === 1;
        if (isLoad) {
          const v = this.loadBytes(s, addr, nBytes);
          s.simd[rt] = nBytes === 16 ? v : v.zeroExt(128 - nBytes * 8);
        } else {
          const v = nBytes === 16 ? s.simd[rt] : s.simd[rt].extract(nBytes * 8 - 1, 0);
          this.storeBytes(s, addr, v, nBytes);
        }
      } else {
        const isLoad = opc !== 0;
        if (isLoad) {
          const raw = this.loadBytes(s, addr, nBytes);
          const is64 = size === 3 || opc === 2;
          const targetBits = is64 ? 64 : 32;
          const signed = opc >= 2;
          const ext = nBytes * 8 < targetBits
            ? (signed ? raw.signExt(targetBits - nBytes * 8) : raw.zeroExt(targetBits - nBytes * 8))
            : raw;
          this.writeGp(s, rt, ext, is64, false, this.loadConcreteStack(s, addr, nBytes));
        } else {
          const val = this.readGp(s, rt, size === 3);
          const slice = nBytes * 8 < val.size() ? val.extract(nBytes * 8 - 1, 0) : val;
          this.storeBytes(s, addr, slice, nBytes, this.readConcreteGp(s, rt, false));
        }
      }
      return;
    }

    // 14c. Load/Store unscaled immediate (`ldur`, `stur`) & pre/post-indexed (`ldr/str` imm9)
    if (((u & 0x3b200000) >>> 0) === 0x38000000) {
      const mode = (u >>> 10) & 3;
      if (mode === 0 || mode === 1 || mode === 3) {
        const size = (u >>> 30) & 3;
        const isSimd = ((u >>> 26) & 1) === 1;
        const opc = (u >>> 22) & 3;
        const imm9 = signExtNum((u >>> 12) & 0x1ff, 9);
        const rn = (u >>> 5) & 0x1f;
        const rt = u & 0x1f;
        const base = this.readConcreteGp(s, rn, true);
        if (base === null) throw new Error(`Symbolic base pointer in ldur/stur at 0x${s.pc.toString(16)}`);
        const addr = mode === 1 ? base : base + BigInt(imm9);
        if (isSimd) {
          const isLoad = (opc & 1) === 1;
          const is128 = (opc & 2) !== 0 && size === 0;
          const nBytes = is128 ? 16 : 1 << size;
          if (isLoad) {
            const v = this.loadBytes(s, addr, nBytes);
            s.simd[rt] = nBytes === 16 ? v : v.zeroExt(128 - nBytes * 8);
          } else {
            const v = nBytes === 16 ? s.simd[rt] : s.simd[rt].extract(nBytes * 8 - 1, 0);
            this.storeBytes(s, addr, v, nBytes);
          }
        } else {
          const nBytes = 1 << size;
          const isLoad = opc !== 0;
          if (isLoad) {
            const raw = this.loadBytes(s, addr, nBytes);
            const is64 = size === 3 || opc === 2;
            const targetBits = is64 ? 64 : 32;
            const signed = opc >= 2;
            const ext = nBytes * 8 < targetBits
              ? (signed ? raw.signExt(targetBits - nBytes * 8) : raw.zeroExt(targetBits - nBytes * 8))
              : raw;
            let cLoad = this.loadConcreteStack(s, addr, nBytes);
            if (cLoad !== null && signed && nBytes * 8 < targetBits) {
              const signBit = 1n << BigInt(nBytes * 8 - 1);
              if ((cLoad & signBit) !== 0n) {
                const mask = (1n << BigInt(targetBits)) - 1n;
                cLoad = (cLoad | (~((1n << BigInt(nBytes * 8)) - 1n))) & mask;
              }
            }
            this.writeGp(s, rt, ext, is64, false, cLoad);
          } else {
            const val = this.readGp(s, rt, size === 3);
            const slice = nBytes * 8 < val.size() ? val.extract(nBytes * 8 - 1, 0) : val;
            const cStore = this.readConcreteGp(s, rt, false);
            this.storeBytes(s, addr, slice, nBytes, cStore);
          }
        }
        if (mode === 1 || mode === 3) {
          const newBase = base + BigInt(imm9);
          this.writeGp(s, rn, this.bvVal(newBase, 64), true, true, newBase);
        }
        return;
      }
    }

    // 15. `fmov` GP <-> SIMD scalar
    if (((u & 0x7f3efc00) >>> 0) === 0x1e260000) {
      const sf = (u >>> 31) & 1;
      const ftype = (u >>> 22) & 3;
      const opcode = (u >>> 16) & 7;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = ftype === 0 ? 32 : 64;
      if (opcode === 6) {
        // SIMD -> GP
        const v = s.simd[rn].extract(bits - 1, 0);
        this.writeGp(s, rd, v, sf === 1, false, null);
      } else if (opcode === 7) {
        // GP -> SIMD (zero-extended to 128)
        const v = this.readGp(s, rn, bits === 64);
        s.simd[rd] = v.zeroExt(128 - bits);
      }
      return;
    }

    // 16. FEAT_SHA3 `xar.2d vd, vn, vm, #imm6`
    if (((u & 0xffe00000) >>> 0) === 0xce800000) {
      const rm = (u >>> 16) & 0x1f;
      const imm6 = (u >>> 10) & 0x3f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const x = s.simd[rn].xor(s.simd[rm]);
      const lo = this.applyShift(x.extract(63, 0), 3, imm6, 64);
      const hi = this.applyShift(x.extract(127, 64), 3, imm6, 64);
      s.simd[rd] = this.ctx.Concat(hi, lo);
      return;
    }

    // 17. FEAT_SHA3 `eor3.16b vd, vn, vm, va`
    if (((u & 0xffe08000) >>> 0) === 0xce000000) {
      const rm = (u >>> 16) & 0x1f;
      const ra = (u >>> 10) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      s.simd[rd] = s.simd[rn].xor(s.simd[rm]).xor(s.simd[ra]);
      return;
    }

    // 17b. FEAT_SHA3 `bcax.16b vd, vn, vm, va` -> vd = vn ^ (vm & ~va)
    if (((u & 0xffe08000) >>> 0) === 0xce200000) {
      const rm = (u >>> 16) & 0x1f;
      const ra = (u >>> 10) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      s.simd[rd] = s.simd[rn].xor(s.simd[rm].and(s.simd[ra].not()));
      return;
    }

    // 17c. FEAT_SHA3 `rax1.2d vd, vn, vm` -> each 64b lane = vn ^ ROL64(vm, 1)
    if (((u & 0xffe0fc00) >>> 0) === 0xce608c00) {
      const rm = (u >>> 16) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const loM = s.simd[rm].extract(63, 0);
      const hiM = s.simd[rm].extract(127, 64);
      const rolLo = this.applyShift(loM, 3, 63, 64);
      const rolHi = this.applyShift(hiM, 3, 63, 64);
      const lo = s.simd[rn].extract(63, 0).xor(rolLo);
      const hi = s.simd[rn].extract(127, 64).xor(rolHi);
      s.simd[rd] = this.ctx.Concat(hi, lo);
      return;
    }

    // 17d. NEON 3-same `add` / `sub` (`add.16b/8h/4s/2d`, `sub.16b/8h/4s/2d`)
    if (((u & 0x9f20fc00) >>> 0) === 0x0e208400) {
      const q = (u >>> 30) & 1;
      const uBit = (u >>> 29) & 1;
      const sz = (u >>> 22) & 3;
      const rm = (u >>> 16) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const laneBits = 8 << sz;
      const totalBits = q ? 128 : 64;
      const lanes = totalBits / laneBits;
      const parts: BV[] = [];
      for (let i = 0; i < lanes; i++) {
        const lo = i * laneBits;
        const hi = lo + laneBits - 1;
        const a = s.simd[rn].extract(hi, lo);
        const b = s.simd[rm].extract(hi, lo);
        parts.push(uBit ? a.sub(b) : a.add(b));
      }
      const joined = this.ctx.Concat(...parts.reverse());
      s.simd[rd] = totalBits === 128 ? joined : joined.zeroExt(64);
      return;
    }

    // 17e. NEON `sli` shift left & insert (`sli.16b/8h/4s/2d`)
    if (((u & 0xbf80fc00) >>> 0) === 0x2f005400) {
      const q = (u >>> 30) & 1;
      const immh = (u >>> 19) & 0xf;
      const immb = (u >>> 16) & 7;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const imm7 = (immh << 3) | immb;
      let esize = 64;
      let shift = 0;
      if (immh >= 8) { esize = 64; shift = imm7 - 64; }
      else if (immh >= 4) { esize = 32; shift = imm7 - 32; }
      else if (immh >= 2) { esize = 16; shift = imm7 - 16; }
      else { esize = 8; shift = imm7 - 8; }
      const totalBits = q ? 128 : 64;
      const lanes = totalBits / esize;
      const shBv = this.bvVal(shift, esize);
      const keepMask = shift === 0 ? this.bvVal(0n, esize) : this.bvVal((1n << BigInt(shift)) - 1n, esize);
      const parts: BV[] = [];
      for (let i = 0; i < lanes; i++) {
        const lo = i * esize;
        const hi = lo + esize - 1;
        const src = s.simd[rn].extract(hi, lo);
        const dst = s.simd[rd].extract(hi, lo);
        parts.push(dst.and(keepMask).or(src.shl(shBv)));
      }
      const joined = this.ctx.Concat(...parts.reverse());
      s.simd[rd] = totalBits === 128 ? joined : joined.zeroExt(64);
      return;
    }

    // 18. NEON 3-same bitwise (`and`, `bic`, `orr`, `orn`, `eor`, `bsl`, `bit`, `bif`)
    if ((u & 0x9f20fc00) === 0x0e201c00) {
      const q = (u >>> 30) & 1;
      const uBit = (u >>> 29) & 1;
      const sz = (u >>> 22) & 3;
      const rm = (u >>> 16) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const width = q ? 128 : 64;
      const a = q ? s.simd[rn] : s.simd[rn].extract(63, 0);
      const b = q ? s.simd[rm] : s.simd[rm].extract(63, 0);
      const d = q ? s.simd[rd] : s.simd[rd].extract(63, 0);
      let res: BV;
      if (uBit === 0) {
        if (sz === 0) res = a.and(b); // and
        else if (sz === 1) res = a.and(b.not()); // bic
        else if (sz === 2) res = a.or(b); // orr / mov
        else res = a.or(b.not()); // orn
      } else {
        if (sz === 0) res = a.xor(b); // eor
        else if (sz === 1) res = a.and(d).or(b.and(d.not())); // bsl: d ? a : b
        else if (sz === 2) res = a.and(b).or(d.and(b.not())); // bit: b ? a : d
        else res = d.and(b).or(a.and(b.not())); // bif: b ? d : a
      }
      s.simd[rd] = width === 128 ? res : res.zeroExt(64);
      return;
    }

    // 19. NEON `cmeq` 3-same
    if ((u & 0xbf20fc00) === 0x2e208c00) {
      const q = (u >>> 30) & 1;
      const sz = (u >>> 22) & 3;
      const rm = (u >>> 16) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const laneBits = 8 << sz;
      const totalBits = q ? 128 : 64;
      const lanes = totalBits / laneBits;
      const allOnes = this.bvVal((1n << BigInt(laneBits)) - 1n, laneBits);
      const allZeros = this.bvVal(0n, laneBits);
      const parts: BV[] = [];
      for (let i = 0; i < lanes; i++) {
        const lo = i * laneBits;
        const hi = lo + laneBits - 1;
        parts.push(this.ctx.If(s.simd[rn].extract(hi, lo).eq(s.simd[rm].extract(hi, lo)), allOnes, allZeros));
      }
      const joined = this.ctx.Concat(...parts.reverse());
      s.simd[rd] = totalBits === 128 ? joined : joined.zeroExt(64);
      return;
    }

    // 20. NEON `ext.16b` / `ext.8b`
    if ((u & 0xbfe08400) === 0x2e000000) {
      const q = (u >>> 30) & 1;
      const rm = (u >>> 16) & 0x1f;
      const imm4 = (u >>> 11) & 0xf;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const bits = q ? 128 : 64;
      const loVec = q ? s.simd[rn] : s.simd[rn].extract(63, 0);
      const hiVec = q ? s.simd[rm] : s.simd[rm].extract(63, 0);
      const cat = this.ctx.Concat(hiVec, loVec);
      const shiftBits = imm4 * 8;
      const res = cat.extract(shiftBits + bits - 1, shiftBits);
      s.simd[rd] = bits === 128 ? res : res.zeroExt(64);
      return;
    }

    // 21. NEON `umaxv` across vector
    if ((u & 0xbf3ffc00) === 0x2e30a800) {
      const q = (u >>> 30) & 1;
      const sz = (u >>> 22) & 3;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const laneBits = 8 << sz;
      const totalBits = q ? 128 : 64;
      const lanes = totalBits / laneBits;
      let acc = s.simd[rn].extract(laneBits - 1, 0);
      for (let i = 1; i < lanes; i++) {
        const lane = s.simd[rn].extract(i * laneBits + laneBits - 1, i * laneBits);
        acc = this.ctx.If(lane.ugt(acc), lane, acc);
      }
      s.simd[rd] = acc.zeroExt(128 - laneBits);
      return;
    }

    // 22. NEON `dup` general (`dup.4s vd, wn`) & `dup` element (`dup.2d vd, vn.d[idx]`)
    if ((u & 0xbfe0fc00) === 0x0e000c00) {
      const q = (u >>> 30) & 1;
      const imm5 = (u >>> 16) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const laneBits = (imm5 & 1) ? 8 : (imm5 & 2) ? 16 : (imm5 & 4) ? 32 : 64;
      const totalBits = q ? 128 : 64;
      const lanes = totalBits / laneBits;
      const elem = this.readGp(s, rn, laneBits === 64).extract(laneBits - 1, 0);
      const joined = this.ctx.Concat(...Array.from({ length: lanes }, () => elem));
      s.simd[rd] = totalBits === 128 ? joined : joined.zeroExt(64);
      return;
    }
    if ((u & 0xbfe0fc00) === 0x0e000400) {
      const q = (u >>> 30) & 1;
      const imm5 = (u >>> 16) & 0x1f;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const laneBits = (imm5 & 1) ? 8 : (imm5 & 2) ? 16 : (imm5 & 4) ? 32 : 64;
      const laneIdx = (imm5 & 1) ? (imm5 >>> 1) : (imm5 & 2) ? (imm5 >>> 2) : (imm5 & 4) ? (imm5 >>> 3) : (imm5 >>> 4);
      const totalBits = q ? 128 : 64;
      const lanes = totalBits / laneBits;
      const elem = s.simd[rn].extract(laneIdx * laneBits + laneBits - 1, laneIdx * laneBits);
      const joined = this.ctx.Concat(...Array.from({ length: lanes }, () => elem));
      s.simd[rd] = totalBits === 128 ? joined : joined.zeroExt(64);
      return;
    }

    // 23. NEON `ushll`/`ushll2`/`sshll`/`sshll2`
    if ((u & 0x9f80fc00) === 0x0f00a400) {
      const q = (u >>> 30) & 1;
      const uBit = (u >>> 29) & 1;
      const immh = (u >>> 19) & 0xf;
      const immb = (u >>> 16) & 7;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      let esize = 8;
      let shift = 0;
      if (immh === 1) { esize = 8; shift = immb; }
      else if (immh >= 2 && immh < 4) { esize = 16; shift = ((immh - 2) << 3) | immb; }
      else if (immh >= 4 && immh < 8) { esize = 32; shift = ((immh - 4) << 3) | immb; }
      else throw new Error(`Unsupported ushll immh=${immh}`);
      const dsize = esize * 2;
      const lanes = 64 / esize;
      const baseOff = q ? 64 : 0;
      const parts: BV[] = [];
      for (let i = 0; i < lanes; i++) {
        const lo = baseOff + i * esize;
        const elem = s.simd[rn].extract(lo + esize - 1, lo);
        const wide = uBit ? elem.zeroExt(esize) : elem.signExt(esize);
        parts.push(shift ? wide.shl(this.bvVal(shift, dsize)) : wide);
      }
      s.simd[rd] = this.ctx.Concat(...parts.reverse());
      return;
    }

    // 24. NEON `ushr` & `shl` by immediate
    if ((u & 0xbf80fc00) === 0x2f000400 || (u & 0xbf80fc00) === 0x0f005400) {
      const isShl = ((u >>> 10) & 0x3f) === 0x15;
      const q = (u >>> 30) & 1;
      const immh = (u >>> 19) & 0xf;
      const immb = (u >>> 16) & 7;
      const rn = (u >>> 5) & 0x1f;
      const rd = u & 0x1f;
      const imm7 = (immh << 3) | immb;
      let esize = 64;
      let shift = 0;
      if (immh >= 8) { esize = 64; shift = isShl ? imm7 - 64 : 128 - imm7; }
      else if (immh >= 4) { esize = 32; shift = isShl ? imm7 - 32 : 64 - imm7; }
      else if (immh >= 2) { esize = 16; shift = isShl ? imm7 - 16 : 32 - imm7; }
      else { esize = 8; shift = isShl ? imm7 - 8 : 16 - imm7; }
      const totalBits = q ? 128 : 64;
      const lanes = totalBits / esize;
      const shBv = this.bvVal(shift, esize);
      const parts: BV[] = [];
      for (let i = 0; i < lanes; i++) {
        const lo = i * esize;
        const lane = s.simd[rn].extract(lo + esize - 1, lo);
        parts.push(isShl ? lane.shl(shBv) : lane.lshr(shBv));
      }
      const joined = this.ctx.Concat(...parts.reverse());
      s.simd[rd] = totalBits === 128 ? joined : joined.zeroExt(64);
      return;
    }

    const dec = decodeArm64Word(u, s.pc);
    throw new Error(`Unsupported ARM64 instruction at 0x${s.pc.toString(16)}: ${dec.text} (0x${dec.hex})`);
  }
}

function makeInitialState(
  ctx: Z3Ctx,
  abi: ProofAbi,
  syms: {
    gpIn: BV[];
    simdIn: BV[];
    inMem: BV[];
    outMem: BV[];
    auxMem: BV[];
  },
  x2IsBuf = false,
): SymState {
  const zero64 = ctx.BitVec.val(0n, 64);
  const zero128 = ctx.BitVec.val(0n, 128);
  const gp: BV[] = Array.from({ length: 32 }, () => zero64);
  const concreteGp: (bigint | null)[] = Array.from({ length: 32 }, () => 0n);

  if (abi === 'scalar') {
    for (let i = 0; i < 6; i++) {
      gp[i] = syms.gpIn[i];
      concreteGp[i] = null;
    }
    gp[31] = ctx.BitVec.val(SP_TOP, 64);
    concreteGp[31] = SP_TOP;
  } else if (abi === 'neon') {
    gp[31] = ctx.BitVec.val(SP_TOP, 64);
    concreteGp[31] = SP_TOP;
  } else {
    // mem64: x0 = IN_BASE, x1 = OUT_BASE, x2 = AUX_BASE (if x2IsBuf) or symbolic, x3 symbolic, sp = SP_TOP
    gp[0] = ctx.BitVec.val(IN_BASE, 64);
    concreteGp[0] = IN_BASE;
    gp[1] = ctx.BitVec.val(OUT_BASE, 64);
    concreteGp[1] = OUT_BASE;
    if (x2IsBuf) {
      gp[2] = ctx.BitVec.val(AUX_BASE, 64);
      concreteGp[2] = AUX_BASE;
    } else {
      gp[2] = syms.gpIn[2];
      concreteGp[2] = null;
    }
    gp[3] = syms.gpIn[3];
    concreteGp[3] = null;
    gp[31] = ctx.BitVec.val(SP_TOP, 64);
    concreteGp[31] = SP_TOP;
  }

  const simd: BV[] = Array.from({ length: 32 }, () => zero128);
  if (abi === 'neon') {
    for (let i = 0; i < 4; i++) simd[i] = syms.simdIn[i];
  }

  const zeroByte = ctx.BitVec.val(0n, 8);
  return {
    pc: 0,
    steps: 0,
    gp,
    simd,
    flags: {
      N: ctx.Bool.val(false),
      Z: ctx.Bool.val(false),
      C: ctx.Bool.val(false),
      V: ctx.Bool.val(false),
    },
    inMem: syms.inMem.slice(),
    outMem: syms.outMem.slice(),
    auxMem: syms.auxMem.slice(),
    stackMem: Array.from({ length: SP_SIZE }, () => zeroByte),
    concreteStack: Array.from({ length: SP_SIZE }, () => 0),
    inWritten: new Set(),
    outWritten: new Set(),
    auxReadOffsets: new Set(),
    pathCond: ctx.Bool.val(true),
    concreteGp,
    conditionalGp: Array.from({ length: 32 }, () => null),
    concreteFlags: null,
  };
}

function mergePaths(ctx: Z3Ctx, paths: ExecPathResult[]): { retX0: BV; retV0: BV; inMem: BV[]; outMem: BV[] } {
  let retX0 = paths[0].retX0;
  let retV0 = paths[0].retV0;
  const inMem = paths[0].inMem.slice();
  const outMem = paths[0].outMem.slice();
  for (let p = 1; p < paths.length; p++) {
    const cond = paths[p].pathCond;
    retX0 = ctx.If(cond, paths[p].retX0, retX0);
    retV0 = ctx.If(cond, paths[p].retV0, retV0);
    for (let i = 0; i < BUF_SIZE; i++) {
      inMem[i] = ctx.If(cond, paths[p].inMem[i], inMem[i]);
      outMem[i] = ctx.If(cond, paths[p].outMem[i], outMem[i]);
    }
  }
  return { retX0, retV0, inMem, outMem };
}

function evalHex(model: Z3Model, expr: BV, nibbles: number): string {
  const v = model.eval(expr, true);
  if ('value' in v && typeof v.value === 'function') {
    const big = v.value() as bigint;
    return '0x' + big.toString(16).padStart(nibbles, '0');
  }
  return v.toString();
}

const ARM64_RET_WORD = 0xd65f03c0;

function makeFullSymbolicState(
  ctx: Z3Ctx,
  prefix: string,
  opts: { bindMemPtrs: boolean; x2IsBuf: boolean; zeroRegs?: number[] },
): { state: SymState; gpSym: BV[]; simdSym: BV[]; inMem: BV[]; outMem: BV[]; auxMem: BV[] } {
  const gpSym = Array.from({ length: 31 }, (_, i) => ctx.BitVec.const(`${prefix}_x${i}`, 64));
  const simdSym = Array.from({ length: 32 }, (_, i) => ctx.BitVec.const(`${prefix}_v${i}`, 128));
  const inMem = Array.from({ length: BUF_SIZE }, (_, i) => ctx.BitVec.const(`${prefix}_in_${i}`, 8));
  const outMem = Array.from({ length: BUF_SIZE }, (_, i) => ctx.BitVec.const(`${prefix}_out_${i}`, 8));
  const auxMem = Array.from({ length: BUF_SIZE }, (_, i) => ctx.BitVec.const(`${prefix}_aux_${i}`, 8));

  const gp: BV[] = [...gpSym, ctx.BitVec.val(SP_TOP, 64)];
  const concreteGp: (bigint | null)[] = Array.from({ length: 32 }, () => null);
  concreteGp[31] = SP_TOP;

  if (opts.bindMemPtrs) {
    gp[0] = ctx.BitVec.val(IN_BASE, 64);
    concreteGp[0] = IN_BASE;
    gp[1] = ctx.BitVec.val(OUT_BASE, 64);
    concreteGp[1] = OUT_BASE;
    if (opts.x2IsBuf) {
      gp[2] = ctx.BitVec.val(AUX_BASE, 64);
      concreteGp[2] = AUX_BASE;
    }
  }
  for (const r of opts.zeroRegs ?? []) {
    if (r >= 0 && r < 31) {
      gp[r] = ctx.BitVec.val(0n, 64);
      concreteGp[r] = 0n;
    }
  }

  const zeroByte = ctx.BitVec.val(0n, 8);
  const state: SymState = {
    pc: 0,
    steps: 0,
    gp,
    simd: simdSym.slice(),
    flags: {
      N: ctx.Bool.const(`${prefix}_flag_N`),
      Z: ctx.Bool.const(`${prefix}_flag_Z`),
      C: ctx.Bool.const(`${prefix}_flag_C`),
      V: ctx.Bool.const(`${prefix}_flag_V`),
    },
    inMem: inMem.slice(),
    outMem: outMem.slice(),
    auxMem: auxMem.slice(),
    stackMem: Array.from({ length: SP_SIZE }, () => zeroByte),
    concreteStack: Array.from({ length: SP_SIZE }, () => 0),
    inWritten: new Set(),
    outWritten: new Set(),
    auxReadOffsets: new Set(),
    pathCond: ctx.Bool.val(true),
    concreteGp,
    conditionalGp: Array.from({ length: 32 }, () => null),
    concreteFlags: null,
  };
  return { state, gpSym, simdSym, inMem, outMem, auxMem };
}

function buildSmt2Certificate(
  solver: { toSmtlib2: () => string },
  header: { abi: string; domain: string; res: string; elapsedMs: number; extra?: string },
): string | undefined {
  try {
    const rawSmt2 = solver.toSmtlib2();
    const bodyLines = rawSmt2.split('\n').filter((ln) => {
      const t = ln.trim();
      if (!t || t === ';') return false;
      if (t.startsWith('(set-info :status')) return false;
      if (t === '(check-sat)' || t === '(exit)') return false;
      return true;
    });
    return [
      '; FiniteLoop Studio — Portable SMT-LIB2 v2.6 Proof Certificate',
      `; ABI: ${header.abi}${header.extra ? ` | ${header.extra}` : ''}`,
      `; Domain: ${header.domain}`,
      `; Z3-Wasm result: ${header.res} (${header.elapsedMs.toFixed(1)} ms)`,
      `; Independent replay: bitwuzla cert.smt2  (or: z3 cert.smt2 / cvc5 cert.smt2)`,
      '(set-logic QF_BV)',
      ...bodyLines,
      '(check-sat)',
      '(exit)',
      '',
    ].join('\n');
  } catch {
    return undefined;
  }
}

function collectStateDiffs(
  ctx: Z3Ctx,
  base: ExecPathResult,
  cand: ExecPathResult,
  opts: { skipGpRegs?: Set<number>; checkFlags?: boolean; checkInMem?: boolean; checkOutMem?: boolean },
): { diffs: Z3Bool[]; labels: string[] } {
  const diffs: Z3Bool[] = [];
  const labels: string[] = [];
  const skip = opts.skipGpRegs ?? new Set<number>();

  for (let r = 0; r < 31; r++) {
    if (skip.has(r)) continue;
    if (base.gp[r] !== cand.gp[r]) {
      diffs.push(base.gp[r].neq(cand.gp[r]));
      labels.push(`x${r}`);
    }
  }
  for (let v = 0; v < 32; v++) {
    if (base.simd[v] !== cand.simd[v]) {
      diffs.push(base.simd[v].neq(cand.simd[v]));
      labels.push(`v${v}`);
    }
  }
  if (opts.checkFlags) {
    if (base.flags.N !== cand.flags.N) {
      diffs.push(ctx.Xor(base.flags.N, cand.flags.N));
      labels.push('flag.N');
    }
    if (base.flags.Z !== cand.flags.Z) {
      diffs.push(ctx.Xor(base.flags.Z, cand.flags.Z));
      labels.push('flag.Z');
    }
    if (base.flags.C !== cand.flags.C) {
      diffs.push(ctx.Xor(base.flags.C, cand.flags.C));
      labels.push('flag.C');
    }
    if (base.flags.V !== cand.flags.V) {
      diffs.push(ctx.Xor(base.flags.V, cand.flags.V));
      labels.push('flag.V');
    }
  }
  if (opts.checkInMem) {
    for (let i = 0; i < BUF_SIZE; i++) {
      if (base.inMem[i] !== cand.inMem[i]) {
        diffs.push(base.inMem[i].neq(cand.inMem[i]));
        labels.push(`in[${i}]`);
      }
    }
  }
  if (opts.checkOutMem) {
    for (let i = 0; i < BUF_SIZE; i++) {
      if (base.outMem[i] !== cand.outMem[i]) {
        diffs.push(base.outMem[i].neq(cand.outMem[i]));
        labels.push(`out[${i}]`);
      }
    }
  }
  return { diffs, labels };
}

function hasAnyMemOp(words: number[]): boolean {
  for (const w of words) {
    const dec = decodeArm64Word(w >>> 0, 0);
    if (
      dec.mnemonic.startsWith('ldr') ||
      dec.mnemonic.startsWith('str') ||
      dec.mnemonic === 'ldp' ||
      dec.mnemonic === 'stp' ||
      dec.mnemonic.startsWith('ldur') ||
      dec.mnemonic.startsWith('stur')
    ) {
      return true;
    }
  }
  return false;
}

async function proveRegionEquivalence(params: {
  baselineWords: number[];
  candidateWords: number[];
  inRw: boolean;
  x2IsBuf: boolean;
  t0: number;
}): Promise<ProofResult> {
  const { baselineWords, candidateWords, x2IsBuf, t0 } = params;
  const stripTrailingRet = (ws: number[]) =>
    ws.length > 0 && (ws[ws.length - 1] >>> 0) === ARM64_RET_WORD ? ws.slice(0, -1) : ws.slice();
  const baseBody = stripTrailingRet(baselineWords);
  const candBody = stripTrailingRet(candidateWords);
  if (baseBody.length === 0 || candBody.length === 0) {
    return {
      status: 'ERROR',
      abi: 'region',
      domain: 'Straight-line region',
      elapsedMs: performance.now() - t0,
      z3Result: 'n/a',
      summary: 'Region slice is empty.',
      details: [],
      baselinePaths: 0,
      candidatePaths: 0,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  }

  try {
    const z3 = await initZ3Wasm();
    const ctx = z3.Context('finiteloop');
    const bindMemPtrs = hasAnyMemOp(baseBody) || hasAnyMemOp(candBody);
    const lifter = new Arm64Z3Lifter(ctx, 'region', true, x2IsBuf);

    const init = makeFullSymbolicState(ctx, 'reg', { bindMemPtrs, x2IsBuf });
    const baseState = cloneState(init.state, 0, ctx.Bool.val(true));
    const candState = cloneState(init.state, 0, ctx.Bool.val(true));

    const baseLift = await lifter.liftProgram([...baseBody, ARM64_RET_WORD], baseState);
    const candLift = await lifter.liftProgram([...candBody, ARM64_RET_WORD], candState);

    if (baseLift.paths.length !== 1 || candLift.paths.length !== 1) {
      return {
        status: 'UNSUPPORTED',
        abi: 'region',
        domain: 'Straight-line region (all GP+SIMD+flags+mem)',
        elapsedMs: performance.now() - t0,
        z3Result: 'n/a',
        summary: 'Region verifier requires branch-free straight-line basic blocks (1 path per side).',
        details: [`Observed paths: baseline=${baseLift.paths.length}, candidate=${candLift.paths.length}.`],
        baselinePaths: baseLift.paths.length,
        candidatePaths: candLift.paths.length,
        secretBranches: [],
        baselineSpBalanced: baseLift.paths.every((p) => p.spBalanced),
        candidateSpBalanced: candLift.paths.every((p) => p.spBalanced),
      };
    }

    const bRes = baseLift.paths[0];
    const cRes = candLift.paths[0];
    if (!bRes.spBalanced || !cRes.spBalanced) {
      return {
        status: 'COUNTEREXAMPLE',
        abi: 'region',
        domain: 'Straight-line region (all GP+SIMD+flags+mem)',
        elapsedMs: performance.now() - t0,
        z3Result: 'sat',
        summary: 'Stack pointer imbalance across straight-line region.',
        details: [`Baseline SP balanced=${bRes.spBalanced}, Candidate SP balanced=${cRes.spBalanced}.`],
        baselinePaths: 1,
        candidatePaths: 1,
        secretBranches: [],
        baselineSpBalanced: bRes.spBalanced,
        candidateSpBalanced: cRes.spBalanced,
      };
    }

    const { diffs, labels } = collectStateDiffs(ctx, bRes, cRes, {
      checkFlags: true,
      checkInMem: true,
      checkOutMem: true,
    });

    const domain = bindMemPtrs
      ? 'Full machine state (x0..x30 + v0..v31 + NZCV + 64B buffers)'
      : 'Full register state (x0..x30 + v0..v31 + NZCV)';

    const solver = new ctx.Solver();
    solver.set('timeout', 15000);
    if (diffs.length > 0) {
      solver.add(diffs.length === 1 ? diffs[0] : ctx.Or(...diffs));
    } else {
      solver.add(ctx.Bool.val(false));
    }

    const res = await solver.check();
    const elapsedMs = performance.now() - t0;
    const smt2Certificate = buildSmt2Certificate(solver, {
      abi: 'region',
      domain,
      res,
      elapsedMs,
      extra: `checked=${labels.length} state outputs`,
    });

    if (res === 'unsat') {
      return {
        status: 'PROVED',
        abi: 'region',
        domain,
        elapsedMs,
        z3Result: 'unsat',
        summary: `Straight-Line Region Formally Proved Bit-Exact Equivalent (UNSAT, ${labels.length} outputs checked)`,
        details: [
          `Proved identical output across every modified GP register, SIMD register, NZCV flag, and memory byte (${labels.join(', ') || 'syntactically identical'}).`,
          'Relocation-safe straight-line region proof: drop-in valid inside larger non-leaf functions.',
        ],
        baselinePaths: 1,
        candidatePaths: 1,
        secretBranches: [],
        baselineSpBalanced: true,
        candidateSpBalanced: true,
        smt2Certificate,
        smt2Logic: smt2Certificate ? 'QF_BV' : undefined,
      };
    }

    if (res === 'sat') {
      const model = solver.model();
      const inputs: CounterexampleField[] = [];
      for (let v = 0; v < 4; v++) {
        if (bRes.simd[v] !== init.simdSym[v] || cRes.simd[v] !== init.simdSym[v]) {
          inputs.push({ label: `v${v}`, value: evalHex(model, init.simdSym[v], 32) });
        }
      }
      for (let r = 0; r < 6; r++) {
        if (!bindMemPtrs || r >= 3) {
          const val = evalHex(model, init.gpSym[r], 16);
          if (val !== '0x0000000000000000') inputs.push({ label: `x${r}`, value: val });
        }
      }
      let baselineOut = 'diverged';
      let candidateOut = 'diverged';
      for (let v = 0; v < 32; v++) {
        if (bRes.simd[v] !== cRes.simd[v]) {
          const bv = evalHex(model, bRes.simd[v], 32);
          const cv = evalHex(model, cRes.simd[v], 32);
          if (bv !== cv) {
            baselineOut = `v${v} = ${bv}`;
            candidateOut = `v${v} = ${cv}`;
            break;
          }
        }
      }
      if (baselineOut === 'diverged') {
        for (let r = 0; r < 31; r++) {
          if (bRes.gp[r] !== cRes.gp[r]) {
            const bv = evalHex(model, bRes.gp[r], 16);
            const cv = evalHex(model, cRes.gp[r], 16);
            if (bv !== cv) {
              baselineOut = `x${r} = ${bv}`;
              candidateOut = `x${r} = ${cv}`;
              break;
            }
          }
        }
      }
      return {
        status: 'COUNTEREXAMPLE',
        abi: 'region',
        domain,
        elapsedMs,
        z3Result: 'sat',
        summary: `Straight-Line Region Disproved! Z3-Wasm synthesized a concrete counterexample (SAT).`,
        details: [`State divergence found across checked outputs (${labels.join(', ')}).`],
        counterexample: { inputs, baselineOut, candidateOut },
        baselinePaths: 1,
        candidatePaths: 1,
        secretBranches: [],
        baselineSpBalanced: true,
        candidateSpBalanced: true,
        smt2Certificate,
        smt2Logic: smt2Certificate ? 'QF_BV' : undefined,
      };
    }

    return {
      status: 'ERROR',
      abi: 'region',
      domain,
      elapsedMs,
      z3Result: 'unknown',
      summary: 'Z3-Wasm returned unknown / timeout on straight-line region.',
      details: [],
      baselinePaths: 1,
      candidatePaths: 1,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  } catch (err) {
    return {
      status: 'UNSUPPORTED',
      abi: 'region',
      domain: 'Straight-line region',
      elapsedMs: performance.now() - t0,
      z3Result: 'n/a',
      summary: err instanceof Error ? err.message : String(err),
      details: ['Region prover strictly rejects unsupported opcodes rather than risking unsound UNSAT.'],
      baselinePaths: 0,
      candidatePaths: 0,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  }
}

async function proveLoopInduction(params: {
  baselineWords: number[];
  candidateWords: number[];
  inRw: boolean;
  x2IsBuf: boolean;
  t0: number;
}): Promise<ProofResult> {
  const { baselineWords, candidateWords, inRw, x2IsBuf, t0 } = params;
  const bLoop = parseFixedTripLoop(baselineWords);
  const cLoop = parseFixedTripLoop(candidateWords);

  if (!bLoop || !cLoop) {
    return {
      status: 'UNSUPPORTED',
      abi: 'loop_ind',
      domain: 'Fixed-trip lockstep loop induction',
      elapsedMs: performance.now() - t0,
      z3Result: 'n/a',
      summary: !bLoop
        ? 'Baseline does not match a canonical single-latch fixed-trip countdown loop.'
        : 'Candidate does not match a canonical single-latch fixed-trip countdown loop.',
      details: [
        'Requires canonical prologue (`mov wCtr, #K`), branch-free body, and latch (`subs wCtr, wCtr, #1; b.ne` or `sub; cbnz`).',
      ],
      baselinePaths: 0,
      candidatePaths: 0,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  }

  const g = gcdInt(bLoop.tripCount, cLoop.tripCount);
  const kB = bLoop.tripCount / g;
  const kC = cLoop.tripCount / g;
  if (kB > 16 || kC > 16) {
    return {
      status: 'UNSUPPORTED',
      abi: 'loop_ind',
      domain: `Loop induction (K=${bLoop.tripCount} vs ${cLoop.tripCount})`,
      elapsedMs: performance.now() - t0,
      z3Result: 'n/a',
      summary: `Unroll grouping ratio (${kB}x vs ${kC}x) exceeds safe browser macro-step cap (16x).`,
      details: [],
      baselinePaths: 0,
      candidatePaths: 0,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  }

  const domain =
    kB === 1 && kC === 1
      ? `O(1) lockstep induction over K=${bLoop.tripCount} rounds${x2IsBuf ? ' + RO x2 table' : ''}`
      : `O(1) gcd-grouped induction: K=${bLoop.tripCount} vs ${cLoop.tripCount} (gcd=${g}, ${kB}× vs ${kC}× step)${x2IsBuf ? ' + RO x2 table' : ''}`;

  try {
    const z3 = await initZ3Wasm();
    const ctx = z3.Context('finiteloop');
    const lifter = new Arm64Z3Lifter(ctx, 'loop_ind', inRw, x2IsBuf);
    const skipCtr = new Set<number>([bLoop.ctrReg, cLoop.ctrReg]);
    const obligations: LoopObligationResult[] = [];
    let stepSmt2: string | undefined;

    // 1. Base Case (Prologue)
    const tBase = performance.now();
    const baseInit = makeFullSymbolicState(ctx, 'base', { bindMemPtrs: true, x2IsBuf });
    const baseProB = await lifter.liftProgram(
      [...bLoop.prologueWords, ARM64_RET_WORD],
      cloneState(baseInit.state, 0, ctx.Bool.val(true)),
    );
    const baseProC = await lifter.liftProgram(
      [...cLoop.prologueWords, ARM64_RET_WORD],
      cloneState(baseInit.state, 0, ctx.Bool.val(true)),
    );
    if (baseProB.paths.length !== 1 || baseProC.paths.length !== 1) {
      throw new Error('Prologue must be straight-line (1 path).');
    }
    const pB = baseProB.paths[0];
    const pC = baseProC.paths[0];
    if (pB.concreteGp[0] !== pC.concreteGp[0] || pB.concreteGp[1] !== pC.concreteGp[1]) {
      throw new Error('Prologue diverged on concrete buffer base pointers x0/x1.');
    }
    if (x2IsBuf && pB.concreteGp[2] !== pC.concreteGp[2]) {
      throw new Error('Prologue diverged on read-only round-constant table pointer x2.');
    }
    const baseDiff = collectStateDiffs(ctx, pB, pC, {
      skipGpRegs: skipCtr,
      checkInMem: true,
      checkOutMem: true,
    });
    const baseSolver = new ctx.Solver();
    baseSolver.set('timeout', 15000);
    baseSolver.add(
      baseDiff.diffs.length === 0
        ? ctx.Bool.val(false)
        : baseDiff.diffs.length === 1
          ? baseDiff.diffs[0]
          : ctx.Or(...baseDiff.diffs),
    );
    const baseRes = await baseSolver.check();
    obligations.push({
      name: 'prologue',
      label: 'base (prologue)',
      z3Result: baseRes,
      elapsedMs: performance.now() - tBase,
    });

    // 2. Inductive Step (Lockstep kB × body_B ≡ kC × body_C)
    const tStep = performance.now();
    const stepInit = makeFullSymbolicState(ctx, 'step', { bindMemPtrs: true, x2IsBuf });
    const macroBase: number[] = [];
    for (let i = 0; i < kB; i++) macroBase.push(...bLoop.bodyWords);
    macroBase.push(ARM64_RET_WORD);
    const macroCand: number[] = [];
    for (let i = 0; i < kC; i++) macroCand.push(...cLoop.bodyWords);
    macroCand.push(ARM64_RET_WORD);

    const stepLiftB = await lifter.liftProgram(macroBase, cloneState(stepInit.state, 0, ctx.Bool.val(true)));
    const stepLiftC = await lifter.liftProgram(macroCand, cloneState(stepInit.state, 0, ctx.Bool.val(true)));
    if (stepLiftB.paths.length !== 1 || stepLiftC.paths.length !== 1) {
      throw new Error('Loop body must be branch-free straight-line code.');
    }
    const sB = stepLiftB.paths[0];
    const sC = stepLiftC.paths[0];
    if (!sB.spBalanced || !sC.spBalanced) {
      throw new Error('Loop body violates stack-pointer balance across iteration.');
    }

    // Read-only x2 round-constant table stride & over-read soundness check (Track 2)
    let x2StrideBytes: number | null = null;
    if (x2IsBuf) {
      const c2B = sB.concreteGp[2];
      const c2C = sC.concreteGp[2];
      if (c2B === null || c2C === null) {
        throw new Error('Read-only table pointer x2 became non-constant inside loop body.');
      }
      const dB = c2B - AUX_BASE;
      const dC = c2C - AUX_BASE;
      if (dB < 0n || dC < 0n || dB !== dC) {
        throw new Error(`Read-only x2 table pointer stride mismatch (base=${dB}B vs cand=${dC}B).`);
      }
      x2StrideBytes = Number(dB);
      if (x2StrideBytes > 0) {
        for (const off of [...sB.auxReadOffsets, ...sC.auxReadOffsets]) {
          if (off < 0 || off >= x2StrideBytes) {
            throw new Error(
              `Unsound x2 table over-read at offset +${off}B outside [0, ${x2StrideBytes}B) macro-step stride.`,
            );
          }
        }
      }
    }

    const stepDiff = collectStateDiffs(ctx, sB, sC, {
      skipGpRegs: skipCtr,
      checkInMem: true,
      checkOutMem: true,
    });
    const stepSolver = new ctx.Solver();
    stepSolver.set('timeout', 15000);
    stepSolver.add(
      stepDiff.diffs.length === 0
        ? ctx.Bool.val(false)
        : stepDiff.diffs.length === 1
          ? stepDiff.diffs[0]
          : ctx.Or(...stepDiff.diffs),
    );
    const stepRes = await stepSolver.check();
    const stepMs = performance.now() - tStep;
    obligations.push({
      name: 'inductive_step',
      label: `step (${kB}× vs ${kC}×)`,
      z3Result: stepRes,
      elapsedMs: stepMs,
    });
    stepSmt2 = buildSmt2Certificate(stepSolver, {
      abi: 'loop_ind',
      domain,
      res: stepRes,
      elapsedMs: stepMs,
      extra: `obligation=inductive_step | K=${bLoop.tripCount} vs ${cLoop.tripCount} | gcd=${g}`,
    });

    // 3. Epilogue (with ctrReg = 0 on exit)
    const tEpi = performance.now();
    const epiInit = makeFullSymbolicState(ctx, 'epi', {
      bindMemPtrs: true,
      x2IsBuf,
      zeroRegs: [bLoop.ctrReg, cLoop.ctrReg],
    });
    const epiLiftB = await lifter.liftProgram(bLoop.epilogueWords, cloneState(epiInit.state, 0, ctx.Bool.val(true)));
    const epiLiftC = await lifter.liftProgram(cLoop.epilogueWords, cloneState(epiInit.state, 0, ctx.Bool.val(true)));
    if (epiLiftB.paths.length !== 1 || epiLiftC.paths.length !== 1) {
      throw new Error('Epilogue must be straight-line ending in ret.');
    }
    const eB = epiLiftB.paths[0];
    const eC = epiLiftC.paths[0];

    const epiDiffs: Z3Bool[] = [];
    if (eB.retX0 !== eC.retX0) epiDiffs.push(eB.retX0.neq(eC.retX0));
    if (eB.retV0 !== eC.retV0) epiDiffs.push(eB.retV0.neq(eC.retV0));
    for (let i = 0; i < BUF_SIZE; i++) {
      if (eB.outMem[i] !== eC.outMem[i]) epiDiffs.push(eB.outMem[i].neq(eC.outMem[i]));
      if (inRw && eB.inMem[i] !== eC.inMem[i]) epiDiffs.push(eB.inMem[i].neq(eC.inMem[i]));
    }
    const epiSolver = new ctx.Solver();
    epiSolver.set('timeout', 15000);
    epiSolver.add(
      epiDiffs.length === 0 ? ctx.Bool.val(false) : epiDiffs.length === 1 ? epiDiffs[0] : ctx.Or(...epiDiffs),
    );
    const epiRes = await epiSolver.check();
    obligations.push({
      name: 'epilogue',
      label: 'epilogue (exit)',
      z3Result: epiRes,
      elapsedMs: performance.now() - tEpi,
    });

    const elapsedMs = performance.now() - t0;
    const report: LoopInductionReport = {
      baseTripCount: bLoop.tripCount,
      candTripCount: cLoop.tripCount,
      gcdGroups: g,
      baseStepCopies: kB,
      candStepCopies: kC,
      baseCtrReg: bLoop.ctrReg,
      candCtrReg: cLoop.ctrReg,
      x2StrideBytes,
      obligations,
    };

    const spOkB = pB.spBalanced && sB.spBalanced && eB.spBalanced;
    const spOkC = pC.spBalanced && sC.spBalanced && eC.spBalanced;
    if (!spOkB || !spOkC) {
      return {
        status: 'COUNTEREXAMPLE',
        abi: 'loop_ind',
        domain,
        elapsedMs,
        z3Result: 'sat',
        summary: 'Stack pointer imbalance detected across loop induction phases.',
        details: [`Baseline SP ok=${spOkB}, Candidate SP ok=${spOkC}.`],
        baselinePaths: 1,
        candidatePaths: 1,
        secretBranches: [],
        baselineSpBalanced: spOkB,
        candidateSpBalanced: spOkC,
        loopInduction: report,
      };
    }

    const failed = obligations.find((o) => o.z3Result !== 'unsat');
    if (!failed) {
      return {
        status: 'PROVED',
        abi: 'loop_ind',
        domain,
        elapsedMs,
        z3Result: 'unsat',
        summary: `Lockstep Loop Induction Proved Bit-Exact Across All ${bLoop.tripCount} Rounds (3/3 UNSAT)`,
        details: [
          `Prologue (base): UNSAT · Inductive step (${kB}× base body ≡ ${kC}× cand body, gcd=${g}): UNSAT · Epilogue: UNSAT.`,
          x2StrideBytes !== null
            ? `Read-only x2 round-constant table invariant verified: matching +${x2StrideBytes}B macro-step stride with zero over-reads.`
            : 'Zero loop unrolling required: O(1) symbolic induction proves all iterations mathematically.',
        ],
        baselinePaths: 1,
        candidatePaths: 1,
        secretBranches: [],
        baselineSpBalanced: true,
        candidateSpBalanced: true,
        smt2Certificate: stepSmt2,
        smt2Logic: stepSmt2 ? 'QF_BV' : undefined,
        loopInduction: report,
      };
    }

    // Build concrete counterexample from whichever obligation returned SAT
    let counterexample: ProofResult['counterexample'];
    if (failed.z3Result === 'sat') {
      const fSolver =
        failed.name === 'prologue' ? baseSolver : failed.name === 'inductive_step' ? stepSolver : epiSolver;
      const fInit = failed.name === 'prologue' ? baseInit : failed.name === 'inductive_step' ? stepInit : epiInit;
      const fB = failed.name === 'prologue' ? pB : failed.name === 'inductive_step' ? sB : eB;
      const fC = failed.name === 'prologue' ? pC : failed.name === 'inductive_step' ? sC : eC;
      const model = fSolver.model();
      const inputs: CounterexampleField[] = [];
      for (let v = 0; v < 4; v++) {
        if (fB.simd[v] !== fInit.simdSym[v] || fC.simd[v] !== fInit.simdSym[v]) {
          inputs.push({ label: `${failed.name}.v${v}`, value: evalHex(model, fInit.simdSym[v], 32) });
        }
      }
      if (x2IsBuf) {
        const auxHex = fInit.auxMem
          .slice(0, 16)
          .map((b) => evalHex(model, b, 2).slice(2))
          .join('');
        inputs.push({ label: 'x2_table[0..15]', value: '0x' + auxHex });
      }
      let baselineOut = 'diverged';
      let candidateOut = 'diverged';
      for (let v = 0; v < 32; v++) {
        if (fB.simd[v] !== fC.simd[v]) {
          const bv = evalHex(model, fB.simd[v], 32);
          const cv = evalHex(model, fC.simd[v], 32);
          if (bv !== cv) {
            baselineOut = `v${v} = ${bv}`;
            candidateOut = `v${v} = ${cv}`;
            break;
          }
        }
      }
      if (baselineOut === 'diverged') {
        for (let r = 0; r < 31; r++) {
          if (skipCtr.has(r)) continue;
          if (fB.gp[r] !== fC.gp[r]) {
            const bv = evalHex(model, fB.gp[r], 16);
            const cv = evalHex(model, fC.gp[r], 16);
            if (bv !== cv) {
              baselineOut = `x${r} = ${bv}`;
              candidateOut = `x${r} = ${cv}`;
              break;
            }
          }
        }
      }
      counterexample = { inputs, baselineOut, candidateOut };
    }

    return {
      status: failed.z3Result === 'sat' ? 'COUNTEREXAMPLE' : 'ERROR',
      abi: 'loop_ind',
      domain,
      elapsedMs,
      z3Result: failed.z3Result,
      summary: `Loop Induction Refuted at ${failed.label} (${failed.z3Result.toUpperCase()})!`,
      details: obligations.map((o) => `${o.label}: ${o.z3Result.toUpperCase()} (${o.elapsedMs.toFixed(1)} ms)`),
      counterexample,
      baselinePaths: 1,
      candidatePaths: 1,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
      smt2Certificate: stepSmt2,
      smt2Logic: stepSmt2 ? 'QF_BV' : undefined,
      loopInduction: report,
    };
  } catch (err) {
    return {
      status: 'UNSUPPORTED',
      abi: 'loop_ind',
      domain,
      elapsedMs: performance.now() - t0,
      z3Result: 'n/a',
      summary: err instanceof Error ? err.message : String(err),
      details: ['Loop induction strictly rejects unsupported opcodes or unsound pointer strides rather than risking false UNSAT.'],
      baselinePaths: 0,
      candidatePaths: 0,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  }
}

export async function proveArm64Equivalence(params: {
  baselineWords: number[];
  candidateWords: number[];
  abi: ProofAbi;
  inRw: boolean;
  secretX2: boolean;
  x2IsBuf?: boolean;
}): Promise<ProofResult> {
  const t0 = performance.now();
  const { baselineWords, candidateWords, abi, inRw, secretX2 } = params;
  const x2IsBuf = Boolean(params.x2IsBuf);

  if (abi === 'region') {
    return proveRegionEquivalence({ baselineWords, candidateWords, inRw, x2IsBuf, t0 });
  }
  if (abi === 'loop_ind') {
    return proveLoopInduction({ baselineWords, candidateWords, inRw, x2IsBuf, t0 });
  }

  if (abi === 'audit_only') {
    return {
      status: 'UNSUPPORTED',
      abi,
      domain: 'Static ISA + Hardware Oracle',
      elapsedMs: performance.now() - t0,
      z3Result: 'n/a',
      summary: 'Full 10-round AES-128 block cipher (`tiny-AES-c::_Cipher` vs `FEAT_AES`) uses static ISA S-box taint audit + NIST FIPS-197 hardware oracle.',
      details: [
        'Full 10-round AES SMT bit-blasting is intentionally skipped in browser (cryptographically non-linear S-box).',
        'Use the Static ISA Taint Audit below to inspect all 16 secret-indexed `ldrb [xBase, xSecret]` cache-timing leaks vs 0 loads in `FEAT_AES`.',
      ],
      baselinePaths: 0,
      candidatePaths: 0,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  }

  try {
    const z3 = await initZ3Wasm();
    const ctx = z3.Context('finiteloop');

    const gpIn = Array.from({ length: 6 }, (_, i) => ctx.BitVec.const(`x${i}`, 64));
    const simdIn = Array.from({ length: 4 }, (_, i) => ctx.BitVec.const(`v${i}`, 128));
    const inMem = Array.from({ length: BUF_SIZE }, (_, i) => ctx.BitVec.const(`in_${i}`, 8));
    const outMem = Array.from({ length: BUF_SIZE }, (_, i) => ctx.BitVec.const(`out_${i}`, 8));
    const auxMem = Array.from({ length: BUF_SIZE }, (_, i) => ctx.BitVec.const(`aux_${i}`, 8));

    const lifter = new Arm64Z3Lifter(ctx, abi, inRw, x2IsBuf);

    const baseLift = await lifter.liftProgram(
      baselineWords,
      makeInitialState(ctx, abi, { gpIn, simdIn, inMem, outMem, auxMem }, x2IsBuf),
    );
    const candLift = await lifter.liftProgram(
      candidateWords,
      makeInitialState(ctx, abi, { gpIn, simdIn, inMem, outMem, auxMem }, x2IsBuf),
    );

    const baseSpOk = baseLift.paths.every((p) => p.spBalanced);
    const candSpOk = candLift.paths.every((p) => p.spBalanced);

    // Check secret-dependent branches formally with Z3
    const secretFindings: SecretBranchFinding[] = [];
    const checkSideBranches = async (
      side: 'baseline' | 'candidate',
      branches: LiftOutput['secretBranches'],
    ) => {
      for (const br of branches) {
        const sCheck = new ctx.Solver();
        sCheck.set('timeout', 4000);
        sCheck.add(br.pathCond, br.cond);
        const canTrue = await sCheck.check();
        const sCheck2 = new ctx.Solver();
        sCheck2.set('timeout', 4000);
        sCheck2.add(br.pathCond, ctx.Not(br.cond));
        const canFalse = await sCheck2.check();
        if (canTrue === 'sat' && canFalse === 'sat') {
          const dec = decodeArm64Word(br.word, br.offset);
          let witness = 'Both taken & fall-through paths are feasible on symbolic inputs.';
          if (secretX2) {
            const m1 = sCheck.model();
            const m2 = sCheck2.model();
            witness = `Secret x2 witness: taken when x2=${evalHex(m1, gpIn[2], 16)}, not taken when x2=${evalHex(m2, gpIn[2], 16)}`;
          }
          secretFindings.push({
            side,
            offset: br.offset,
            hex: dec.hex,
            disasm: dec.text,
            witness,
          });
        }
      }
    };

    await checkSideBranches('baseline', baseLift.secretBranches);
    await checkSideBranches('candidate', candLift.secretBranches);

    const baseMerged = mergePaths(ctx, baseLift.paths);
    const candMerged = mergePaths(ctx, candLift.paths);

    const solver = new ctx.Solver();
    solver.set('timeout', 15000);

    const diffs: Z3Bool[] = [];
    let domain = '2^384 (x0..x5)';

    if (abi === 'scalar') {
      domain = '2^384 (all 64-bit x0..x5)';
      diffs.push(baseMerged.retX0.neq(candMerged.retX0));
    } else if (abi === 'neon') {
      domain = '2^512 (all 128-bit v0..v3)';
      diffs.push(baseMerged.retV0.neq(candMerged.retV0));
    } else {
      const touchedOut = new Set<number>();
      const touchedIn = new Set<number>();
      for (const p of [...baseLift.paths, ...candLift.paths]) {
        p.outWritten.forEach((i) => touchedOut.add(i));
        p.inWritten.forEach((i) => touchedIn.add(i));
      }
      if (x2IsBuf) {
        domain = `2^1536 (${touchedIn.size}B x0 + 64B x1 + 64B x2)`;
      } else if (inRw) {
        domain = `2^640 (${touchedIn.size}B in_buf + ${touchedOut.size}B out_buf + x2)`;
      } else if (secretX2) {
        domain = `2^576 (64B in_buf + secret x2 → ${touchedOut.size}B out_buf)`;
      } else {
        domain = '2^512 (two 64B buffers x0, x1 → w0/x0)';
      }

      // Compare x0/w0 return value (for _fe_cswap void functions, x0 is unmodified IN_BASE on both)
      diffs.push(baseMerged.retX0.neq(candMerged.retX0));
      for (const idx of touchedOut) {
        diffs.push(baseMerged.outMem[idx].neq(candMerged.outMem[idx]));
      }
      if (inRw) {
        for (const idx of touchedIn) {
          diffs.push(baseMerged.inMem[idx].neq(candMerged.inMem[idx]));
        }
      }
    }

    solver.add(diffs.length === 1 ? diffs[0] : ctx.Or(...diffs));
    const res = await solver.check();
    const elapsedMs = performance.now() - t0;

    let smt2Certificate: string | undefined;
    try {
      const rawSmt2 = solver.toSmtlib2();
      const bodyLines = rawSmt2
        .split('\n')
        .filter((ln) => {
          const t = ln.trim();
          if (!t || t === ';') return false;
          if (t.startsWith('(set-info :status')) return false;
          if (t === '(check-sat)' || t === '(exit)') return false;
          return true;
        });
      smt2Certificate = [
        '; FiniteLoop Studio — Portable SMT-LIB2 v2.6 Proof Certificate',
        `; ABI: ${abi} | in_rw=${inRw} | secret_x2=${secretX2}`,
        `; Domain: ${domain}`,
        `; Z3-Wasm result: ${res} (${elapsedMs.toFixed(1)} ms)`,
        `; Independent replay: bitwuzla cert.smt2  (or: z3 cert.smt2 / cvc5 cert.smt2)`,
        '(set-logic QF_BV)',
        ...bodyLines,
        '(check-sat)',
        '(exit)',
        '',
      ].join('\n');
    } catch {
      smt2Certificate = undefined;
    }

    if (!baseSpOk || !candSpOk) {
      return {
        status: 'COUNTEREXAMPLE',
        abi,
        domain,
        elapsedMs,
        z3Result: res,
        summary: `Stack pointer imbalance detected on return (baseline SP ok=${baseSpOk}, candidate SP ok=${candSpOk}).`,
        details: ['ARM64 ABI requires balanced `sp` on `ret`. Unbalanced frames corrupt caller stack pointers.'],
        baselinePaths: baseLift.paths.length,
        candidatePaths: candLift.paths.length,
        secretBranches: secretFindings,
        baselineSpBalanced: baseSpOk,
        candidateSpBalanced: candSpOk,
        smt2Certificate,
        smt2Logic: smt2Certificate ? 'QF_BV' : undefined,
      };
    }

    if (res === 'unsat') {
      const details: string[] = [
        `Z3-Wasm proved ∀ inputs ∈ ${domain}: Baseline(inputs) ≡ Candidate(inputs) (UNSAT on negation).`,
        `Symbolic paths explored: Baseline=${baseLift.paths.length}, Candidate=${candLift.paths.length}.`,
        `Balanced SP on ret: Baseline=${baseSpOk ? 'PASS' : 'FAIL'}, Candidate=${candSpOk ? 'PASS' : 'FAIL'}.`,
      ];
      if (secretFindings.length > 0) {
        details.push(
          `CT ALERT: Functionally equivalent, but ${secretFindings.length} secret-dependent branch(es) detected via symbolic path feasibility!`,
        );
      } else {
        details.push('Symbolic Constant-Time Path Check: 0 secret-dependent branches on both sides.');
      }
      return {
        status: 'PROVED',
        abi,
        domain,
        elapsedMs,
        z3Result: 'unsat',
        summary:
          secretFindings.length > 0
            ? `Functionally Equivalent (UNSAT), but Secret Timing Leak Found!`
            : `Formally Proved Bit-Exact Equivalent & Branch-CT (UNSAT)`,
        details,
        baselinePaths: baseLift.paths.length,
        candidatePaths: candLift.paths.length,
        secretBranches: secretFindings,
        baselineSpBalanced: baseSpOk,
        candidateSpBalanced: candSpOk,
        smt2Certificate,
        smt2Logic: smt2Certificate ? 'QF_BV' : undefined,
      };
    }

    if (res === 'sat') {
      const model = solver.model();
      const inputs: CounterexampleField[] = [];
      let baselineOut = '';
      let candidateOut = '';

      if (abi === 'scalar') {
        for (let i = 0; i < 6; i++) {
          const val = evalHex(model, gpIn[i], 16);
          if (i < 2 || val !== '0x0000000000000000') {
            inputs.push({ label: `x${i}`, value: val });
          }
        }
        baselineOut = `x0 = ${evalHex(model, baseMerged.retX0, 16)}`;
        candidateOut = `x0 = ${evalHex(model, candMerged.retX0, 16)}`;
      } else if (abi === 'neon') {
        for (let i = 0; i < 2; i++) {
          inputs.push({ label: `v${i}`, value: evalHex(model, simdIn[i], 32) });
        }
        baselineOut = `v0 = ${evalHex(model, baseMerged.retV0, 32)}`;
        candidateOut = `v0 = ${evalHex(model, candMerged.retV0, 32)}`;
      } else {
        const inHex = inMem
          .slice(0, 16)
          .map((b) => evalHex(model, b, 2).slice(2))
          .join('');
        const outHex = outMem
          .slice(0, 16)
          .map((b) => evalHex(model, b, 2).slice(2))
          .join('');
        inputs.push({ label: 'in[0..15]', value: `0x${inHex}` });
        inputs.push({ label: 'out[0..15]', value: `0x${outHex}` });
        if (secretX2 || inRw) {
          inputs.push({ label: 'x2', value: evalHex(model, gpIn[2], 16) });
        }
        baselineOut = `x0=${evalHex(model, baseMerged.retX0, 16)} · out[0..7]=0x${baseMerged.outMem
          .slice(0, 8)
          .map((b) => evalHex(model, b, 2).slice(2))
          .join('')}`;
        candidateOut = `x0=${evalHex(model, candMerged.retX0, 16)} · out[0..7]=0x${candMerged.outMem
          .slice(0, 8)
          .map((b) => evalHex(model, b, 2).slice(2))
          .join('')}`;
      }

      return {
        status: 'COUNTEREXAMPLE',
        abi,
        domain,
        elapsedMs,
        z3Result: 'sat',
        summary: 'NOT EQUIVALENT — Z3-Wasm synthesized a concrete counterexample!',
        details: [
          `Z3 found an input assignment where Baseline and Candidate diverge.`,
          `This exact counterexample refutes equivalence without running a single random test.`,
        ],
        counterexample: {
          inputs,
          baselineOut,
          candidateOut,
        },
        baselinePaths: baseLift.paths.length,
        candidatePaths: candLift.paths.length,
        secretBranches: secretFindings,
        baselineSpBalanced: baseSpOk,
        candidateSpBalanced: candSpOk,
        smt2Certificate,
        smt2Logic: smt2Certificate ? 'QF_BV' : undefined,
      };
    }

    return {
      status: 'ERROR',
      abi,
      domain,
      elapsedMs,
      z3Result: 'unknown',
      summary: 'Z3-Wasm solver returned `unknown` (15s timeout reached).',
      details: ['Try simplifying the instruction window or switching ABI mode.'],
      baselinePaths: baseLift.paths.length,
      candidatePaths: candLift.paths.length,
      secretBranches: secretFindings,
      baselineSpBalanced: baseSpOk,
      candidateSpBalanced: candSpOk,
      smt2Certificate,
      smt2Logic: smt2Certificate ? 'QF_BV' : undefined,
    };
  } catch (err) {
    return {
      status: 'ERROR',
      abi,
      domain: abi,
      elapsedMs: performance.now() - t0,
      z3Result: 'n/a',
      summary: err instanceof Error ? err.message : String(err),
      details: ['Check instruction hex formatting or ABI selection.'],
      baselinePaths: 0,
      candidatePaths: 0,
      secretBranches: [],
      baselineSpBalanced: true,
      candidateSpBalanced: true,
    };
  }
}
