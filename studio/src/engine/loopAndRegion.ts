/**
 * Client-side ARM64 Lockstep Loop-Induction parser & Reloc-Safe Straight-Line Region Scanner.
 *
 * Mirrors `verifier/loop_induction.py` (including `gcd`-grouped unroll-factor mismatch & read-only
 * `x2` round-constant stride checks) and `anc_opt/region_opt.py` (`FEAT_SHA3` `xar.2d`, `eor3.16b`,
 * `bcax.16b`, `rax1.2d`, and straight-line basic-block segmentation) inside FiniteLoop Studio.
 */

import { decodeArm64Word, decodeBitmaskImm, type DecodedInsn } from './arm64Decoder';

export interface ParsedFixedTripLoop {
  ctrReg: number;
  is64Ctr: boolean;
  tripCount: number;
  loopStartIdx: number;
  latchIdx: number;
  epilogueStartIdx: number;
  prologueWords: number[];
  bodyWords: number[];
  latchWords: number[];
  epilogueWords: number[];
}

export interface RegionCandidateWin {
  passName: string;
  startInRegion: number;
  endInRegion: number;
  savedBytes: number;
  optimizedRegionWords: number[];
  summary: string;
}

export interface ScannedRegion {
  index: number;
  startIdx: number;
  endIdx: number; // exclusive
  startByte: number;
  endByte: number;
  words: number[];
  insns: DecodedInsn[];
  relocFree: boolean;
  wins: RegionCandidateWin[];
}

export function gcdInt(a: number, b: number): number {
  let x = Math.abs(a | 0);
  let y = Math.abs(b | 0);
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

function signExt(val: number, bits: number): number {
  const sh = 32 - bits;
  return (val << sh) >> sh;
}

function encXar(vd: number, vn: number, vm: number, imm6: number): number {
  return (0xce800000 | ((vm & 31) << 16) | ((imm6 & 63) << 10) | ((vn & 31) << 5) | (vd & 31)) >>> 0;
}

function encEor3(vd: number, vn: number, vm: number, va: number): number {
  return (0xce000000 | ((vm & 31) << 16) | ((va & 31) << 10) | ((vn & 31) << 5) | (vd & 31)) >>> 0;
}

function encBcax(vd: number, vn: number, vm: number, va: number): number {
  return (0xce200000 | ((vm & 31) << 16) | ((va & 31) << 10) | ((vn & 31) << 5) | (vd & 31)) >>> 0;
}

function encRax1(vd: number, vn: number, vm: number): number {
  return (0xce608c00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)) >>> 0;
}

const ARM64_NOP = 0xd503201f;

function isBranchOrCallOrRet(u: number): boolean {
  const w = u >>> 0;
  if (w === 0xd65f03c0) return true; // ret
  if ((w & 0xfc000000) >>> 0 === 0x14000000) return true; // b
  if ((w & 0xfc000000) >>> 0 === 0x94000000) return true; // bl
  if ((w & 0xff000010) >>> 0 === 0x54000000) return true; // b.cond
  if ((w & 0x7e000000) >>> 0 === 0x34000000) return true; // cbz/cbnz
  if ((w & 0x7e000000) >>> 0 === 0x36000000) return true; // tbz/tbnz
  if ((w & 0xfe1ffc1f) >>> 0 === 0xd61f0000) return true; // br/blr/ret
  return false;
}

function branchTargetIdx(u: number, idx: number): number | null {
  const w = u >>> 0;
  if ((w & 0xfc000000) >>> 0 === 0x14000000) {
    return idx + signExt(w & 0x03ffffff, 26);
  }
  if ((w & 0xff000010) >>> 0 === 0x54000000 || (w & 0x7e000000) >>> 0 === 0x34000000) {
    return idx + signExt((w >>> 5) & 0x7ffff, 19);
  }
  if ((w & 0x7e000000) >>> 0 === 0x36000000) {
    return idx + signExt((w >>> 5) & 0x3fff, 14);
  }
  return null;
}

/** Extract constant immediate written to `reg` by `movz` or `orr Rd, XZR, #imm` (mov). */
function tryDecodeConstMov(u: number): { rd: number; is64: boolean; val: number } | null {
  const w = u >>> 0;
  // movz
  if (((w & 0x7f800000) >>> 0) === 0x52800000) {
    const is64 = (w >>> 31) === 1;
    const hw = (w >>> 21) & 3;
    const imm16 = (w >>> 5) & 0xffff;
    const rd = w & 31;
    if (hw === 0 && rd !== 31) return { rd, is64, val: imm16 };
  }
  // orr rd, xzr/wzr, #bitmask (mov alias)
  if (((w & 0x7f800000) >>> 0) === 0x32000000) {
    const is64 = (w >>> 31) === 1;
    const rn = (w >>> 5) & 31;
    const rd = w & 31;
    if (rn === 31 && rd !== 31) {
      const N = (w >>> 22) & 1;
      const immr = (w >>> 16) & 63;
      const imms = (w >>> 10) & 63;
      const imm = decodeBitmaskImm(N, imms, immr, is64);
      if (imm !== null && imm <= 4096n) {
        return { rd, is64, val: Number(imm) };
      }
    }
  }
  return null;
}

/** Check whether instruction `u` writes general-purpose register `reg` (conservative). */
function writesGpReg(u: number, reg: number): boolean {
  const w = u >>> 0;
  if (w === ARM64_NOP) return false;
  const rd = w & 31;
  // SIMD / FP ops (bits 28:25 == 0111 or 1111 or bit 26==1 for loads/stores) don't write GP except fmov/umov
  const dec = decodeArm64Word(w, 0);
  const firstOp = dec.operands.split(',')[0]?.trim().toLowerCase() ?? '';
  if (firstOp === `x${reg}` || firstOp === `w${reg}`) {
    // Stores (`str`, `stp`, `stur`) read their first operand, don't write it
    if (dec.mnemonic.startsWith('st')) return false;
    return true;
  }
  // Post/pre-indexed load/store writes base register `[xN], #imm`
  if (dec.operands.includes(`[x${reg}]`) && (dec.operands.includes('],') || dec.operands.includes('!'))) {
    return true;
  }
  // `ldp xA, xB, [...]` writes second operand too
  if (dec.mnemonic === 'ldp') {
    const secondOp = dec.operands.split(',')[1]?.trim().toLowerCase() ?? '';
    if (secondOp === `x${reg}` || secondOp === `w${reg}`) return true;
  }
  return rd === reg && !dec.mnemonic.startsWith('st') && !firstOp.startsWith('v') && !firstOp.startsWith('q') && !firstOp.startsWith('d') && !firstOp.startsWith('s');
}

/**
 * Parse a single canonical fixed-trip countdown loop from an ARM64 function word stream:
 *   prologue: ... mov wCtr, #K ...
 *   body:     straight-line instructions (no inner branches, no writes to ctrReg)
 *   latch:    subs wCtr, wCtr, #1 ; b.ne body_start   (OR sub wCtr, wCtr, #1 ; cbnz wCtr, body_start)
 *   epilogue: straight-line tail ending in `ret`
 */
export function parseFixedTripLoop(words: number[]): ParsedFixedTripLoop | null {
  if (words.length < 5) return null;

  // Find the unique backward branch in the function
  const backBranches: { idx: number; target: number; word: number }[] = [];
  for (let i = 0; i < words.length; i++) {
    const tgt = branchTargetIdx(words[i], i);
    if (tgt !== null && tgt >= 0 && tgt < i) {
      backBranches.push({ idx: i, target: tgt, word: words[i] >>> 0 });
    }
  }
  if (backBranches.length !== 1) return null;

  const br = backBranches[0];
  const brIdx = br.idx;
  const loopStart = br.target;
  if (brIdx < 2 || loopStart < 1) return null;

  // Check latch pattern at (brIdx - 1, brIdx)
  const decPrev = words[brIdx - 1] >>> 0;
  const brWord = br.word;
  let ctrReg = -1;
  let is64Ctr = false;

  // Pattern A: `subs wC/xC, wC/xC, #1` (`(w & 0x7f800000) === 0x71000000`) + `b.ne loopStart` (`cond === 1`)
  if (((brWord & 0xff00001f) >>> 0) === 0x54000001) {
    if (((decPrev & 0x7fc00000) >>> 0) === 0x71000000) {
      const imm12 = (decPrev >>> 10) & 0xfff;
      const rn = (decPrev >>> 5) & 31;
      const rd = decPrev & 31;
      if (imm12 === 1 && rn === rd && rd !== 31) {
        ctrReg = rd;
        is64Ctr = (decPrev >>> 31) === 1;
      }
    }
  }
  // Pattern B: `sub wC/xC, wC/xC, #1` (`(w & 0x7fc00000) === 0x51000000` or `subs`) + `cbnz wC/xC, loopStart`
  if (ctrReg < 0 && ((brWord & 0x7f000000) >>> 0) === 0x35000000) {
    const cbReg = brWord & 31;
    const is64Br = (brWord >>> 31) === 1;
    if (((decPrev & 0x5fc00000) >>> 0) === 0x51000000) {
      const imm12 = (decPrev >>> 10) & 0xfff;
      const rn = (decPrev >>> 5) & 31;
      const rd = decPrev & 31;
      if (imm12 === 1 && rn === rd && rd === cbReg && rd !== 31) {
        ctrReg = rd;
        is64Ctr = is64Br;
      }
    }
  }
  if (ctrReg < 0) return null;

  const prologueWords = words.slice(0, loopStart);
  const bodyWords = words.slice(loopStart, brIdx - 1);
  const latchWords = words.slice(brIdx - 1, brIdx + 1);
  const epilogueWords = words.slice(brIdx + 1);

  if (bodyWords.length === 0 || epilogueWords.length === 0) return null;
  if (epilogueWords[epilogueWords.length - 1] >>> 0 !== 0xd65f03c0) return null;

  // Reject any internal branches/calls inside prologue, body, or epilogue (before final ret)
  for (const w of prologueWords) {
    if (isBranchOrCallOrRet(w)) return null;
  }
  for (const w of bodyWords) {
    if (isBranchOrCallOrRet(w)) return null;
    if (writesGpReg(w, ctrReg)) return null;
  }
  for (let i = 0; i < epilogueWords.length - 1; i++) {
    if (isBranchOrCallOrRet(epilogueWords[i])) return null;
  }

  // Find constant trip count K initialized in prologue for ctrReg
  let tripCount: number | null = null;
  for (const w of prologueWords) {
    const cm = tryDecodeConstMov(w);
    if (cm && cm.rd === ctrReg) {
      tripCount = cm.val;
    } else if (writesGpReg(w, ctrReg)) {
      tripCount = null;
    }
  }
  if (tripCount === null || tripCount < 1 || tripCount > 4096) return null;

  return {
    ctrReg,
    is64Ctr,
    tripCount,
    loopStartIdx: loopStart,
    latchIdx: brIdx - 1,
    epilogueStartIdx: brIdx + 1,
    prologueWords,
    bodyWords,
    latchWords,
    epilogueWords,
  };
}

function parseSimdReg(tok: string | undefined): number | null {
  if (!tok) return null;
  const m = tok.trim().toLowerCase().match(/^v(\d{1,2})$/);
  if (!m) return null;
  const n = Number(m[1]);
  return n >= 0 && n <= 31 ? n : null;
}

function parseImm(tok: string | undefined): number | null {
  if (!tok) return null;
  const s = tok.trim().toLowerCase().replace(/^#/, '');
  const n = s.startsWith('0x') ? parseInt(s.slice(2), 16) : parseInt(s, 10);
  return Number.isFinite(n) ? n : null;
}

/** Detect Track 1 FEAT_SHA3 + straight-line cleanup wins inside a single reloc-free region. */
function detectRegionWins(words: number[], insns: DecodedInsn[]): RegionCandidateWin[] {
  const wins: RegionCandidateWin[] = [];
  const opsList = insns.map((ins) => ins.operands.split(',').map((s) => s.trim().toLowerCase()));

  for (let i = 0; i < insns.length; i++) {
    const m0 = insns[i].mnemonic;
    const o0 = opsList[i];

    // 1. FEAT_SHA3 `bcax.16b`: `bic.16b vT, vM, vA` + `eor.16b vD, vN, vT` (or `vT, vN`)
    if (i + 1 < insns.length && m0 === 'bic.16b' && insns[i + 1].mnemonic === 'eor.16b') {
      const vt = parseSimdReg(o0[0]);
      const vm = parseSimdReg(o0[1]);
      const va = parseSimdReg(o0[2]);
      const o1 = opsList[i + 1];
      const vd = parseSimdReg(o1[0]);
      const x1 = parseSimdReg(o1[1]);
      const x2 = parseSimdReg(o1[2]);
      if (vt !== null && vm !== null && va !== null && vd !== null && x1 !== null && x2 !== null && vd === vt) {
        const vn = x1 === vt ? x2 : x2 === vt ? x1 : null;
        if (vn !== null) {
          const opt = words.slice();
          opt[i] = encBcax(vd, vn, vm, va);
          opt[i + 1] = ARM64_NOP;
          wins.push({
            passName: 'feat_sha3_bcax_16b',
            startInRegion: i,
            endInRegion: i + 2,
            savedBytes: 4,
            optimizedRegionWords: opt,
            summary: `bic.16b + eor.16b -> bcax.16b v${vd}, v${vn}, v${vm}, v${va} (-4B)`,
          });
        }
      }
    }

    // 2. FEAT_SHA3 `eor3.16b`: `eor.16b vT, vN, vM` + `eor.16b vD, vT, vA` (when vD == vT)
    if (i + 1 < insns.length && m0 === 'eor.16b' && insns[i + 1].mnemonic === 'eor.16b') {
      const vt = parseSimdReg(o0[0]);
      const vn = parseSimdReg(o0[1]);
      const vm = parseSimdReg(o0[2]);
      const o1 = opsList[i + 1];
      const vd = parseSimdReg(o1[0]);
      const x1 = parseSimdReg(o1[1]);
      const x2 = parseSimdReg(o1[2]);
      if (vt !== null && vn !== null && vm !== null && vd !== null && x1 !== null && x2 !== null && vd === vt) {
        const va = x1 === vt ? x2 : x2 === vt ? x1 : null;
        if (va !== null) {
          const opt = words.slice();
          opt[i] = encEor3(vd, vn, vm, va);
          opt[i + 1] = ARM64_NOP;
          wins.push({
            passName: 'feat_sha3_eor3_16b',
            startInRegion: i,
            endInRegion: i + 2,
            savedBytes: 4,
            optimizedRegionWords: opt,
            summary: `eor.16b + eor.16b -> eor3.16b v${vd}, v${vn}, v${vm}, v${va} (-4B)`,
          });
        }
      }
    }

    // 3. FEAT_SHA3 `rax1.2d`: `ushr.2d vT, vM, #63` + `sli.2d vT, vM, #1` + `eor.16b vD, vN, vT`
    if (
      i + 2 < insns.length &&
      m0 === 'ushr.2d' &&
      insns[i + 1].mnemonic === 'sli.2d' &&
      insns[i + 2].mnemonic === 'eor.16b'
    ) {
      const vt = parseSimdReg(o0[0]);
      const vm = parseSimdReg(o0[1]);
      const shR = parseImm(o0[2]);
      const o1 = opsList[i + 1];
      const vt1 = parseSimdReg(o1[0]);
      const vm1 = parseSimdReg(o1[1]);
      const shL = parseImm(o1[2]);
      const o2 = opsList[i + 2];
      const vd = parseSimdReg(o2[0]);
      const x1 = parseSimdReg(o2[1]);
      const x2 = parseSimdReg(o2[2]);
      if (
        vt !== null && vm !== null && shR === 63 &&
        vt1 === vt && vm1 === vm && shL === 1 &&
        vd !== null && vd === vt && x1 !== null && x2 !== null
      ) {
        const vn = x1 === vt ? x2 : x2 === vt ? x1 : null;
        if (vn !== null) {
          const opt = words.slice();
          opt[i] = encRax1(vd, vn, vm);
          opt[i + 1] = ARM64_NOP;
          opt[i + 2] = ARM64_NOP;
          wins.push({
            passName: 'feat_sha3_rax1_2d',
            startInRegion: i,
            endInRegion: i + 3,
            savedBytes: 8,
            optimizedRegionWords: opt,
            summary: `ushr.2d #63 + sli.2d #1 + eor.16b -> rax1.2d v${vd}, v${vn}, v${vm} (-8B)`,
          });
        }
      }
    }

    // 4. FEAT_SHA3 `xar.2d`: `eor.16b vT, vN, vM` + `ushr.2d vD, vT, #k` + `sli.2d vD, vT, #(64-k)`
    if (
      i + 2 < insns.length &&
      m0 === 'eor.16b' &&
      insns[i + 1].mnemonic === 'ushr.2d' &&
      insns[i + 2].mnemonic === 'sli.2d'
    ) {
      const vt = parseSimdReg(o0[0]);
      const vn = parseSimdReg(o0[1]);
      const vm = parseSimdReg(o0[2]);
      const o1 = opsList[i + 1];
      const vd = parseSimdReg(o1[0]);
      const s1 = parseSimdReg(o1[1]);
      const k = parseImm(o1[2]);
      const o2 = opsList[i + 2];
      const vd2 = parseSimdReg(o2[0]);
      const s2 = parseSimdReg(o2[1]);
      const k2 = parseImm(o2[2]);
      if (
        vt !== null && vn !== null && vm !== null &&
        vd !== null && vd === vt && s1 === vt && vd2 === vd && s2 === vt &&
        k !== null && k2 !== null && k > 0 && k < 64 && k + k2 === 64
      ) {
        const opt = words.slice();
        opt[i] = encXar(vd, vn, vm, k);
        opt[i + 1] = ARM64_NOP;
        opt[i + 2] = ARM64_NOP;
        wins.push({
          passName: 'feat_sha3_xar_2d',
          startInRegion: i,
          endInRegion: i + 3,
          savedBytes: 8,
          optimizedRegionWords: opt,
          summary: `eor.16b + ushr.2d #${k} + sli.2d #${k2} -> xar.2d v${vd}, v${vn}, v${vm}, #${k} (-8B)`,
        });
      }
    }

    // 5. Self-move cleanup (`mov xR, xR` or `mov.16b vR, vR`)
    if ((m0 === 'mov' || m0 === 'mov.16b') && o0.length === 2 && o0[0] === o0[1] && o0[0].startsWith('x') || (m0 === 'mov.16b' && o0.length === 2 && o0[0] === o0[1])) {
      const opt = words.slice();
      opt[i] = ARM64_NOP;
      wins.push({
        passName: 'region_self_mov_elim',
        startInRegion: i,
        endInRegion: i + 1,
        savedBytes: 4,
        optimizedRegionWords: opt,
        summary: `redundant self-move ${m0} ${o0.join(', ')} -> nop (-4B active)`,
      });
    }
  }

  return wins;
}

/**
 * Segment any ARM64 symbol word stream into maximal reloc-free straight-line basic-block regions,
 * breaking at branches, calls, returns, branch targets, and external relocations.
 */
export function scanStraightLineRegions(
  words: number[],
  relocByteOffsets?: Set<number>,
): ScannedRegion[] {
  const n = words.length;
  if (n === 0) return [];

  const leaders = new Set<number>([0]);
  const blocked = new Set<number>();

  for (let i = 0; i < n; i++) {
    const byteOff = i * 4;
    if (relocByteOffsets?.has(byteOff)) {
      blocked.add(i);
      leaders.add(i + 1);
      continue;
    }
    const w = words[i] >>> 0;
    if (isBranchOrCallOrRet(w)) {
      blocked.add(i);
      leaders.add(i + 1);
      const tgt = branchTargetIdx(w, i);
      if (tgt !== null && tgt >= 0 && tgt < n) {
        leaders.add(tgt);
      }
    }
  }

  const regions: ScannedRegion[] = [];
  let curStart: number | null = null;

  const flush = (endIdx: number) => {
    if (curStart === null) return;
    if (endIdx - curStart >= 2) {
      const slice = words.slice(curStart, endIdx);
      const insns = slice.map((w, j) => decodeArm64Word(w, (curStart! + j) * 4));
      regions.push({
        index: regions.length,
        startIdx: curStart,
        endIdx,
        startByte: curStart * 4,
        endByte: endIdx * 4,
        words: slice,
        insns,
        relocFree: true,
        wins: detectRegionWins(slice, insns),
      });
    }
    curStart = null;
  };

  for (let i = 0; i < n; i++) {
    if (blocked.has(i)) {
      flush(i);
      continue;
    }
    if (leaders.has(i) && curStart !== null) {
      flush(i);
    }
    if (curStart === null) {
      curStart = i;
    }
  }
  flush(n);

  return regions;
}
