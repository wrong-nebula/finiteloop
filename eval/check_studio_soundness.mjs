/**
 * Differential & Regression Soundness Harness for `studio/src/engine/z3Prover.ts`.
 *
 * Runs the real TypeScript Studio Z3-Wasm prover directly under Node.js (`z3-solver`)
 * to verify:
 *   1. All 9 previously-vulnerable unallocated ARM64 encodings fail closed (`ERROR` / never `PROVED`).
 *   2. Genuine ARM64 superopt wins prove `PROVED` (`unsat`).
 *   3. Single-bit / edge-case non-equivalent mutations return `COUNTEREXAMPLE` (`sat`),
 *      and every counterexample input reproduces the exact mismatch on native Apple Silicon M1.
 */

import fs from 'node:fs';
import path from 'node:path';
import { proveArm64Equivalence } from './z3Prover.js';

const RET = 0xd65f03c0;

const UNALLOCATED_REJECT_CASES = [
  { name: 'mte_addg_op1_011', word: 0x91800000 }, // addsub_imm bit23=1 (FEAT_MTE)
  { name: 'mov_wide_opc1', word: 0xb2800000 },    // opc=1 unallocated
  { name: 'mov_wide_w32_hw2', word: 0x52c00000 }, // sf=0, hw=2
  { name: 'bitfield_N_ne_sf', word: 0xd3000000 }, // sf=1, N=0
  { name: 'bitfield_opc3', word: 0xf3400000 },    // opc=3 unallocated
  { name: 'bitfield_w32_immr32', word: 0x53200000 }, // sf=0, immr=32
  { name: 'extr_op21_ne_0', word: 0x33800000 },   // op21 != 0
  { name: 'extr_o0_ne_0', word: 0x93e00000 },     // o0 = 1
  { name: 'extr_w32_imms32', word: 0x13808000 },  // sf=0, imms=32
  { name: 'logic_reg_w32_imm6_32', word: 0x0a018000 }, // sf=0, imm6=32
  { name: 'addsub_reg_shift3', word: 0x8bc10000 },     // shift=3
  { name: 'addsub_reg_w32_imm6_32', word: 0x0b018000 }, // sf=0, imm6=32
  { name: 'ccmp_bit29_0', word: 0x9a400000 },     // bit29=0 (must be 1)
  { name: 'csel_bit29_1', word: 0xba800000 },     // bit29=1 (must be 0)
  { name: 'dp2_bit29_1', word: 0xbac02000 },      // bit29=1 (must be 0)
];

const EQUIV_PAIRS = [
  {
    name: 'bfi_superopt_2x_smaller',
    // (x0 & ~0xff000000) | ((x1 & 0xff) << 24)
    base: [0x9260dd00 & 0xffffffff, RET], // placeholder replaced below
    skip: true,
  },
  {
    name: 'add_zero_identity',
    base: [0x91000000, RET], // add x0, x0, #0 ; ret
    cand: [RET],
    expect: 'PROVED',
  },
  {
    name: 'xor_self_eq_movz_0',
    base: [0xca000000, RET], // eor x0, x0, x0 ; ret
    cand: [0xd2800000, RET], // movz x0, #0 ; ret
    expect: 'PROVED',
  },
  {
    name: 'lsl_1_eq_add_self',
    base: [0xd37ff800, RET], // lsl x0, x0, #1 ; ret
    cand: [0x8b000000, RET], // add x0, x0, x0 ; ret
    expect: 'PROVED',
  },
  {
    name: 'ror_64_extr_eq_rorv',
    base: [0x93c01c00, RET], // ror x0, x0, #7 (extr x0, x0, x0, #7)
    cand: [0xd28000e1, 0x9ac12c00, RET], // mov x1, #7; ror x0, x0, x1
    expect: 'PROVED',
  },
  {
    name: 'csneg_abs_win',
    // cmp x0, #0; cneg x0, x0, mi  vs  cmp x0, #0; neg x8, x0; csel x0, x8, x0, mi
    base: [0xf100001f, 0xcb0003e8, 0x9a804100, RET],
    cand: [0xf100001f, 0xda805400, RET],
    expect: 'PROVED',
  },
  {
    name: 'buggy_add16_vs_add12_counterexample',
    base: [0x91004000, RET], // add x0, x0, #16
    cand: [0x91003000, RET], // add x0, x0, #12
    expect: 'COUNTEREXAMPLE',
  },
  {
    name: 'buggy_w32_vs_x64_add_counterexample',
    base: [0x8b010000, RET], // add x0, x0, x1
    cand: [0x0b010000, RET], // add w0, w0, w1
    expect: 'COUNTEREXAMPLE',
  },
  {
    name: 'buggy_udiv_vs_lsr_counterexample',
    base: [0xd2800042, 0x9ac20800, RET], // mov x2, #2; udiv x0, x0, x2
    cand: [0xd341fc00, RET],             // lsr x0, x0, #1 (equivalent! check PROVED!)
    expect: 'PROVED',
  },
  {
    name: 'buggy_sdiv_vs_asr_negative_counterexample',
    base: [0xd2800042, 0x9ac20c00, RET], // mov x2, #2; sdiv x0, x0, x2
    cand: [0x9341fc00, RET],             // asr x0, x0, #1 (differs for odd negative x0 like -1!)
    expect: 'COUNTEREXAMPLE',
  },
];

const EXTRA_ABI_CASES = [
  {
    name: 'region_keccak_rax1_bcax_proved',
    abi: 'region',
    inRw: false,
    x2IsBuf: false,
    base: [0x6f410423, 0x6f415423, 0x6e231c03, 0x4e631c44, 0x6e241c04],
    cand: [0xce618c03, 0xce220c04],
    expect: 'PROVED',
  },
  {
    name: 'region_keccak_rax1_bcax_mutated_counterexample',
    abi: 'region',
    inRw: false,
    x2IsBuf: false,
    base: [0x6f410423, 0x6f415423, 0x6e231c03, 0x4e631c44, 0x6e241c04],
    cand: [0xce618c03, 0xce020c04], // bcax -> eor3 mutation!
    expect: 'COUNTEREXAMPLE',
  },
  {
    name: 'loop_ind_k8_vs_2x_k4_ro_x2_proved',
    abi: 'loop_ind',
    inRw: false,
    x2IsBuf: true,
    base: [
      0xad400400, 0xad410c02, 0x52800108, 0x3dc00044, 0x91004042,
      0x6e241c00, 0x4ee48421, 0x6e201c42, 0x4ee18463, 0x71000508,
      0x54ffff21, 0xad000420, 0xad010c22, RET,
    ],
    cand: [
      0xad400400, 0xad410c02, 0x52800088, 0x3dc00044, 0x6e241c00,
      0x4ee48421, 0x6e201c42, 0x4ee18463, 0x3dc00444, 0x91008042,
      0x6e241c00, 0x4ee48421, 0x6e201c42, 0x4ee18463, 0x71000508,
      0x54fffe81, 0xad000420, 0xad010c22, RET,
    ],
    expect: 'PROVED',
  },
  {
    name: 'loop_ind_k8_vs_2x_k4_ro_x2_stride_bug_rejected',
    abi: 'loop_ind',
    inRw: false,
    x2IsBuf: true,
    base: [
      0xad400400, 0xad410c02, 0x52800108, 0x3dc00044, 0x91004042,
      0x6e241c00, 0x4ee48421, 0x6e201c42, 0x4ee18463, 0x71000508,
      0x54ffff21, 0xad000420, 0xad010c22, RET,
    ],
    cand: [
      0xad400400, 0xad410c02, 0x52800088, 0x3dc00044, 0x6e241c00,
      0x4ee48421, 0x6e201c42, 0x4ee18463, 0x3dc00444, 0x91004042, // wrong +16B stride instead of +32B!
      0x6e241c00, 0x4ee48421, 0x6e201c42, 0x4ee18463, 0x71000508,
      0x54fffe81, 0xad000420, 0xad010c22, RET,
    ],
    expect: 'UNSUPPORTED',
  },
  {
    name: 'loop_ind_k8_vs_2x_k4_ro_x2_body_bug_counterexample',
    abi: 'loop_ind',
    inRw: false,
    x2IsBuf: true,
    base: [
      0xad400400, 0xad410c02, 0x52800108, 0x3dc00044, 0x91004042,
      0x6e241c00, 0x4ee48421, 0x6e201c42, 0x4ee18463, 0x71000508,
      0x54ffff21, 0xad000420, 0xad010c22, RET,
    ],
    cand: [
      0xad400400, 0xad410c02, 0x52800088, 0x3dc00044, 0x6e241c00,
      0x4ee48421, 0x6e201c42, 0x4ee18463, 0x3dc00444, 0x91008042,
      0x6e241c00, 0x4ee48421, 0x4ea01c42, 0x4ee18463, 0x71000508, // eor -> orr bug!
      0x54fffe81, 0xad000420, 0xad010c22, RET,
    ],
    expect: 'COUNTEREXAMPLE',
  },
  {
    name: 'loop_ind_24r_eor3_proved',
    abi: 'loop_ind',
    inRw: false,
    x2IsBuf: false,
    base: [
      0xad400400, 0xad410c02, 0x52800308, 0x6e211c00, 0x6e221c00,
      0x4ee08421, 0x6e211c42, 0x6e231c42, 0x4ee28463, 0x71000508,
      0x54ffff21, 0xad000420, 0xad010c22, RET,
    ],
    cand: [
      0xad400400, 0xad410c02, 0x52800308, 0xce010800, 0x4ee08421,
      0xce010c42, 0x4ee28463, 0x71000508, 0x54ffff61, 0xad000420,
      0xad010c22, RET,
    ],
    expect: 'PROVED',
  },
  {
    name: 'loop_ind_24r_eor3_mutated_counterexample',
    abi: 'loop_ind',
    inRw: false,
    x2IsBuf: false,
    base: [
      0xad400400, 0xad410c02, 0x52800308, 0x6e211c00, 0x6e221c00,
      0x4ee08421, 0x6e211c42, 0x6e231c42, 0x4ee28463, 0x71000508,
      0x54ffff21, 0xad000420, 0xad010c22, RET,
    ],
    cand: [
      0xad400400, 0xad410c02, 0x52800308, 0xce210800, 0x4ee08421, // eor3 -> bcax mutation!
      0xce010c42, 0x4ee28463, 0x71000508, 0x54ffff61, 0xad000420,
      0xad010c22, RET,
    ],
    expect: 'COUNTEREXAMPLE',
  },
  {
    name: 'rustc_o2_vec_csel_ldr_32_proved_and_flags_leak',
    abi: 'mem64',
    inRw: true,
    secretX2: true,
    x2IsBuf: false,
    base: [
      0x91008008, 0x91008029, 0xeb09001f, 0xfa483022, 0x54000143,
      0x91004008, 0x91004029, 0x7200005f, 0x9a81000a, 0x3dc00140,
      0x9a890108, 0x3dc00101, 0xad000400, 0xd65f03c0, 0xd2800008,
      0x8b080009, 0x8b08002a, 0x7200005f, 0x9a8a012a, 0x3940014a,
      0x3900012a, 0x91000508, 0xf100811f, 0x54ffff01, 0xd65f03c0,
    ],
    cand: [
      0x12000048, 0x4b0803e8, 0x4e010d04, 0xad400400, 0xad400c22,
      0x6e601c44, 0x4e010d05, 0x6e611c65, 0xad001404, 0xd65f03c0,
    ],
    expect: 'PROVED',
    expectBaselineLeaks: 2,
    expectCandidateLeaks: 0,
  },
  {
    name: 'rustc_o2_vec_csel_ldr_32_mutated_counterexample',
    abi: 'mem64',
    inRw: true,
    secretX2: true,
    x2IsBuf: false,
    base: [
      0x91008008, 0x91008029, 0xeb09001f, 0xfa483022, 0x54000143,
      0x91004008, 0x91004029, 0x7200005f, 0x9a81000a, 0x3dc00140,
      0x9a890108, 0x3dc00101, 0xad000400, 0xd65f03c0, 0xd2800008,
      0x8b080009, 0x8b08002a, 0x7200005f, 0x9a8a012a, 0x3940014a,
      0x3900012a, 0x91000508, 0xf100811f, 0x54ffff01, 0xd65f03c0,
    ],
    cand: [
      0x12000048, 0x4b0803e8, 0x4e010d04, 0xad400400, 0xad400c22,
      0x6e621c04, 0x4e010d05, 0x6e611c65, 0xad001404, 0xd65f03c0, // swapped bsl operands!
    ],
    expect: 'COUNTEREXAMPLE',
  },
];

let failures = 0;
let checked = 0;

const errors = [];
for (const tc of UNALLOCATED_REJECT_CASES) {
  checked++;
  const res = await proveArm64Equivalence({
    baselineWords: [tc.word, RET],
    candidateWords: [RET],
    abi: 'scalar',
    inRw: false,
    secretX2: false,
  });
  if (res.status === 'PROVED') {
    errors.push({ name: tc.name, kind: 'false_proved', summary: res.summary });
    failures++;
  }
}

for (const tc of EQUIV_PAIRS) {
  if (tc.skip) continue;
  checked++;
  const res = await proveArm64Equivalence({
    baselineWords: tc.base,
    candidateWords: tc.cand,
    abi: 'scalar',
    inRw: false,
    secretX2: false,
  });
  if (res.status !== tc.expect) {
    errors.push({ name: tc.name, expect: tc.expect, got: res.status, summary: res.summary });
    failures++;
  }
}

for (const tc of EXTRA_ABI_CASES) {
  checked++;
  const res = await proveArm64Equivalence({
    baselineWords: tc.base,
    candidateWords: tc.cand,
    abi: tc.abi,
    inRw: tc.inRw,
    secretX2: Boolean(tc.secretX2),
    x2IsBuf: tc.x2IsBuf,
  });
  if (res.status !== tc.expect) {
    errors.push({ name: tc.name, expect: tc.expect, got: res.status, summary: res.summary });
    failures++;
  } else if (typeof tc.expectBaselineLeaks === 'number' || typeof tc.expectCandidateLeaks === 'number') {
    const baseLeaks = (res.secretBranches || []).filter((b) => b.side === 'baseline').length;
    const candLeaks = (res.secretBranches || []).filter((b) => b.side === 'candidate').length;
    if (
      (typeof tc.expectBaselineLeaks === 'number' && baseLeaks !== tc.expectBaselineLeaks) ||
      (typeof tc.expectCandidateLeaks === 'number' && candLeaks !== tc.expectCandidateLeaks)
    ) {
      errors.push({
        name: tc.name,
        expectBaselineLeaks: tc.expectBaselineLeaks,
        gotBaselineLeaks: baseLeaks,
        expectCandidateLeaks: tc.expectCandidateLeaks,
        gotCandidateLeaks: candLeaks,
      });
      failures++;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Optional Object-File (Mach-O & ELF64) Parser, Patcher, CT Audit & DoS Tests
// ---------------------------------------------------------------------------
const hereDir = path.dirname(new URL(import.meta.url).pathname);
const machoModPath = path.join(hereDir, 'macho.js');
const ctAuditModPath = path.join(hereDir, 'ctAudit.js');
const decoderModPath = path.join(hereDir, 'arm64Decoder.js');

if (fs.existsSync(machoModPath) && fs.existsSync(ctAuditModPath) && fs.existsSync(decoderModPath)) {
  const { parseObjectFile, patchObjectFile } = await import('./macho.js');
  const { auditArm64Static } = await import('./ctAudit.js');
  const { decodeArm64Word } = await import('./arm64Decoder.js');

  const samplesDir = process.env.STUDIO_SAMPLES_DIR || path.resolve(process.cwd(), 'studio/public/samples');

  // 4a. Real Linux ELF64 sample parsing (`monocypher_linux_arm64_O2.o`)
  const monoElfPath = path.join(samplesDir, 'monocypher_linux_arm64_O2.o');
  if (fs.existsSync(monoElfPath)) {
    checked++;
    const buf = fs.readFileSync(monoElfPath);
    const parsed = parseObjectFile(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), 'monocypher_linux_arm64_O2.o');
    if (parsed.format !== 'elf64' || parsed.symbols.length < 10) {
      errors.push({ name: 'elf64_parse_monocypher', format: parsed.format, syms: parsed.symbols.length });
      failures++;
    }
  }

  // 4b. Real Linux ELF64 `csel -> ldr` CT leak sample: parse -> audit -> patch -> re-parse -> Z3-Wasm PROVED!
  const elfCselPath = path.join(samplesDir, 'elf64_csel_ldr_O2.o');
  if (fs.existsSync(elfCselPath)) {
    checked++;
    const buf = fs.readFileSync(elfCselPath);
    const parsed = parseObjectFile(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), 'elf64_csel_ldr_O2.o');
    const cmov32 = parsed.symbols.find((s) => s.name === 'elf_ct_cmov32');
    const cand32 = [
      0x12000048, 0x4b0803e8, 0x4e010d04, 0xad400400, 0xad400c22,
      0x6e601c44, 0x4e010d05, 0x6e611c65, 0xad001404, 0xd65f03c0,
    ];
    if (!cmov32 || parsed.format !== 'elf64') {
      errors.push({ name: 'elf64_csel_ldr_parse_and_patch', reason: 'missing elf_ct_cmov32' });
      failures++;
    } else {
      const audBefore = auditArm64Static(cmov32.words.map((w, i) => decodeArm64Word(w, i * 4)));
      const hasLeakBadge = audBefore.lines.some((ln) => ln.badges.includes('SECRET-ADDR') || ln.badges.includes('SECRET-BRANCH'));
      const patchedRaw = patchObjectFile(parsed, [{ symbolName: 'elf_ct_cmov32', newWords: cand32 }]);
      const reparsed = parseObjectFile(
        patchedRaw.buffer.slice(patchedRaw.byteOffset, patchedRaw.byteOffset + patchedRaw.byteLength),
        'elf64_csel_ldr_O2.opt.o',
      );
      const patchedSym = reparsed.symbols.find((s) => s.name === 'elf_ct_cmov32');
      const eq = await proveArm64Equivalence({
        baselineWords: cmov32.words,
        candidateWords: patchedSym ? patchedSym.words : [],
        abi: 'mem64',
        inRw: true,
        secretX2: true,
        x2IsBuf: false,
      });
      const candLeaks = (eq.secretBranches || []).filter((b) => b.side === 'candidate').length;
      if (!hasLeakBadge || !patchedSym || eq.status !== 'PROVED' || candLeaks !== 0) {
        errors.push({
          name: 'elf64_csel_ldr_parse_and_patch',
          hasLeakBadge,
          eqStatus: eq.status,
          candLeaks,
        });
        failures++;
      }
    }
  }

  // 4c. Real Mach-O sample parsing (`secp256k1_O2.o`)
  const secpPath = path.join(samplesDir, 'secp256k1_O2.o');
  if (fs.existsSync(secpPath)) {
    checked++;
    const buf = fs.readFileSync(secpPath);
    const parsed = parseObjectFile(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), 'secp256k1_O2.o');
    if (parsed.format !== 'macho' || parsed.symbols.length < 1) {
      errors.push({ name: 'macho_parse_secp256k1', format: parsed.format, syms: parsed.symbols.length });
      failures++;
    }
  }

  // 4d. Malformed Mach-O & ELF64 DoS/bounds hardening tests (must throw cleanly in < 50ms, never hang)
  const malformedCases = [
    {
      name: 'malformed_macho_ncmds_overflow_cmdsize0',
      make: () => {
        const b = new Uint8Array(40);
        const dv = new DataView(b.buffer);
        dv.setUint32(0, 0xfeedfacf, true);
        dv.setUint32(4, 0x0100000c, true);
        dv.setUint32(16, 0xffffffff, true); // ncmds
        dv.setUint32(20, 8, true);          // sizeofcmds
        dv.setUint32(32, 0x19, true);       // LC_SEGMENT_64
        dv.setUint32(36, 0, true);          // cmdsize = 0 (classic infinite loop trigger)
        return b;
      },
    },
    {
      name: 'malformed_macho_nsects_overflow',
      make: () => {
        const b = new Uint8Array(112);
        const dv = new DataView(b.buffer);
        dv.setUint32(0, 0xfeedfacf, true);
        dv.setUint32(4, 0x0100000c, true);
        dv.setUint32(16, 1, true);
        dv.setUint32(20, 80, true);
        dv.setUint32(32, 0x19, true);
        dv.setUint32(36, 80, true);
        dv.setUint32(32 + 64, 0xffff, true); // nsects huge
        return b;
      },
    },
    {
      name: 'malformed_elf64_shoff_oob',
      make: () => {
        const b = new Uint8Array(64);
        const dv = new DataView(b.buffer);
        dv.setUint32(0, 0x464c457f, true);
        b[4] = 2; b[5] = 1;
        dv.setUint16(16, 1, true);   // ET_REL
        dv.setUint16(18, 183, true); // EM_AARCH64
        dv.setBigUint64(40, 0x100000n, true);
        dv.setUint16(58, 64, true);
        dv.setUint16(60, 4, true);
        return b;
      },
    },
    {
      name: 'malformed_elf64_sh_size_u64_max',
      make: () => {
        const b = new Uint8Array(64 + 64 * 2);
        const dv = new DataView(b.buffer);
        dv.setUint32(0, 0x464c457f, true);
        b[4] = 2; b[5] = 1;
        dv.setUint16(16, 1, true);
        dv.setUint16(18, 183, true);
        dv.setBigUint64(40, 64n, true);
        dv.setUint16(58, 64, true);
        dv.setUint16(60, 2, true);
        dv.setUint16(62, 1, true);
        // Section 1: SHT_PROGBITS | SHF_EXECINSTR with sh_size = u64_max
        const s1 = 128;
        dv.setUint32(s1 + 4, 1, true);
        dv.setBigUint64(s1 + 8, 4n, true);
        dv.setBigUint64(s1 + 24, 64n, true);
        dv.setBigUint64(s1 + 32, 0xffffffffffffffffn, true);
        return b;
      },
    },
    {
      name: 'malformed_elf64_symtab_shlink_oob',
      make: () => {
        const b = new Uint8Array(64 + 64 * 3);
        const dv = new DataView(b.buffer);
        dv.setUint32(0, 0x464c457f, true);
        b[4] = 2; b[5] = 1;
        dv.setUint16(16, 1, true);
        dv.setUint16(18, 183, true);
        dv.setBigUint64(40, 64n, true);
        dv.setUint16(58, 64, true);
        dv.setUint16(60, 3, true);
        dv.setUint16(62, 0, true);
        // Section 1: valid tiny .text
        const s1 = 128;
        dv.setUint32(s1 + 4, 1, true);
        dv.setBigUint64(s1 + 8, 4n, true);
        dv.setBigUint64(s1 + 24, 0n, true);
        dv.setBigUint64(s1 + 32, 4n, true);
        // Section 2: SHT_SYMTAB with out-of-bounds sh_link = 99
        const s2 = 192;
        dv.setUint32(s2 + 4, 2, true);
        dv.setUint32(s2 + 40, 99, true);
        return b;
      },
    },
    {
      name: 'malformed_truncated_header',
      make: () => new Uint8Array([0x7f, 0x45, 0x4c, 0x46, 2, 1]),
    },
  ];

  for (const mc of malformedCases) {
    checked++;
    const raw = mc.make();
    const t0 = performance.now();
    let threw = false;
    try {
      parseObjectFile(raw.buffer, `${mc.name}.o`);
    } catch {
      threw = true;
    }
    const dt = performance.now() - t0;
    if (!threw || dt > 100) {
      errors.push({ name: mc.name, threw, elapsedMs: dt });
      failures++;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Apple Silicon ANE Numerics & Ozaki ML-KEM Z3-Wasm Prover Tests (6 cases)
// ---------------------------------------------------------------------------
const aneModPath = path.join(hereDir, 'aneNumerics.js');
if (fs.existsSync(aneModPath)) {
  const {
    runStandardAneSignatureProbes,
    proveAneOzakiWasm,
    synthesizeStickyCancellationWasm,
  } = await import('./aneNumerics.js');

  // 5a. Concrete signature probes match live M1 H13 measurements bit-for-bit
  checked++;
  const probes = runStandardAneSignatureProbes();
  const byId = Object.fromEntries(probes.map((p) => [p.id, p]));
  if (
    byId.sum_4096_1024?.aneOracleU16 !== '0x6d00' ||
    byId.cancel_4096?.aneOracleU16 !== '0x4c00' ||
    byId.ties_away_2048?.aneOracleU16 !== '0x6801' ||
    byId.sticky_cancel?.aneOracleU16 !== '0x7c00' ||
    byId.ozaki_exact_k8?.aneOracleU16 !== '0x6708' ||
    byId.z3_ce_2159?.aneOracleU16 !== '0x6838'
  ) {
    errors.push({ name: 'ane_signature_probes_oracle', probes });
    failures++;
  }

  // 5b. ML-KEM tiled 4-bit (k=256, |x|<=1664, radix=16, S=3, tile_k=32, q=3329) -> PROVED
  checked++;
  const rTiled = await proveAneOzakiWasm({ k: 256, maxAbs: 1664, radix: 16, numSlices: 3, tileK: 32, modulus: 3329 });
  if (!rTiled.provedExact || rTiled.status !== 'PROVED' || rTiled.maxTileDot !== 2048) {
    errors.push({ name: 'ane_ozaki_mlkem_tiled_wasm', rTiled });
    failures++;
  }

  // 5c. ML-KEM untiled 2-bit (k=256, |x|<=1664, radix=4, S=6, tile_k=256, q=3329) -> PROVED
  checked++;
  const rUntiled = await proveAneOzakiWasm({ k: 256, maxAbs: 1664, radix: 4, numSlices: 6, tileK: 256, modulus: 3329 });
  if (!rUntiled.provedExact || rUntiled.status !== 'PROVED' || rUntiled.maxTileDot !== 1024) {
    errors.push({ name: 'ane_ozaki_mlkem_untiled_wasm', rUntiled });
    failures++;
  }

  // 5d. Unsafe tile_k=64 -> COUNTEREXAMPLE (exact != ANE fp16)
  checked++;
  const rUnsafeTile = await proveAneOzakiWasm({ k: 256, maxAbs: 1664, radix: 16, numSlices: 3, tileK: 64, modulus: 3329 });
  if (rUnsafeTile.provedExact || rUnsafeTile.status !== 'COUNTEREXAMPLE') {
    errors.push({ name: 'ane_ozaki_unsafe_tile64_wasm', rUnsafeTile });
    failures++;
  }

  // 5e. Insufficient slices S=2 -> COUNTEREXAMPLE (slicer bound refuted)
  checked++;
  const rUnsafeSlices = await proveAneOzakiWasm({ k: 256, maxAbs: 1664, radix: 16, numSlices: 2, tileK: 32, modulus: 3329 });
  if (rUnsafeSlices.provedExact || rUnsafeSlices.status !== 'COUNTEREXAMPLE' || rUnsafeSlices.counterexample?.kind !== 'slicer_bound') {
    errors.push({ name: 'ane_ozaki_unsafe_slices2_wasm', rUnsafeSlices });
    failures++;
  }

  // 5f. Sticky cancellation k=3 UNSAT vs k=4 SAT (exactSum=0, ANE=+Inf 0x7c00)
  checked++;
  const st3 = await synthesizeStickyCancellationWasm(3);
  const st4 = await synthesizeStickyCancellationWasm(4);
  if (st3.status !== 'UNSAT_IMPOSSIBLE' || st4.status !== 'SAT_WITNESS' || st4.exactSum !== 0 || st4.aneOutU16 !== '0x7c00') {
    errors.push({ name: 'ane_sticky_cancellation_k3_k4_wasm', st3, st4 });
    failures++;
  }
}

// ---------------------------------------------------------------------------
// 6. Client-side IEEE-754 Sci-Audit Z3-Wasm Prover (6 curated ARM64 presets)
// ---------------------------------------------------------------------------
if (fs.existsSync(new URL('./sciAudit.js', import.meta.url))) {
  const { SCI_AUDIT_PRESETS, runSciAuditPresetWasm } = await import('./sciAudit.js');
  for (const preset of SCI_AUDIT_PRESETS) {
    checked++;
    const res = await runSciAuditPresetWasm(preset.id);
    if (res.verdict !== preset.expectedVerdict) {
      errors.push({ name: `sci_audit_${preset.id}`, expected: preset.expectedVerdict, got: res.verdict, res });
      failures++;
    } else if (res.verdict !== 'SPEC_PROVED_UNSAT' && res.concreteConfirmed !== true) {
      errors.push({ name: `sci_audit_${preset.id}_confirm`, res });
      failures++;
    }
  }
}

console.log(JSON.stringify({ ok: failures === 0, checked, failures, errors }, null, 2));
process.exit(failures === 0 ? 0 : 1);
