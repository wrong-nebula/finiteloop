/**
 * Static ISA side-channel & microarchitecture analyzer for ARM64 disassembly.
 */

import type { DecodedInsn } from './arm64Decoder';

export type BadgeKind =
  | 'SECRET-BRANCH'
  | 'SECRET-TABLE'
  | 'SECRET-ADDR'
  | 'VAR-TIME-DIV'
  | 'STACK-SPILL'
  | 'HW-CRYPTO'
  | 'WIDEN-BLOAT';

export interface AuditedLine extends DecodedInsn {
  badges: BadgeKind[];
  severity: 'ok' | 'warn' | 'critical' | 'hw';
  tooltip?: string;
}

export interface StaticAuditSummary {
  bytes: number;
  insns: number;
  branches: number;
  tableLoads: number;
  varTimeDivs: number;
  stackOps: number;
  hwCryptoOps: number;
  verdict: 'CT-CLEAN' | 'TIMING-RISK' | 'HW-ACCELERATED';
  lines: AuditedLine[];
}

export function auditArm64Static(insns: DecodedInsn[]): StaticAuditSummary {
  let branches = 0;
  let tableLoads = 0;
  let varTimeDivs = 0;
  let stackOps = 0;
  let hwCryptoOps = 0;

  const lines: AuditedLine[] = insns.map((ins, idx) => {
    const m = ins.mnemonic.toLowerCase();
    const ops = ins.operands.toLowerCase();
    const badges: BadgeKind[] = [];
    let severity: AuditedLine['severity'] = 'ok';
    let tooltip: string | undefined;

    if (m.startsWith('b.') || m === 'cbz' || m === 'cbnz' || m === 'tbz' || m === 'tbnz') {
      branches++;
      badges.push('SECRET-BRANCH');
      severity = 'critical';
      tooltip = 'Conditional branch: leaks secret operands via branch-predictor / execution-path timing if predicate depends on secret state.';
    }

    if (
      (m === 'ldrb' || m === 'ldrh' || m === 'ldr' || m === 'ldrsb' || m === 'ldrsh' || m === 'ldrsw') &&
      /\[x\d+,\s*[xw]\d+/.test(ops)
    ) {
      tableLoads++;
      badges.push('SECRET-TABLE');
      severity = 'critical';
      tooltip = 'Register-indexed memory load: classic Bernstein cache-timing leak if index depends on secret key or plaintext (e.g. AES S-box).';
    }

    if (
      idx > 0 &&
      (m === 'ldrb' || m === 'ldrh' || m === 'ldr' || m === 'ldrsb' || m === 'ldrsh' || m === 'ldrsw')
    ) {
      for (let back = 1; back <= 3 && idx - back >= 0; back++) {
        const prev = insns[idx - back];
        const pm = prev.mnemonic.toLowerCase();
        const prevDst = prev.operands.toLowerCase().split(',')[0]?.trim();
        if (pm === 'csel') {
          if (prevDst && /^x\d+$/.test(prevDst) && (ops.includes(`[${prevDst}]`) || ops.includes(`[${prevDst},`))) {
            tableLoads++;
            badges.push('SECRET-ADDR');
            severity = 'critical';
            tooltip = 'Branchless secret-address load (`csel` pointer -> `ldr`): LLVM SimplifySelectOps hoists loads into pointer select, leaking choice through cache/DIT timing.';
            break;
          }
        } else if (prevDst && /^x\d+$/.test(prevDst) && (ops.includes(`[${prevDst}]`) || ops.includes(`[${prevDst},`))) {
          // Base pointer register was redefined by a non-csel instruction before the load
          break;
        }
      }
    }

    if (m === 'udiv' || m === 'sdiv' || m === 'fdiv' || m === 'fsqrt') {
      varTimeDivs++;
      badges.push('VAR-TIME-DIV');
      severity = 'critical';
      tooltip = 'Hardware variable-time divider: latency depends on operand bit-width / leading zeros unless operands are strictly public.';
    }

    if (ops.includes('[sp') || ops.startsWith('sp,') || ops.includes(', sp')) {
      stackOps++;
      badges.push('STACK-SPILL');
      if (severity === 'ok') severity = 'warn';
      tooltip = tooltip ?? 'Stack frame / volatile spill traffic — often forced by `volatile` CT barriers and eliminable via NEON registers.';
    }

    if (m.startsWith('ushll') || m.startsWith('sshll')) {
      badges.push('WIDEN-BLOAT');
      if (severity === 'ok') severity = 'warn';
      tooltip = tooltip ?? 'Redundant NEON lane-widening shift emitted by Clang auto-vectorizer — replaceable with single-instruction `umaxv.4s`.';
    }

    if (
      m.startsWith('aese') || m.startsWith('aesd') || m.startsWith('aesmc') || m.startsWith('aesimc') ||
      m.startsWith('xar') || m.startsWith('eor3') || m.startsWith('bcax') || m.startsWith('rax1') ||
      m.startsWith('pmull') || (m === 'msr' && ops.includes('dit')) || m.startsWith('tbl')
    ) {
      hwCryptoOps++;
      badges.push('HW-CRYPTO');
      if (severity === 'ok') severity = 'hw';
      tooltip = tooltip ?? 'Apple Silicon constant-time hardware crypto / SIMD permute instruction (zero cache-line side channel).';
    }

    return { ...ins, badges, severity, tooltip };
  });

  const verdict: StaticAuditSummary['verdict'] =
    tableLoads > 0 || varTimeDivs > 0 || branches > 0
      ? 'TIMING-RISK'
      : hwCryptoOps > 0
        ? 'HW-ACCELERATED'
        : 'CT-CLEAN';

  return {
    bytes: insns.length * 4,
    insns: insns.length,
    branches,
    tableLoads,
    varTimeDivs,
    stackOps,
    hwCryptoOps,
    verdict,
    lines,
  };
}
