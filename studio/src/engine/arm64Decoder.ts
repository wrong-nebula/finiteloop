/**
 * Pure TypeScript ARM64 (AArch64) instruction decoder.
 * Decodes raw 32-bit little-endian instruction words into clean Apple-style assembly.
 */

export interface DecodedInsn {
  offset: number;
  word: number;
  hex: string;
  mnemonic: string;
  operands: string;
  text: string;
}

const COND_NAMES = [
  'eq', 'ne', 'hs', 'lo', 'mi', 'pl', 'vs', 'vc',
  'hi', 'ls', 'ge', 'lt', 'gt', 'le', 'al', 'nv',
];

const SHIFT_NAMES = ['lsl', 'lsr', 'asr', 'ror'];
const EXTEND_NAMES = ['uxtb', 'uxth', 'uxtw', 'uxtx', 'sxtb', 'sxth', 'sxtw', 'sxtx'];

function gpReg(idx: number, is64: boolean, spFor31 = false): string {
  if (idx === 31) {
    if (spFor31) return is64 ? 'sp' : 'wsp';
    return is64 ? 'xzr' : 'wzr';
  }
  return `${is64 ? 'x' : 'w'}${idx}`;
}

function signExt(val: number, bits: number): number {
  const shift = 32 - bits;
  return (val << shift) >> shift;
}

function hexImm(n: number | bigint): string {
  if (typeof n === 'bigint') {
    return n < 0n ? `-0x${(-n).toString(16)}` : `0x${n.toString(16)}`;
  }
  return n < 0 ? `-0x${(-n).toString(16)}` : `0x${n.toString(16)}`;
}

/** Decode ARM64 logical bitmask immediate (`N`, `immr`, `imms`). */
export function decodeBitmaskImm(nBit: number, imms: number, immr: number, is64: boolean): bigint | null {
  const len = highestSetBit(((nBit & 1) << 6) | ((~imms) & 0x3f));
  if (len < 1) return null;
  const esize = 1 << len;
  const levels = esize - 1;
  const s = imms & levels;
  const r = immr & levels;
  if (s === levels) return null;
  const welem = (1n << BigInt(s + 1)) - 1n;
  const esizeBig = BigInt(esize);
  const rBig = BigInt(r);
  const rotated = ((welem >> rBig) | (welem << (esizeBig - rBig))) & ((1n << esizeBig) - 1n);
  let res = 0n;
  const totalBits = is64 ? 64 : 32;
  for (let pos = 0; pos < totalBits; pos += esize) {
    res |= rotated << BigInt(pos);
  }
  return res;
}

function highestSetBit(v: number): number {
  for (let i = 6; i >= 0; i--) {
    if ((v >>> i) & 1) return i;
  }
  return -1;
}

export function parseWordsHex(input: string): number[] {
  const tokens = input
    .replace(/[,;\n\r\t]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  const words: number[] = [];
  for (const t of tokens) {
    const clean = t.replace(/^0x/i, '');
    if (!/^[0-9a-fA-F]{1,8}$/.test(clean)) {
      throw new Error(`Invalid 32-bit ARM64 hex word: "${t}"`);
    }
    words.push(parseInt(clean, 16) >>> 0);
  }
  return words;
}

export function decodeArm64Word(word: number, offset: number): DecodedInsn {
  const u = word >>> 0;
  const hex = u.toString(16).padStart(8, '0');
  const mk = (mnemonic: string, operands = ''): DecodedInsn => ({
    offset,
    word: u,
    hex,
    mnemonic,
    operands,
    text: operands ? `${mnemonic}\t${operands}` : mnemonic,
  });

  // Exact common encodings
  if (u === 0xd65f03c0) return mk('ret');
  if (u === 0xd503201f) return mk('nop');
  if (((u & 0xffffff3f) >>> 0) === 0xd503241f) return mk('bti');
  if (((u & 0xfffff0ff) >>> 0) === 0xd503405f) {
    const crm = (u >>> 8) & 0xf;
    return mk('msr', `dit, #${hexImm(crm)}`);
  }

  // Unconditional branch / call (`b`, `bl`)
  if ((u & 0x7c000000) === 0x14000000) {
    const isBl = (u >>> 31) === 1;
    const imm26 = signExt(u & 0x03ffffff, 26) * 4;
    const target = offset + imm26;
    return mk(isBl ? 'bl' : 'b', `0x${(target >>> 0).toString(16)}`);
  }

  // Conditional branch `b.<cond>`
  if ((u & 0xff000010) === 0x54000000) {
    const cond = COND_NAMES[u & 0xf];
    const imm19 = signExt((u >>> 5) & 0x7ffff, 19) * 4;
    const target = offset + imm19;
    return mk(`b.${cond}`, `0x${(target >>> 0).toString(16)}`);
  }

  // `cbz` / `cbnz`
  if ((u & 0x7e000000) === 0x34000000) {
    const is64 = (u >>> 31) === 1;
    const op = (u >>> 24) & 1;
    const rt = u & 0x1f;
    const imm19 = signExt((u >>> 5) & 0x7ffff, 19) * 4;
    const target = offset + imm19;
    return mk(op ? 'cbnz' : 'cbz', `${gpReg(rt, is64)}, 0x${(target >>> 0).toString(16)}`);
  }

  // `tbz` / `tbnz`
  if ((u & 0x7e000000) === 0x36000000) {
    const b5 = (u >>> 31) & 1;
    const op = (u >>> 24) & 1;
    const b40 = (u >>> 19) & 0x1f;
    const bit = (b5 << 5) | b40;
    const imm14 = signExt((u >>> 5) & 0x3fff, 14) * 4;
    const rt = u & 0x1f;
    const target = offset + imm14;
    return mk(op ? 'tbnz' : 'tbz', `${gpReg(rt, b5 === 1)}, #${hexImm(bit)}, 0x${(target >>> 0).toString(16)}`);
  }

  // `br` / `blr` / `ret xn`
  if (((u & 0xfffffc1f) >>> 0) === 0xd61f0000) return mk('br', gpReg((u >>> 5) & 0x1f, true));
  if (((u & 0xfffffc1f) >>> 0) === 0xd63f0000) return mk('blr', gpReg((u >>> 5) & 0x1f, true));
  if (((u & 0xfffffc1f) >>> 0) === 0xd65f0000) return mk('ret', gpReg((u >>> 5) & 0x1f, true));

  // `adr` / `adrp`
  if ((u & 0x1f000000) === 0x10000000) {
    const isPage = (u >>> 31) === 1;
    const immlo = (u >>> 29) & 3;
    const immhi = (u >>> 5) & 0x7ffff;
    const imm = signExt((immhi << 2) | immlo, 21);
    const rd = u & 0x1f;
    if (isPage) {
      return mk('adrp', `${gpReg(rd, true)}, #${hexImm(imm * 4096)}`);
    }
    return mk('adr', `${gpReg(rd, true)}, #${hexImm(imm)}`);
  }

  // Add/Sub immediate (`add`, `adds`, `sub`, `subs`, `cmp`, `cmn`, `mov sp`)
  if ((u & 0x1f000000) === 0x11000000) {
    const is64 = (u >>> 31) === 1;
    const isSub = ((u >>> 30) & 1) === 1;
    const setFlags = ((u >>> 29) & 1) === 1;
    const sh = ((u >>> 22) & 1) ? 12 : 0;
    const imm12 = ((u >>> 10) & 0xfff) << sh;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    if (setFlags && rd === 31) {
      return mk(isSub ? 'cmp' : 'cmn', `${gpReg(rn, is64, true)}, #${hexImm(imm12)}`);
    }
    if (!setFlags && !isSub && imm12 === 0 && (rd === 31 || rn === 31)) {
      return mk('mov', `${gpReg(rd, is64, true)}, ${gpReg(rn, is64, true)}`);
    }
    const mnem = (isSub ? 'sub' : 'add') + (setFlags ? 's' : '');
    return mk(mnem, `${gpReg(rd, is64, !setFlags)}, ${gpReg(rn, is64, true)}, #${hexImm(imm12)}`);
  }

  // Logical immediate (`and`, `orr`, `eor`, `ands`, `tst`, `mov`)
  if ((u & 0x1f800000) === 0x12000000) {
    const is64 = (u >>> 31) === 1;
    const opc = (u >>> 29) & 3;
    const nBit = (u >>> 22) & 1;
    const immr = (u >>> 16) & 0x3f;
    const imms = (u >>> 10) & 0x3f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const imm = decodeBitmaskImm(nBit, imms, immr, is64);
    if (imm !== null) {
      if (opc === 3 && rd === 31) {
        return mk('tst', `${gpReg(rn, is64)}, #${hexImm(imm)}`);
      }
      if (opc === 1 && rn === 31) {
        return mk('mov', `${gpReg(rd, is64, true)}, #${hexImm(imm)}`);
      }
      const mnems = ['and', 'orr', 'eor', 'ands'];
      return mk(mnems[opc], `${gpReg(rd, is64, opc !== 3)}, ${gpReg(rn, is64)}, #${hexImm(imm)}`);
    }
  }

  // Move wide immediate (`movn`, `movz`, `movk`)
  if ((u & 0x1f800000) === 0x12800000) {
    const is64 = (u >>> 31) === 1;
    const opc = (u >>> 29) & 3;
    const hw = ((u >>> 21) & 3) * 16;
    const imm16 = (u >>> 5) & 0xffff;
    const rd = u & 0x1f;
    if (opc === 2) {
      if (hw === 0) return mk('mov', `${gpReg(rd, is64)}, #${hexImm(imm16)}`);
      return mk('movz', `${gpReg(rd, is64)}, #${hexImm(imm16)}, lsl #${hw}`);
    }
    if (opc === 0) {
      const val = is64
        ? (~(BigInt(imm16) << BigInt(hw))) & 0xffffffffffffffffn
        : (~(imm16 << hw)) >>> 0;
      if (hw === 0) return mk('mov', `${gpReg(rd, is64)}, #${hexImm(val)}`);
      return mk('movn', `${gpReg(rd, is64)}, #${hexImm(imm16)}, lsl #${hw}`);
    }
    if (opc === 3) {
      return mk('movk', `${gpReg(rd, is64)}, #${hexImm(imm16)}${hw ? `, lsl #${hw}` : ''}`);
    }
  }

  // Bitfield (`sbfm`, `bfm`, `ubfm` -> `lsr`, `lsl`, `asr`, `ubfx`, `sbfx`, `bfi`, `uxtb`, `uxth`)
  if ((u & 0x1f800000) === 0x13000000) {
    const is64 = (u >>> 31) === 1;
    const opc = (u >>> 29) & 3;
    const immr = (u >>> 16) & 0x3f;
    const imms = (u >>> 10) & 0x3f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const maxBit = is64 ? 63 : 31;
    if (opc === 2) {
      // UBFM
      if (imms === maxBit) return mk('lsr', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${immr}`);
      if (imms + 1 === immr) return mk('lsl', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${maxBit - imms}`);
      if (imms >= immr) return mk('ubfx', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${immr}, #${imms - immr + 1}`);
      return mk('ubfiz', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${maxBit + 1 - immr}, #${imms + 1}`);
    }
    if (opc === 0) {
      // SBFM
      if (imms === maxBit) return mk('asr', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${immr}`);
      if (imms >= immr) return mk('sbfx', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${immr}, #${imms - immr + 1}`);
      return mk('sbfiz', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${maxBit + 1 - immr}, #${imms + 1}`);
    }
    if (opc === 1) {
      if (imms < immr) return mk('bfi', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${maxBit + 1 - immr}, #${imms + 1}`);
      return mk('bfxil', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${immr}, #${imms - immr + 1}`);
    }
  }

  // Extract (`extr` / `ror`)
  if ((u & 0x1f800000) === 0x13800000) {
    const is64 = (u >>> 31) === 1;
    const rm = (u >>> 16) & 0x1f;
    const imms = (u >>> 10) & 0x3f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    if (rn === rm) return mk('ror', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, #${imms}`);
    return mk('extr', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}, #${imms}`);
  }

  // Logical shifted register (`and`, `bic`, `orr`, `orn`, `eor`, `eon`, `ands`, `bics`, `mov`, `mvn`, `tst`)
  if ((u & 0x1f000000) === 0x0a000000) {
    const is64 = (u >>> 31) === 1;
    const opc = (u >>> 29) & 3;
    const shift = (u >>> 22) & 3;
    const inv = (u >>> 21) & 1;
    const rm = (u >>> 16) & 0x1f;
    const imm6 = (u >>> 10) & 0x3f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const shStr = imm6 ? `, ${SHIFT_NAMES[shift]} #${imm6}` : '';
    if (opc === 1 && inv === 0 && rn === 31 && imm6 === 0) {
      return mk('mov', `${gpReg(rd, is64)}, ${gpReg(rm, is64)}`);
    }
    if (opc === 1 && inv === 1 && rn === 31) {
      return mk('mvn', `${gpReg(rd, is64)}, ${gpReg(rm, is64)}${shStr}`);
    }
    if (opc === 3 && inv === 0 && rd === 31) {
      return mk('tst', `${gpReg(rn, is64)}, ${gpReg(rm, is64)}${shStr}`);
    }
    const table = [
      ['and', 'bic'],
      ['orr', 'orn'],
      ['eor', 'eon'],
      ['ands', 'bics'],
    ];
    return mk(table[opc][inv], `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}${shStr}`);
  }

  // Add/Sub shifted register (`add`, `adds`, `sub`, `subs`, `cmp`, `neg`)
  if ((u & 0x1f200000) === 0x0b000000) {
    const is64 = (u >>> 31) === 1;
    const isSub = ((u >>> 30) & 1) === 1;
    const setFlags = ((u >>> 29) & 1) === 1;
    const shift = (u >>> 22) & 3;
    const rm = (u >>> 16) & 0x1f;
    const imm6 = (u >>> 10) & 0x3f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const shStr = imm6 ? `, ${SHIFT_NAMES[shift]} #${imm6}` : '';
    if (setFlags && rd === 31) {
      return mk(isSub ? 'cmp' : 'cmn', `${gpReg(rn, is64)}, ${gpReg(rm, is64)}${shStr}`);
    }
    if (isSub && rn === 31) {
      return mk(setFlags ? 'negs' : 'neg', `${gpReg(rd, is64)}, ${gpReg(rm, is64)}${shStr}`);
    }
    return mk((isSub ? 'sub' : 'add') + (setFlags ? 's' : ''), `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}${shStr}`);
  }

  // Add/Sub with carry (`adc`, `adcs`, `sbc`, `sbcs`)
  if ((u & 0x1fe0fc00) === 0x1a000000) {
    const is64 = (u >>> 31) === 1;
    const isSub = ((u >>> 30) & 1) === 1;
    const setFlags = ((u >>> 29) & 1) === 1;
    const rm = (u >>> 16) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    return mk((isSub ? 'sbc' : 'adc') + (setFlags ? 's' : ''), `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}`);
  }

  // Conditional compare (`ccmp`, `ccmn` reg/imm)
  if ((u & 0x1fe00410) === 0x1a400000) {
    const is64 = (u >>> 31) === 1;
    const isSub = ((u >>> 30) & 1) === 1;
    const isImm = ((u >>> 11) & 1) === 1;
    const rmOrImm = (u >>> 16) & 0x1f;
    const cond = COND_NAMES[(u >>> 12) & 0xf];
    const rn = (u >>> 5) & 0x1f;
    const nzcv = u & 0xf;
    const rhs = isImm ? `#${hexImm(rmOrImm)}` : gpReg(rmOrImm, is64);
    return mk(isSub ? 'ccmp' : 'ccmn', `${gpReg(rn, is64)}, ${rhs}, #${hexImm(nzcv)}, ${cond}`);
  }

  // Conditional select (`csel`, `csinc`, `csinv`, `csneg`, `cset`, `csetm`)
  if ((u & 0x1fe00800) === 0x1a800000) {
    const is64 = (u >>> 31) === 1;
    const op = (u >>> 30) & 1;
    const op2 = (u >>> 10) & 3;
    const rm = (u >>> 16) & 0x1f;
    const condIdx = (u >>> 12) & 0xf;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    if (op === 0 && op2 === 1 && rn === 31 && rm === 31) {
      return mk('cset', `${gpReg(rd, is64)}, ${COND_NAMES[condIdx ^ 1]}`);
    }
    if (op === 1 && op2 === 0 && rn === 31 && rm === 31) {
      return mk('csetm', `${gpReg(rd, is64)}, ${COND_NAMES[condIdx ^ 1]}`);
    }
    const mnem = op === 0 ? (op2 === 0 ? 'csel' : 'csinc') : (op2 === 0 ? 'csinv' : 'csneg');
    return mk(mnem, `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}, ${COND_NAMES[condIdx]}`);
  }

  // Data-processing 2-source (`udiv`, `sdiv`, `lsl`, `lsr`, `asr`, `ror`)
  if ((u & 0x5fe00000) === 0x1ac00000) {
    const is64 = (u >>> 31) === 1;
    const rm = (u >>> 16) & 0x1f;
    const opcode = (u >>> 10) & 0x3f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const map: Record<number, string> = {
      0x02: 'udiv', 0x03: 'sdiv', 0x08: 'lsl', 0x09: 'lsr', 0x0a: 'asr', 0x0b: 'ror',
    };
    if (map[opcode]) {
      return mk(map[opcode], `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}`);
    }
  }

  // Multiply (`madd`, `msub`, `mul`)
  if ((u & 0x7fe00000) === 0x1b000000) {
    const is64 = (u >>> 31) === 1;
    const rm = (u >>> 16) & 0x1f;
    const o0 = (u >>> 15) & 1;
    const ra = (u >>> 10) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    if (o0 === 0 && ra === 31) return mk('mul', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}`);
    return mk(o0 ? 'msub' : 'madd', `${gpReg(rd, is64)}, ${gpReg(rn, is64)}, ${gpReg(rm, is64)}, ${gpReg(ra, is64)}`);
  }

  // Load/Store pair (`ldp`, `stp` — GP 32/64 & SIMD s/d/q)
  if ((u & 0x3a000000) === 0x28000000) {
    const opc = (u >>> 30) & 3;
    const isSimd = ((u >>> 26) & 1) === 1;
    const mode = (u >>> 23) & 3; // 1=post, 2=signed-off, 3=pre
    const isLoad = ((u >>> 22) & 1) === 1;
    const imm7 = signExt((u >>> 15) & 0x7f, 7);
    const rt2 = (u >>> 10) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rt = u & 0x1f;
    let scale = 4;
    let r1 = '';
    let r2 = '';
    if (isSimd) {
      const pfx = opc === 0 ? 's' : opc === 1 ? 'd' : 'q';
      scale = opc === 0 ? 4 : opc === 1 ? 8 : 16;
      r1 = `${pfx}${rt}`;
      r2 = `${pfx}${rt2}`;
    } else {
      const is64 = opc === 2;
      scale = is64 ? 8 : 4;
      r1 = gpReg(rt, is64);
      r2 = gpReg(rt2, is64);
    }
    const offBytes = imm7 * scale;
    const base = gpReg(rn, true, true);
    let mem = `[${base}]`;
    if (mode === 1) mem = `[${base}], #${hexImm(offBytes)}`;
    else if (mode === 3) mem = `[${base}, #${hexImm(offBytes)}]!`;
    else if (offBytes !== 0) mem = `[${base}, #${hexImm(offBytes)}]`;
    return mk(isLoad ? 'ldp' : 'stp', `${r1}, ${r2}, ${mem}`);
  }

  // Load/Store unsigned immediate (`ldr`, `str`, `ldrb`, `strb`, `ldrh`, `strh`, SIMD `ldr q/d/s`)
  if ((u & 0x3b000000) === 0x39000000) {
    const size = (u >>> 30) & 3;
    const isSimd = ((u >>> 26) & 1) === 1;
    const opc = (u >>> 22) & 3;
    const imm12 = (u >>> 10) & 0xfff;
    const rn = (u >>> 5) & 0x1f;
    const rt = u & 0x1f;
    const base = gpReg(rn, true, true);
    if (isSimd) {
      const isLoad = (opc & 1) === 1;
      const is128 = (opc & 2) !== 0 && size === 0;
      const scale = is128 ? 16 : 1 << size;
      const pfx = is128 ? 'q' : ['b', 'h', 's', 'd'][size];
      const off = imm12 * scale;
      return mk(isLoad ? 'ldr' : 'str', `${pfx}${rt}, [${base}${off ? `, #${hexImm(off)}` : ''}]`);
    } else {
      const scale = 1 << size;
      const off = imm12 * scale;
      const isLoad = opc !== 0;
      const is64 = size === 3 || opc === 2;
      const mnem =
        size === 0 ? (isLoad ? (opc >= 2 ? 'ldrsb' : 'ldrb') : 'strb') :
        size === 1 ? (isLoad ? (opc >= 2 ? 'ldrsh' : 'ldrh') : 'strh') :
        size === 2 ? (isLoad ? (opc >= 2 ? 'ldrsw' : 'ldr') : 'str') :
        (isLoad ? 'ldr' : 'str');
      return mk(mnem, `${gpReg(rt, is64)}, [${base}${off ? `, #${hexImm(off)}` : ''}]`);
    }
  }

  // Load/Store register-indexed (`ldrb w, [xBase, xIdx]`, `ldr x, [xBase, xIdx, lsl #3]`, etc.)
  if ((u & 0x3b200c00) === 0x38200800) {
    const size = (u >>> 30) & 3;
    const isSimd = ((u >>> 26) & 1) === 1;
    const opc = (u >>> 22) & 3;
    const rm = (u >>> 16) & 0x1f;
    const option = (u >>> 13) & 7;
    const sBit = (u >>> 12) & 1;
    const rn = (u >>> 5) & 0x1f;
    const rt = u & 0x1f;
    const base = gpReg(rn, true, true);
    const idxIs64 = (option & 1) === 1;
    const idxReg = gpReg(rm, idxIs64);
    const extMod =
      option === 3
        ? (sBit ? `, lsl #${size}` : '')
        : `, ${EXTEND_NAMES[option]}${sBit ? ` #${size}` : ''}`;
    if (!isSimd) {
      const isLoad = opc !== 0;
      const is64 = size === 3 || opc === 2;
      const mnem =
        size === 0 ? (isLoad ? (opc >= 2 ? 'ldrsb' : 'ldrb') : 'strb') :
        size === 1 ? (isLoad ? (opc >= 2 ? 'ldrsh' : 'ldrh') : 'strh') :
        size === 2 ? (isLoad ? (opc >= 2 ? 'ldrsw' : 'ldr') : 'str') :
        (isLoad ? 'ldr' : 'str');
      return mk(mnem, `${gpReg(rt, is64)}, [${base}, ${idxReg}${extMod}]`);
    }
  }

  // Load/Store unscaled immediate (`ldur`, `stur`) & pre/post-indexed (`ldr`, `str` imm9)
  if ((u & 0x3b200000) === 0x38000000) {
    const mode = (u >>> 10) & 3;
    if (mode === 0 || mode === 1 || mode === 3) {
      const size = (u >>> 30) & 3;
      const isSimd = ((u >>> 26) & 1) === 1;
      const opc = (u >>> 22) & 3;
      const imm9 = signExt((u >>> 12) & 0x1ff, 9);
      const rn = (u >>> 5) & 0x1f;
      const rt = u & 0x1f;
      const base = gpReg(rn, true, true);
      const addrStr =
        mode === 1
          ? `[${base}], #${hexImm(imm9)}`
          : mode === 3
            ? `[${base}, #${hexImm(imm9)}]!`
            : `[${base}${imm9 ? `, #${hexImm(imm9)}` : ''}]`;
      if (isSimd) {
        const isLoad = (opc & 1) === 1;
        const is128 = (opc & 2) !== 0 && size === 0;
        const pfx = is128 ? 'q' : ['b', 'h', 's', 'd'][size];
        const mnem = mode === 0 ? (isLoad ? 'ldur' : 'stur') : (isLoad ? 'ldr' : 'str');
        return mk(mnem, `${pfx}${rt}, ${addrStr}`);
      } else {
        const isLoad = opc !== 0;
        const is64 = size === 3 || opc === 2;
        const mnem =
          mode === 0
            ? (size === 0 ? (isLoad ? (opc >= 2 ? 'ldursb' : 'ldurb') : 'sturb') :
               size === 1 ? (isLoad ? (opc >= 2 ? 'ldursh' : 'ldurh') : 'sturh') :
               size === 2 ? (isLoad ? (opc >= 2 ? 'ldursw' : 'ldur') : 'stur') :
               (isLoad ? 'ldur' : 'stur'))
            : (size === 0 ? (isLoad ? (opc >= 2 ? 'ldrsb' : 'ldrb') : 'strb') :
               size === 1 ? (isLoad ? (opc >= 2 ? 'ldrsh' : 'ldrh') : 'strh') :
               size === 2 ? (isLoad ? (opc >= 2 ? 'ldrsw' : 'ldr') : 'str') :
               (isLoad ? 'ldr' : 'str'));
        return mk(mnem, `${gpReg(rt, is64)}, ${addrStr}`);
      }
    }
  }

  // `fmov` between GP and SIMD scalar (`fmov w/x, s/d` and `fmov s/d, w/x`)
  if (((u & 0x7f3efc00) >>> 0) === 0x1e260000) {
    const sf = (u >>> 31) & 1;
    const ftype = (u >>> 22) & 3;
    const opcode = (u >>> 16) & 7;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const fpPfx = ftype === 0 ? 's' : 'd';
    if (opcode === 6) return mk('fmov', `${gpReg(rd, sf === 1)}, ${fpPfx}${rn}`);
    if (opcode === 7) return mk('fmov', `${fpPfx}${rd}, ${gpReg(rn, sf === 1)}`);
  }

  // FEAT_SHA3 `xar.2d vd, vn, vm, #imm6`
  if (((u & 0xffe00000) >>> 0) === 0xce800000) {
    const rm = (u >>> 16) & 0x1f;
    const imm6 = (u >>> 10) & 0x3f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    return mk('xar.2d', `v${rd}, v${rn}, v${rm}, #${hexImm(imm6)}`);
  }

  // FEAT_SHA3 `eor3.16b vd, vn, vm, va`
  if (((u & 0xffe08000) >>> 0) === 0xce000000) {
    const rm = (u >>> 16) & 0x1f;
    const ra = (u >>> 10) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    return mk('eor3.16b', `v${rd}, v${rn}, v${rm}, v${ra}`);
  }

  // FEAT_SHA3 `bcax.16b vd, vn, vm, va`
  if (((u & 0xffe08000) >>> 0) === 0xce200000) {
    const rm = (u >>> 16) & 0x1f;
    const ra = (u >>> 10) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    return mk('bcax.16b', `v${rd}, v${rn}, v${rm}, v${ra}`);
  }

  // FEAT_SHA3 `rax1.2d vd, vn, vm`
  if (((u & 0xffe0fc00) >>> 0) === 0xce608c00) {
    const rm = (u >>> 16) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    return mk('rax1.2d', `v${rd}, v${rn}, v${rm}`);
  }

  // NEON 3-same `add` / `sub` (`add.16b/8h/4s/2d`, `sub.16b/8h/4s/2d`)
  if (((u & 0x9f20fc00) >>> 0) === 0x0e208400) {
    const q = (u >>> 30) & 1;
    const uBit = (u >>> 29) & 1;
    const sz = (u >>> 22) & 3;
    const rm = (u >>> 16) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const arr = q ? ['16b', '8h', '4s', '2d'][sz] : ['8b', '4h', '2s', '1d'][sz];
    return mk(`${uBit ? 'sub' : 'add'}.${arr}`, `v${rd}, v${rn}, v${rm}`);
  }

  // NEON `sli` shift left & insert (`sli.16b/8h/4s/2d`)
  if (((u & 0xbf80fc00) >>> 0) === 0x2f005400) {
    const q = (u >>> 30) & 1;
    const immh = (u >>> 19) & 0xf;
    const immb = (u >>> 16) & 7;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const imm7 = (immh << 3) | immb;
    let arr = '2d';
    let sh = 0;
    if (immh >= 8) { arr = '2d'; sh = imm7 - 64; }
    else if (immh >= 4) { arr = q ? '4s' : '2s'; sh = imm7 - 32; }
    else if (immh >= 2) { arr = q ? '8h' : '4h'; sh = imm7 - 16; }
    else { arr = q ? '16b' : '8b'; sh = imm7 - 8; }
    return mk(`sli.${arr}`, `v${rd}, v${rn}, #${hexImm(sh)}`);
  }

  // FEAT_AES (`aese`, `aesd`, `aesmc`, `aesimc`)
  if ((u & 0xfffffc00) === 0x4e284800) return mk('aese.16b', `v${u & 31}, v${(u >>> 5) & 31}`);
  if ((u & 0xfffffc00) === 0x4e285800) return mk('aesd.16b', `v${u & 31}, v${(u >>> 5) & 31}`);
  if ((u & 0xfffffc00) === 0x4e286800) return mk('aesmc.16b', `v${u & 31}, v${(u >>> 5) & 31}`);
  if ((u & 0xfffffc00) === 0x4e287800) return mk('aesimc.16b', `v${u & 31}, v${(u >>> 5) & 31}`);

  // NEON 3-same bitwise (`and`, `bic`, `orr`, `orn`, `eor`, `bsl`, `bit`, `bif`)
  if ((u & 0x9f20fc00) === 0x0e201c00) {
    const q = (u >>> 30) & 1;
    const uBit = (u >>> 29) & 1;
    const sz = (u >>> 22) & 3;
    const rm = (u >>> 16) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const arr = q ? '16b' : '8b';
    if (uBit === 0 && sz === 2 && rn === rm) {
      return mk(`mov.${arr}`, `v${rd}, v${rn}`);
    }
    const names = uBit === 0 ? ['and', 'bic', 'orr', 'orn'] : ['eor', 'bsl', 'bit', 'bif'];
    return mk(`${names[sz]}.${arr}`, `v${rd}, v${rn}, v${rm}`);
  }

  // NEON `cmeq` 3-same
  if ((u & 0xbf20fc00) === 0x2e208c00) {
    const q = (u >>> 30) & 1;
    const sz = (u >>> 22) & 3;
    const rm = (u >>> 16) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const arr = q ? ['16b', '8h', '4s', '2d'][sz] : ['8b', '4h', '2s', '1d'][sz];
    return mk(`cmeq.${arr}`, `v${rd}, v${rn}, v${rm}`);
  }

  // NEON `ext.16b` / `ext.8b`
  if ((u & 0xbfe08400) === 0x2e000000) {
    const q = (u >>> 30) & 1;
    const rm = (u >>> 16) & 0x1f;
    const imm4 = (u >>> 11) & 0xf;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    return mk(q ? 'ext.16b' : 'ext.8b', `v${rd}, v${rn}, v${rm}, #${hexImm(imm4)}`);
  }

  // NEON `umaxv` across vector
  if ((u & 0xbf3ffc00) === 0x2e30a800) {
    const q = (u >>> 30) & 1;
    const sz = (u >>> 22) & 3;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const dstPfx = ['b', 'h', 's'][sz] ?? 's';
    const arr = q ? ['16b', '8h', '4s'][sz] : ['8b', '4h', '2s'][sz];
    return mk(`umaxv.${arr}`, `${dstPfx}${rd}, v${rn}`);
  }

  // NEON `dup` general (`dup.4s vd, wn`) & `dup` element (`dup.2d vd, vn.d[idx]`)
  if ((u & 0xbfe0fc00) === 0x0e000c00) {
    const q = (u >>> 30) & 1;
    const imm5 = (u >>> 16) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const arr = (imm5 & 1) ? (q ? '16b' : '8b') : (imm5 & 2) ? (q ? '8h' : '4h') : (imm5 & 4) ? (q ? '4s' : '2s') : '2d';
    return mk(`dup.${arr}`, `v${rd}, ${gpReg(rn, arr === '2d')}`);
  }
  if ((u & 0xbfe0fc00) === 0x0e000400) {
    const q = (u >>> 30) & 1;
    const imm5 = (u >>> 16) & 0x1f;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const arr = (imm5 & 1) ? (q ? '16b' : '8b') : (imm5 & 2) ? (q ? '8h' : '4h') : (imm5 & 4) ? (q ? '4s' : '2s') : '2d';
    const lane = (imm5 & 1) ? (imm5 >>> 1) : (imm5 & 2) ? (imm5 >>> 2) : (imm5 & 4) ? (imm5 >>> 3) : (imm5 >>> 4);
    const lchar = arr.slice(-1);
    return mk(`dup.${arr}`, `v${rd}, v${rn}.${lchar}[${lane}]`);
  }

  // NEON `ushll`/`ushll2`/`sshll`/`sshll2`
  if ((u & 0x9f80fc00) === 0x0f00a400) {
    const q = (u >>> 30) & 1;
    const uBit = (u >>> 29) & 1;
    const immh = (u >>> 19) & 0xf;
    const immb = (u >>> 16) & 7;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const pfx = (uBit ? 'ushll' : 'sshll') + (q ? '2' : '');
    let arr = '8h';
    let sh = 0;
    if (immh === 1) { arr = '8h'; sh = immb; }
    else if (immh === 2) { arr = '4s'; sh = immb; }
    else if (immh === 4) { arr = '2d'; sh = immb; }
    else if (immh >= 2 && immh < 4) { arr = '4s'; sh = ((immh - 2) << 3) | immb; }
    else if (immh >= 4 && immh < 8) { arr = '2d'; sh = ((immh - 4) << 3) | immb; }
    return mk(`${pfx}.${arr}`, `v${rd}, v${rn}, #${hexImm(sh)}`);
  }

  // NEON `ushr` & `shl` by immediate
  if ((u & 0xbf80fc00) === 0x2f000400 || (u & 0xbf80fc00) === 0x0f005400) {
    const isShl = ((u >>> 10) & 0x3f) === 0x15;
    const q = (u >>> 30) & 1;
    const immh = (u >>> 19) & 0xf;
    const immb = (u >>> 16) & 7;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const imm7 = (immh << 3) | immb;
    let arr = '2d';
    let sh = 0;
    if (immh >= 8) { arr = '2d'; sh = isShl ? imm7 - 64 : 128 - imm7; }
    else if (immh >= 4) { arr = q ? '4s' : '2s'; sh = isShl ? imm7 - 32 : 64 - imm7; }
    else if (immh >= 2) { arr = q ? '8h' : '4h'; sh = isShl ? imm7 - 16 : 32 - imm7; }
    else { arr = q ? '16b' : '8b'; sh = isShl ? imm7 - 8 : 16 - imm7; }
    return mk(`${isShl ? 'shl' : 'ushr'}.${arr}`, `v${rd}, v${rn}, #${hexImm(sh)}`);
  }

  // NEON `rev64`
  if ((u & 0xbf3ffc00) === 0x0e200800) {
    const q = (u >>> 30) & 1;
    const sz = (u >>> 22) & 3;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const arr = q ? ['16b', '8h', '4s'][sz] : ['8b', '4h', '2s'][sz];
    return mk(`rev64.${arr ?? '4s'}`, `v${rd}, v${rn}`);
  }

  // NEON `tbl.16b`
  if ((u & 0xbfe09c00) === 0x0e000000) {
    const q = (u >>> 30) & 1;
    const rm = (u >>> 16) & 0x1f;
    const len = ((u >>> 13) & 3) + 1;
    const rn = (u >>> 5) & 0x1f;
    const rd = u & 0x1f;
    const regs = Array.from({ length: len }, (_, i) => `v${(rn + i) & 31}`).join(', ');
    return mk(q ? 'tbl.16b' : 'tbl.8b', `v${rd}, {${regs}}, v${rm}`);
  }

  return mk('.word', `0x${hex}`);
}

export function disassembleArm64(words: number[]): DecodedInsn[] {
  return words.map((w, i) => decodeArm64Word(w, i * 4));
}
