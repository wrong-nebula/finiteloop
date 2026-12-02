/**
 * Pure TypeScript 64-bit ARM64 Mach-O & Linux AArch64 ELF64 relocatable object (`.o`) parser.
 * Mirrors `anc_opt/macho_rewriter.py` and `anc_opt/elf_rewriter.py` 100% client-side in the browser.
 */

export type ObjectFormat = 'macho' | 'elf64';

export interface MachOSymbol {
  name: string;
  offset: number;
  fileOffset: number;
  sectionName?: string;
  size: number;
  allocatedSize: number;
  words: number[];
  wordsHex: string;
  relocCount: number;
  relocOffsets: number[];
  isLeafCandidate: boolean;
}

export interface ParsedMachO {
  format: ObjectFormat;
  filename: string;
  fileSize: number;
  textFileOff: number;
  textSize: number;
  relocTotal: number;
  rawBytes: Uint8Array;
  symbols: MachOSymbol[];
}

export interface MachOPatchSpec {
  symbolName: string;
  newWords: number[];
}

const MH_MAGIC_64 = 0xfeedfacf;
const ELF_MAGIC_LE = 0x464c457f; // \x7fELF
const CPU_TYPE_ARM64 = 0x0100000c;
const LC_SEGMENT_64 = 0x19;
const LC_SYMTAB = 0x02;
const ET_REL = 1;
const EM_AARCH64 = 183;
const SHT_PROGBITS = 1;
const SHT_SYMTAB = 2;
const SHT_RELA = 4;
const SHT_REL = 9;
const SHF_EXECINSTR = 0x4n;
const ARM64_MAPPING_SYM_RE = /^\$[xdta](?:\.|$)/;

function readCString(bytes: Uint8Array, offset: number, maxLen?: number): string {
  const end = maxLen !== undefined ? Math.min(bytes.length, offset + maxLen) : bytes.length;
  let i = offset;
  while (i < end && bytes[i] !== 0) i++;
  return new TextDecoder('ascii').decode(bytes.subarray(offset, i));
}

export function parseMachOObject(buffer: ArrayBuffer, filename = 'dropped.o'): ParsedMachO {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (bytes.length < 32) {
    throw new Error('File is too small to be a 64-bit Mach-O object.');
  }

  const magic = view.getUint32(0, true);
  if (magic === ELF_MAGIC_LE) {
    return parseElf64Object(buffer, filename);
  }
  if (magic !== MH_MAGIC_64) {
    throw new Error(`Not a 64-bit ARM64 Mach-O or ELF64 object file (magic=0x${magic.toString(16)}).`);
  }

  const cputype = view.getUint32(4, true);
  if (cputype !== CPU_TYPE_ARM64) {
    throw new Error(`Expected ARM64 Mach-O (0x0100000c), got cputype=0x${cputype.toString(16)}.`);
  }

  const ncmds = view.getUint32(16, true);
  const sizeofcmds = view.getUint32(20, true);
  const maxCmds = Math.floor((bytes.length - 32) / 8);
  if (ncmds > maxCmds || sizeofcmds > bytes.length - 32) {
    throw new Error(`Malformed Mach-O header: ncmds=${ncmds}, sizeofcmds=${sizeofcmds} exceed file length ${bytes.length}.`);
  }
  const cmdsEnd = sizeofcmds > 0 ? 32 + sizeofcmds : bytes.length;
  let cmdOff = 32;

  let textFileOff = -1;
  let textSize = 0;
  let textAddr = 0;
  let textSectIdx = -1;
  let reloff = 0;
  let nreloc = 0;

  let symoff = 0;
  let nsyms = 0;
  let stroff = 0;
  let strsize = 0;

  let globalSectIdx = 0;

  for (let c = 0; c < ncmds; c++) {
    if (cmdOff + 8 > cmdsEnd) {
      throw new Error(`Truncated Mach-O load command at offset ${cmdOff}.`);
    }
    const cmd = view.getUint32(cmdOff, true);
    const cmdsize = view.getUint32(cmdOff + 4, true);
    if (cmdsize < 8 || cmdOff + cmdsize > cmdsEnd) {
      throw new Error(`Invalid Mach-O load command size (${cmdsize}) at offset ${cmdOff}.`);
    }

    if (cmd === LC_SEGMENT_64) {
      if (cmdsize < 72) {
        throw new Error(`Truncated LC_SEGMENT_64 (cmdsize=${cmdsize}) at offset ${cmdOff}.`);
      }
      const nsects = view.getUint32(cmdOff + 64, true);
      const maxSects = Math.floor((cmdsize - 72) / 80);
      if (nsects > maxSects) {
        throw new Error(`Malformed LC_SEGMENT_64 nsects=${nsects} exceeds command size ${cmdsize}.`);
      }
      let sectOff = cmdOff + 72;
      for (let s = 0; s < nsects; s++) {
        globalSectIdx++;
        const sectname = readCString(bytes, sectOff, 16);
        const segname = readCString(bytes, sectOff + 16, 16);
        if (sectname === '__text' && segname === '__TEXT') {
          textAddr = Number(view.getBigUint64(sectOff + 32, true));
          textSize = Number(view.getBigUint64(sectOff + 40, true));
          textFileOff = view.getUint32(sectOff + 48, true);
          reloff = view.getUint32(sectOff + 56, true);
          nreloc = view.getUint32(sectOff + 60, true);
          textSectIdx = globalSectIdx;
        }
        sectOff += 80;
      }
    } else if (cmd === LC_SYMTAB) {
      if (cmdsize < 24) {
        throw new Error(`Truncated LC_SYMTAB (cmdsize=${cmdsize}) at offset ${cmdOff}.`);
      }
      symoff = view.getUint32(cmdOff + 8, true);
      nsyms = view.getUint32(cmdOff + 12, true);
      stroff = view.getUint32(cmdOff + 16, true);
      strsize = view.getUint32(cmdOff + 20, true);
    }

    cmdOff += cmdsize;
  }

  if (textFileOff < 0 || textSectIdx < 0) {
    throw new Error('Mach-O object contains no __TEXT,__text section.');
  }
  if (textFileOff > bytes.length || textSize > bytes.length - textFileOff) {
    throw new Error('Mach-O __TEXT,__text section exceeds file bounds.');
  }
  if (nreloc > 0 && (reloff > bytes.length || nreloc > Math.floor((bytes.length - reloff) / 8))) {
    throw new Error('Mach-O relocation table exceeds file bounds.');
  }
  if (nsyms > 0 && (symoff > bytes.length || nsyms > Math.floor((bytes.length - symoff) / 16))) {
    throw new Error('Mach-O symbol table exceeds file bounds.');
  }
  if (strsize > 0 && (stroff > bytes.length || strsize > bytes.length - stroff)) {
    throw new Error('Mach-O string table exceeds file bounds.');
  }

  // Parse relocation offsets in __text (each relocation_info is 8 bytes; r_address is int32 at +0)
  const relocOffsets: number[] = [];
  for (let i = 0; i < nreloc; i++) {
    const ro = reloff + i * 8;
    if (ro + 8 <= bytes.length) {
      const rAddr = view.getInt32(ro, true);
      if (rAddr >= 0) relocOffsets.push(rAddr);
    }
  }

  // Parse symbol table entries inside __TEXT,__text
  const rawSyms: { name: string; offset: number }[] = [];
  for (let i = 0; i < nsyms; i++) {
    const so = symoff + i * 16;
    if (so + 16 > bytes.length) break;
    const nStrx = view.getUint32(so, true);
    const nType = bytes[so + 4];
    const nSect = bytes[so + 5];
    const nValue = Number(view.getBigUint64(so + 8, true));

    // Skip STAB debug symbols (nType & 0xe0)
    if ((nType & 0xe0) !== 0) continue;
    if (nSect !== textSectIdx) continue;
    const relOffset = nValue - textAddr;
    if (relOffset < 0 || relOffset >= textSize) continue;

    const name = nStrx < strsize ? readCString(bytes, stroff + nStrx) : `sym_${i}`;
    if (!name || name.startsWith('ltmp') || name.startsWith('L')) continue;
    rawSyms.push({ name, offset: relOffset });
  }

  // Sort by offset and deduplicate aliases at the same offset
  rawSyms.sort((a, b) => a.offset - b.offset);
  const deduped: { name: string; offset: number }[] = [];
  for (const s of rawSyms) {
    if (deduped.length > 0 && deduped[deduped.length - 1].offset === s.offset) {
      // Prefer non-underscore-prefixed or shorter public name if alias
      continue;
    }
    deduped.push(s);
  }

  const symbols: MachOSymbol[] = deduped.map((s, idx) => {
    const end = idx + 1 < deduped.length ? deduped[idx + 1].offset : textSize;
    const allocatedSize = Math.max(0, end - s.offset);
    let size = allocatedSize;
    // Trim trailing alignment padding `nop` (0xd503201f) or zeros
    const words: number[] = [];
    for (let off = 0; off + 4 <= size; off += 4) {
      words.push(view.getUint32(textFileOff + s.offset + off, true));
    }
    while (words.length > 1 && (words[words.length - 1] === 0xd503201f || words[words.length - 1] === 0)) {
      words.pop();
    }
    size = words.length * 4;
    const symRelocs = relocOffsets
      .filter((r) => r >= s.offset && r < s.offset + allocatedSize)
      .map((r) => r - s.offset);
    const relocCount = symRelocs.length;
    const wordsHex = words.map((w) => w.toString(16).padStart(8, '0')).join(' ');
    return {
      name: s.name,
      offset: s.offset,
      fileOffset: textFileOff + s.offset,
      sectionName: '__TEXT,__text',
      size,
      allocatedSize,
      words,
      wordsHex,
      relocCount,
      relocOffsets: symRelocs,
      isLeafCandidate: relocCount === 0 && size > 0 && size <= 1024,
    };
  });

  return {
    format: 'macho',
    filename,
    fileSize: bytes.length,
    textFileOff,
    textSize,
    relocTotal: nreloc,
    rawBytes: new Uint8Array(bytes),
    symbols,
  };
}

function parseElf64Object(buffer: ArrayBuffer, filename = 'dropped.o'): ParsedMachO {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (bytes.length < 64) {
    throw new Error('File is too small to be a 64-bit ELF object.');
  }
  const eiClass = bytes[4];
  const eiData = bytes[5];
  if (eiClass !== 2 || eiData !== 1) {
    throw new Error(`Expected 64-bit little-endian ELF64 (class=${eiClass}, data=${eiData}).`);
  }
  const eType = view.getUint16(16, true);
  const eMachine = view.getUint16(18, true);
  if (eType !== ET_REL) {
    throw new Error(`Expected relocatable ELF64 .o (ET_REL=1), got e_type=${eType}.`);
  }
  if (eMachine !== EM_AARCH64) {
    throw new Error(`Expected AArch64 ELF64 (EM_AARCH64=183), got e_machine=${eMachine}.`);
  }

  const eShoffRaw = view.getBigUint64(40, true);
  const eShentsize = view.getUint16(58, true);
  const eShnum = view.getUint16(60, true);
  const eShstrndx = view.getUint16(62, true);
  if (
    eShoffRaw === 0n ||
    eShoffRaw > BigInt(bytes.length) ||
    eShnum === 0 ||
    eShentsize < 64 ||
    eShoffRaw + BigInt(eShentsize) * BigInt(eShnum) > BigInt(bytes.length)
  ) {
    throw new Error('ELF64 object has invalid or missing section header table.');
  }
  const eShoff = Number(eShoffRaw);

  interface ElfSec {
    idx: number;
    shName: number;
    name: string;
    shType: number;
    shFlags: bigint;
    shOffset: number;
    shSize: number;
    shLink: number;
    shInfo: number;
    shEntsize: number;
  }

  const fileLenBig = BigInt(bytes.length);
  const safeU64Bound = (v: bigint): number => (v > fileLenBig ? bytes.length + 1 : Number(v));

  const sections: ElfSec[] = [];
  for (let i = 0; i < eShnum; i++) {
    const off = eShoff + i * eShentsize;
    sections.push({
      idx: i,
      shName: view.getUint32(off, true),
      name: '',
      shType: view.getUint32(off + 4, true),
      shFlags: view.getBigUint64(off + 8, true),
      shOffset: safeU64Bound(view.getBigUint64(off + 24, true)),
      shSize: safeU64Bound(view.getBigUint64(off + 32, true)),
      shLink: view.getUint32(off + 40, true),
      shInfo: view.getUint32(off + 44, true),
      shEntsize: safeU64Bound(view.getBigUint64(off + 56, true)),
    });
  }

  if (eShstrndx < sections.length) {
    const shstr = sections[eShstrndx];
    if (shstr.shOffset > bytes.length || shstr.shSize > bytes.length - shstr.shOffset) {
      throw new Error('ELF64 shstrtab section exceeds file bounds.');
    }
    for (const sec of sections) {
      if (sec.shName < shstr.shSize) {
        sec.name = readCString(bytes, shstr.shOffset + sec.shName, shstr.shSize - sec.shName);
      }
    }
  }

  const execSecs = new Map<number, ElfSec>();
  let totalExecSize = 0;
  let firstTextOff = -1;
  for (const sec of sections) {
    if (sec.shType === SHT_PROGBITS && (sec.shFlags & SHF_EXECINSTR) !== 0n && sec.shSize > 0) {
      if (sec.shOffset > bytes.length || sec.shSize > bytes.length - sec.shOffset) {
        throw new Error(`ELF64 executable section ${sec.idx} exceeds file bounds.`);
      }
      execSecs.set(sec.idx, sec);
      totalExecSize += sec.shSize;
      if (firstTextOff < 0 || sec.name === '.text') {
        firstTextOff = sec.shOffset;
      }
    }
  }
  if (execSecs.size === 0) {
    throw new Error('ELF64 object contains no executable .text sections.');
  }

  const relocsBySec = new Map<number, number[]>();
  let relocTotal = 0;
  for (const sec of sections) {
    if ((sec.shType === SHT_RELA || sec.shType === SHT_REL) && execSecs.has(sec.shInfo)) {
      const minEnt = sec.shType === SHT_RELA ? 24 : 16;
      const entSize = sec.shEntsize || minEnt;
      if (entSize < minEnt || sec.shOffset > bytes.length || sec.shSize > bytes.length - sec.shOffset) {
        throw new Error(`ELF64 relocation section ${sec.idx} is malformed or out of bounds.`);
      }
      const count = Math.floor(sec.shSize / entSize);
      const list = relocsBySec.get(sec.shInfo) ?? [];
      for (let i = 0; i < count; i++) {
        const ro = sec.shOffset + i * entSize;
        if (ro + 8 <= bytes.length) {
          list.push(Number(view.getBigUint64(ro, true)));
        }
      }
      relocsBySec.set(sec.shInfo, list);
      relocTotal += count;
    }
  }

  const symtab = sections.find((s) => s.shType === SHT_SYMTAB);
  if (!symtab || symtab.shLink >= sections.length) {
    throw new Error('ELF64 object contains no SHT_SYMTAB symbol table.');
  }
  const strtab = sections[symtab.shLink];
  if (strtab.shOffset > bytes.length || strtab.shSize > bytes.length - strtab.shOffset) {
    throw new Error('ELF64 string table exceeds file bounds.');
  }
  const symEntSize = symtab.shEntsize || 24;
  if (symEntSize < 24 || symtab.shOffset > bytes.length || symtab.shSize > bytes.length - symtab.shOffset) {
    throw new Error('ELF64 symbol table is malformed or out of bounds.');
  }
  const nsyms = Math.floor(symtab.shSize / symEntSize);

  const symsBySec = new Map<number, { name: string; offset: number; stSize: number; bind: number }[]>();
  for (let i = 0; i < nsyms; i++) {
    const so = symtab.shOffset + i * symEntSize;
    if (so + 24 > bytes.length) break;
    const stName = view.getUint32(so, true);
    const stInfo = bytes[so + 4];
    const stShndx = view.getUint16(so + 6, true);
    const stValue = Number(view.getBigUint64(so + 8, true));
    const stSize = Number(view.getBigUint64(so + 16, true));
    const stType = stInfo & 0xf;
    const stBind = (stInfo >>> 4) & 0xf;

    const sec = execSecs.get(stShndx);
    if (!sec) continue;
    // Accept STT_FUNC (2) and STT_NOTYPE (0) defined code labels
    if (stType !== 2 && stType !== 0) continue;
    if (stValue < 0 || stValue >= sec.shSize || stValue % 4 !== 0) continue;

    const name = stName < strtab.shSize ? readCString(bytes, strtab.shOffset + stName, strtab.shSize - stName) : '';
    if (!name || ARM64_MAPPING_SYM_RE.test(name) || name.startsWith('.L')) continue;

    const arr = symsBySec.get(stShndx) ?? [];
    arr.push({ name, offset: stValue, stSize, bind: stBind });
    symsBySec.set(stShndx, arr);
  }

  const symbols: MachOSymbol[] = [];
  for (const [secIdx, rawSyms] of symsBySec.entries()) {
    const sec = execSecs.get(secIdx)!;
    const secRelocs = relocsBySec.get(secIdx) ?? [];
    rawSyms.sort((a, b) => a.offset - b.offset || b.bind - a.bind || b.stSize - a.stSize);
    const deduped: typeof rawSyms = [];
    for (const s of rawSyms) {
      if (deduped.length > 0 && deduped[deduped.length - 1].offset === s.offset) continue;
      deduped.push(s);
    }

    for (let idx = 0; idx < deduped.length; idx++) {
      const s = deduped[idx];
      const nextOff = idx + 1 < deduped.length ? deduped[idx + 1].offset : sec.shSize;
      const maxSpan = Math.max(0, nextOff - s.offset);
      const rawAlloc = s.stSize > 0 ? Math.min(s.stSize, maxSpan) : maxSpan;
      const allocatedSize = rawAlloc - (rawAlloc % 4);
      if (allocatedSize === 0) continue;

      const fileOffset = sec.shOffset + s.offset;
      const words: number[] = [];
      for (let off = 0; off + 4 <= allocatedSize; off += 4) {
        words.push(view.getUint32(fileOffset + off, true));
      }
      while (words.length > 1 && (words[words.length - 1] === 0xd503201f || words[words.length - 1] === 0)) {
        words.pop();
      }
      const size = words.length * 4;
      const symRelocs = secRelocs
        .filter((r) => r >= s.offset && r < s.offset + allocatedSize)
        .map((r) => r - s.offset);
      const relocCount = symRelocs.length;
      const wordsHex = words.map((w) => w.toString(16).padStart(8, '0')).join(' ');
      symbols.push({
        name: s.name,
        offset: s.offset,
        fileOffset,
        sectionName: sec.name || '.text',
        size,
        allocatedSize,
        words,
        wordsHex,
        relocCount,
        relocOffsets: symRelocs,
        isLeafCandidate: relocCount === 0 && size > 0 && size <= 1024,
      });
    }
  }

  symbols.sort((a, b) => a.fileOffset - b.fileOffset);

  return {
    format: 'elf64',
    filename,
    fileSize: bytes.length,
    textFileOff: firstTextOff >= 0 ? firstTextOff : 0,
    textSize: totalExecSize,
    relocTotal,
    rawBytes: new Uint8Array(bytes),
    symbols,
  };
}

export const parseObjectFile = parseMachOObject;

/**
 * Atomically patch one or more reloc-free symbols in-place inside an ARM64 Mach-O or ELF64 `.o`
 * buffer, tail-padding remaining bytes in each symbol's slot with ARM64 `nop` (`0xd503201f`).
 * Preserves all headers, symbol table offsets, and external relocations verbatim.
 */
export function patchMachOObject(parsed: ParsedMachO, patches: MachOPatchSpec[]): Uint8Array {
  const out = new Uint8Array(parsed.rawBytes);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const ARM64_NOP = 0xd503201f;

  for (const p of patches) {
    const sym = parsed.symbols.find((s) => s.name === p.symbolName);
    if (!sym) {
      throw new Error(`Symbol '${p.symbolName}' not found in ${parsed.filename}.`);
    }
    if (sym.relocCount > 0) {
      throw new Error(`Refusing to patch '${sym.name}': contains ${sym.relocCount} relocations.`);
    }
    const newBytes = p.newWords.length * 4;
    if (newBytes === 0 || newBytes > sym.allocatedSize) {
      throw new Error(
        `Replacement for '${sym.name}' (${newBytes}B) exceeds symbol slot (${sym.allocatedSize}B).`,
      );
    }

    const baseOff = sym.fileOffset;
    for (let i = 0; i < p.newWords.length; i++) {
      view.setUint32(baseOff + i * 4, p.newWords[i] >>> 0, true);
    }
    for (let off = newBytes; off + 4 <= sym.allocatedSize; off += 4) {
      view.setUint32(baseOff + off, ARM64_NOP, true);
    }
  }

  return out;
}

export const patchObjectFile = patchMachOObject;
