/**
 * Pure TypeScript 64-bit ARM64 Mach-O relocatable object (`.o`) parser.
 * Mirrors `anc_opt/macho_rewriter.py` 100% client-side in the browser.
 */

export interface MachOSymbol {
  name: string;
  offset: number;
  size: number;
  allocatedSize: number;
  words: number[];
  wordsHex: string;
  relocCount: number;
  isLeafCandidate: boolean;
}

export interface ParsedMachO {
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
const CPU_TYPE_ARM64 = 0x0100000c;
const LC_SEGMENT_64 = 0x19;
const LC_SYMTAB = 0x02;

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
  if (magic !== MH_MAGIC_64) {
    throw new Error(`Not a 64-bit little-endian Mach-O file (magic=0x${magic.toString(16)}).`);
  }

  const cputype = view.getUint32(4, true);
  if (cputype !== CPU_TYPE_ARM64) {
    throw new Error(`Expected ARM64 Mach-O (0x0100000c), got cputype=0x${cputype.toString(16)}.`);
  }

  const ncmds = view.getUint32(16, true);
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
    const cmd = view.getUint32(cmdOff, true);
    const cmdsize = view.getUint32(cmdOff + 4, true);

    if (cmd === LC_SEGMENT_64) {
      const nsects = view.getUint32(cmdOff + 64, true);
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
    const relocCount = relocOffsets.filter((r) => r >= s.offset && r < s.offset + allocatedSize).length;
    const wordsHex = words.map((w) => w.toString(16).padStart(8, '0')).join(' ');
    return {
      name: s.name,
      offset: s.offset,
      size,
      allocatedSize,
      words,
      wordsHex,
      relocCount,
      isLeafCandidate: relocCount === 0 && size > 0 && size <= 1024,
    };
  });

  return {
    filename,
    fileSize: bytes.length,
    textFileOff,
    textSize,
    relocTotal: nreloc,
    rawBytes: new Uint8Array(bytes),
    symbols,
  };
}

/**
 * Atomically patch one or more reloc-free symbols in-place inside an ARM64 Mach-O `.o`
 * buffer, tail-padding remaining bytes in each symbol's slot with ARM64 `nop` (`0xd503201f`).
 * Preserves all Mach-O headers, symbol table offsets, and external relocations verbatim.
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

    const baseOff = parsed.textFileOff + sym.offset;
    for (let i = 0; i < p.newWords.length; i++) {
      view.setUint32(baseOff + i * 4, p.newWords[i] >>> 0, true);
    }
    for (let off = newBytes; off + 4 <= sym.allocatedSize; off += 4) {
      view.setUint32(baseOff + off, ARM64_NOP, true);
    }
  }

  return out;
}
