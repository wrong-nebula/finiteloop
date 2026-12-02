/**
 * 100% Client-Side Z3-Wasm Verified ARM64 Mach-O `.o` Auto-Patcher.
 *
 * Mirrors `anc_opt/optimizer.py` in the browser:
 *  - Only touches reloc-free leaf symbols (`relocCount === 0`, no `bl`/`blr`/`br`).
 *  - Every candidate replacement is formally proved bit-exact equivalent (`UNSAT`)
 *    and secret-branch-free (`secretBranches.length === 0`) live via Z3-Wasm.
 *  - Patches strictly in-place with ARM64 `nop` (`0xd503201f`) tail-padding.
 *  - Emits a deterministic SHA-256 JSON proof manifest (`finiteloop-studio-manifest-v1`).
 */

import presetsRaw from '../data/presets.json';
import { decodeArm64Word, parseWordsHex } from './arm64Decoder';
import { auditArm64Static } from './ctAudit';
import { patchMachOObject, type MachOSymbol, type ParsedMachO } from './macho';
import { proveArm64Equivalence, type ProofAbi } from './z3Prover';

interface PatchTemplate {
  id: string;
  label: string;
  abi: ProofAbi;
  inRw: boolean;
  secretX2: boolean;
  x2IsBuf: boolean;
  wordsHex: string;
  words: number[];
  bytes: number;
  nameHint?: RegExp;
}

const PRESET_MAP = new Map<string, { candidateWords: string }>(
  (presetsRaw as { id: string; candidateWords: string }[]).map((p) => [p.id, p]),
);

const FE_CSWAP_HEX = PRESET_MAP.get('monocypher_fe_cswap')?.candidateWords ?? '';
const CSWAP32_HEX = PRESET_MAP.get('clang_o2_vs_o3_cswap_leak')?.candidateWords ?? '';

function mkTemplate(
  id: string,
  label: string,
  abi: ProofAbi,
  inRw: boolean,
  secretX2: boolean,
  wordsHex: string,
  nameHint?: RegExp,
  x2IsBuf = false,
): PatchTemplate | null {
  const words = parseWordsHex(wordsHex);
  if (words.length === 0) return null;
  return { id, label, abi, inRw, secretX2, x2IsBuf, wordsHex, words, bytes: words.length * 4, nameHint };
}

const PATCH_TEMPLATES: PatchTemplate[] = [
  mkTemplate(
    'ct_verify16_umaxv4s_neon',
    'Branchless NEON umaxv.4s verify16 (32B)',
    'mem64',
    false,
    false,
    '3dc00000 3dc00021 6e211c00 6eb0a800 1e260008 7100011f 5a9f03e0 d65f03c0',
    /verify.*16|memcmp.*16|equal.*16/i,
  ),
  mkTemplate(
    'ct_verify32_umaxv4s_neon',
    'Branchless NEON umaxv.4s verify32 (40B)',
    'mem64',
    false,
    false,
    'ad400400 ad400c22 6e221c00 6e231c21 4ea11c00 6eb0a800 1e260008 7100011f 5a9f03e0 d65f03c0',
    /verify.*32|memcmp.*32|equal.*32/i,
  ),
  mkTemplate(
    'ct_verify64_umaxv4s_neon',
    'Branchless NEON umaxv.4s verify64 (64B)',
    'mem64',
    false,
    false,
    'ad400400 ad410c02 ad401424 ad411c26 6e241c00 6e251c21 6e261c42 6e271c63 4ea11c00 4ea31c42 4ea21c00 6eb0a800 1e260008 7100011f 5a9f03e0 d65f03c0',
    /verify.*64|memcmp.*64|equal.*64/i,
  ),
  ...(FE_CSWAP_HEX
    ? [
        mkTemplate(
          'ct_fe_cswap_neon_92b',
          'Branchless NEON fe_cswap, 0 stack spills (92B)',
          'mem64',
          true,
          true,
          FE_CSWAP_HEX,
          /fe_cswap|cswap/i,
        ),
      ]
    : []),
  ...(CSWAP32_HEX
    ? [
        mkTemplate(
          'ct_cswap32_neon_148b',
          'Branchless NEON cswap32 CT repair (148B)',
          'mem64',
          false,
          true,
          CSWAP32_HEX,
          /cswap/i,
        ),
      ]
    : []),
  mkTemplate(
    'ct_cmov32_neon_bsl_bit0',
    'Branchless NEON bsl.16b cmov32 CT repair (40B)',
    'mem64',
    true,
    true,
    '12000048 4b0803e8 4e010d04 ad400400 ad400c22 6e601c44 4e010d05 6e611c65 ad001404 d65f03c0',
    /cmov.*32|cond_copy|select.*32|conditional_assign/i,
  ),
  mkTemplate(
    'ct_cmov32_neon_bsl_nz',
    'Branchless NEON bsl.16b cmov32 (nz pred) CT repair (40B)',
    'mem64',
    true,
    true,
    'f100005f 5a9f03e8 4e010d04 ad400400 ad400c22 6e601c44 4e010d05 6e611c65 ad001404 d65f03c0',
    /cmov.*32|cond_copy|select.*32|conditional_assign/i,
  ),
  mkTemplate(
    'ct_cmov16_neon_bsl_bit0',
    'Branchless NEON bsl.16b cmov16 CT repair (32B)',
    'mem64',
    true,
    true,
    '12000048 4b0803e8 4e010d02 3dc00000 3dc00021 6e601c22 3d800002 d65f03c0',
    /cmov.*16|select.*16/i,
  ),
  mkTemplate(
    'ct_secp256k1_scalar_cmov_neon',
    'Branchless NEON bsl.16b scalar_cmov, 0 spills (40B)',
    'mem64',
    true,
    true,
    '93407c48 cb0803e8 4e080d04 4ea41c85 ad400400 ad400c22 6e601c44 6e611c65 ad001404 d65f03c0',
    /scalar_cmov/i,
  ),
  mkTemplate(
    'ct_secp256k1_fe_cmov_neon',
    'Branchless NEON bsl.16b fe_cmov, 0 spills (64B)',
    'mem64',
    true,
    true,
    '93407c48 cb0803e8 4e080d04 4ea41c85 ad400400 ad400c22 6e601c44 6e611c65 ad001404 f9401009 f940102a ca09014a 8a08014a ca0a0129 f9001009 d65f03c0',
    /fe_cmov/i,
  ),
  mkTemplate(
    'ct_secp256k1_scalar_is_zero_neon',
    'Branchless NEON umaxv.4s scalar_is_zero (28B)',
    'mem64',
    false,
    false,
    'ad400400 4ea11c00 6eb0a800 1e260008 7100011f 1a9f17e0 d65f03c0',
    /scalar_is_zero/i,
  ),
  mkTemplate(
    'eddsa_trim_scalar_u64',
    'Branchless 64-bit ldp/stp EdDSA scalar clamp (32B)',
    'mem64',
    true,
    false,
    'a9402428 a9412c2a 927df108 9240f56b b242016b a9002408 a9012c0a d65f03c0',
    /eddsa_trim_scalar|trim_scalar/i,
  ),
  mkTemplate(
    'monocypher_aead_init_djb_neon',
    'NEON ldp/stur AEAD-DJB ctx init (28B)',
    'mem64',
    true,
    false,
    'ad400420 f9400048 f900001f 3c808000 3c818001 f9001408 d65f03c0',
    /aead_init_djb/i,
    true,
  ),
  mkTemplate(
    'monocypher_aead_init_ietf_neon',
    'NEON ldp/stur AEAD-IETF ctx init (36B)',
    'mem64',
    true,
    false,
    'ad400420 b9400048 f8404049 d3607d08 f9000008 3c808000 3c818001 f9001409 d65f03c0',
    /aead_init_ietf/i,
    true,
  ),
  mkTemplate(
    'chacha20_quarter_round_68b',
    'Compact ARM64 ror ChaCha20 quarter-round (68B)',
    'mem64',
    true,
    false,
    '29402408 29412c0a 0b090108 4a08016b 138b416b 0b0b014a 4a0a0129 13895129 0b090108 4a08016b 138b616b 0b0b014a 4a0a0129 13896529 29002408 29012c0a d65f03c0',
    /chacha.*qr|quarter_round/i,
  ),
  mkTemplate(
    'u256_add_3buf_adds_adcs',
    'Branchless 256-bit adds/adcs carry chain (48B)',
    'mem64',
    true,
    false,
    'a9402428 a9402c4a ab0a0108 ba0b0129 a9002408 a9412428 a9412c4a ba0a0108 ba0b0129 a9012408 9a9f37e0 d65f03c0',
    /u256_add|fe_add|add256/i,
    true,
  ),
  mkTemplate(
    'u256_sub_3buf_subs_sbcs',
    'Branchless 256-bit subs/sbcs borrow chain (48B)',
    'mem64',
    true,
    false,
    'a9402428 a9402c4a eb0a0108 fa0b0129 a9002408 a9412428 a9412c4a fa0a0108 fa0b0129 a9012408 9a9f27e0 d65f03c0',
    /u256_sub|fe_sub|sub256/i,
    true,
  ),
  mkTemplate(
    'secp256k1_fe_add_neon',
    'NEON add.2d secp256k1 fe_add (40B)',
    'mem64',
    true,
    false,
    'ad400400 ad400c22 4ee28400 4ee38421 ad000400 f9401008 f9401029 8b090108 f9001008 d65f03c0',
    /fe_add/i,
  ),
].filter((t): t is PatchTemplate => t !== null);

export interface PatchedSymbolRecord {
  symbol: string;
  offset: number;
  templateId: string;
  templateLabel: string;
  oldBytes: number;
  newBytes: number;
  savedBytes: number;
  deltaPct: number;
  z3ElapsedMs: number;
  domain: string;
  newWords: number[];
  newWordsHex: string;
  smt2Certificate?: string;
}

export interface MachOAutoPatchResult {
  inputFilename: string;
  outputFilename: string;
  inputSha256: string;
  outputSha256: string;
  scannedSymbols: number;
  patched: PatchedSymbolRecord[];
  totalSavedBytes: number;
  totalElapsedMs: number;
  patchedBytes: Uint8Array | null;
  manifestJson: string;
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function isPureLeaf(sym: MachOSymbol): boolean {
  if (sym.relocCount > 0 || sym.words.length === 0 || sym.size > 1200) return false;
  // Must end in `ret` and have no `bl` / `blr` / `br`
  if (sym.words[sym.words.length - 1] !== 0xd65f03c0) return false;
  for (const u of sym.words) {
    if (((u & 0xfc000000) >>> 0) === 0x94000000) return false; // bl
    if (((u & 0xfffffc1f) >>> 0) === 0xd63f0000) return false; // blr
    if (((u & 0xfffffc1f) >>> 0) === 0xd61f0000) return false; // br
  }
  return true;
}

function hasAnyBranch(sym: MachOSymbol): boolean {
  return sym.words.some((u) => {
    if ((u & 0xff000010) === 0x54000000) return true; // b.cond
    if ((u & 0x7e000000) === 0x34000000) return true; // cbz/cbnz
    if ((u & 0x7e000000) === 0x36000000) return true; // tbz/tbnz
    return false;
  });
}

export async function autoPatchMachOWithZ3(
  parsed: ParsedMachO,
  onProgress?: (msg: string) => void,
): Promise<MachOAutoPatchResult> {
  const t0 = performance.now();
  const patched: PatchedSymbolRecord[] = [];
  let scanned = 0;

  for (const sym of parsed.symbols) {
    if (!isPureLeaf(sym)) continue;
    scanned++;

    // Pick eligible templates that fit in the symbol slot and improve size or remove branches / csel->ldr leaks
    const symHasBranch = hasAnyBranch(sym);
    const symAudit = auditArm64Static(sym.words.map((w, i) => decodeArm64Word(w, i * 4)));
    const symHasSecretAddr = symAudit.lines.some((ln) => ln.badges.includes('SECRET-ADDR'));
    const symNeedsCtRepair = symHasBranch || symHasSecretAddr;
    const candidates = PATCH_TEMPLATES.filter((tpl) => {
      if (tpl.bytes > sym.allocatedSize) return false;
      if (tpl.bytes >= sym.size && !symNeedsCtRepair) return false;
      // Fast filter: match name hint, CT-leaking symbol, or small leaf symbols (<= 160B)
      if (tpl.nameHint && tpl.nameHint.test(sym.name)) return true;
      if (symHasSecretAddr && tpl.secretX2 && tpl.inRw) return true;
      return sym.size <= 160 && !tpl.inRw;
    });

    for (const tpl of candidates) {
      onProgress?.(`proving ${sym.name} vs ${tpl.id}...`);
      const res = await proveArm64Equivalence({
        baselineWords: sym.words,
        candidateWords: tpl.words,
        abi: tpl.abi,
        inRw: tpl.inRw,
        secretX2: tpl.secretX2,
        x2IsBuf: tpl.x2IsBuf,
      });

      const candidateLeaks = res.secretBranches.filter((b) => b.side === 'candidate');
      if (
        res.status === 'PROVED' &&
        candidateLeaks.length === 0 &&
        res.candidateSpBalanced
      ) {
        const saved = sym.size - tpl.bytes;
        patched.push({
          symbol: sym.name,
          offset: sym.offset,
          templateId: tpl.id,
          templateLabel: tpl.label,
          oldBytes: sym.size,
          newBytes: tpl.bytes,
          savedBytes: saved,
          deltaPct: sym.size > 0 ? ((tpl.bytes - sym.size) / sym.size) * 100 : 0,
          z3ElapsedMs: res.elapsedMs,
          domain: res.domain,
          newWords: tpl.words,
          newWordsHex: tpl.wordsHex,
          smt2Certificate: res.smt2Certificate,
        });
        break; // Take first Z3-proved win for this symbol
      }
    }
  }

  const outputFilename = parsed.filename.endsWith('.o')
    ? parsed.filename.replace(/\.o$/, '.opt.o')
    : `${parsed.filename}.opt.o`;

  const patchedBytes =
    patched.length > 0
      ? patchMachOObject(
          parsed,
          patched.map((p) => ({ symbolName: p.symbol, newWords: p.newWords })),
        )
      : null;

  const inputSha256 = await sha256Hex(parsed.rawBytes);
  const outputSha256 = patchedBytes ? await sha256Hex(patchedBytes) : inputSha256;
  const totalSavedBytes = patched.reduce((acc, p) => acc + p.savedBytes, 0);
  const totalElapsedMs = performance.now() - t0;

  const manifestObj = {
    schema: 'finiteloop-studio-manifest-v1',
    attestation: {
      scope: 'browser-z3-wasm-only',
      verifier: 'z3-wasm-4.16.0',
      z3_smt_proved: true,
      hardware_map_jit_executed: false,
      hardware_dudect_executed: false,
      note: 'Formally proved bit-exact and branch-CT in browser Z3-Wasm. Run local `./anc cryptogate audit` or `./anc-opt --dudect` on Apple Silicon for native MAP_JIT + dudect timing certification.',
    },
    verifier: 'z3-wasm-4.16.0',
    object_format: parsed.format,
    generated_at: new Date().toISOString(),
    input_file: parsed.filename,
    output_file: outputFilename,
    input_sha256: inputSha256,
    output_sha256: outputSha256,
    scanned_leaf_symbols: scanned,
    patched_count: patched.length,
    total_saved_bytes: totalSavedBytes,
    patches: patched.map((p) => ({
      symbol: p.symbol,
      text_offset: `0x${p.offset.toString(16)}`,
      template_id: p.templateId,
      old_bytes: p.oldBytes,
      new_bytes: p.newBytes,
      saved_bytes: p.savedBytes,
      z3_result: 'unsat',
      z3_domain: p.domain,
      z3_elapsed_ms: Number(p.z3ElapsedMs.toFixed(1)),
      secret_branches: 0,
      replacement_u32_words: p.newWordsHex,
    })),
  };

  return {
    inputFilename: parsed.filename,
    outputFilename,
    inputSha256,
    outputSha256,
    scannedSymbols: scanned,
    patched,
    totalSavedBytes,
    totalElapsedMs,
    patchedBytes,
    manifestJson: JSON.stringify(manifestObj, null, 2),
  };
}
