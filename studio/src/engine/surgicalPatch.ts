export interface SurgicalPatch {
  startIdx: number;
  endIdx: number;
  replacementWords: number[];
}

const HEX_WORD_RE = /^[0-9a-fA-F]{8}$/;

export function formatWordsHex(words: number[]): string {
  return words.map((w) => (w >>> 0).toString(16).padStart(8, '0')).join(' ');
}

export function formatSurgicalPatch(patch: SurgicalPatch): string {
  const header = `PATCH ${patch.startIdx} ${patch.endIdx}`;
  if (patch.replacementWords.length === 0) {
    return `${header}\nEND`;
  }
  return `${header}\n${formatWordsHex(patch.replacementWords)}\nEND`;
}

export function computeMinimalPatch(draftWords: number[], targetWords: number[]): SurgicalPatch {
  let prefix = 0;
  const maxPrefix = Math.min(draftWords.length, targetWords.length);
  while (prefix < maxPrefix && (draftWords[prefix] >>> 0) === (targetWords[prefix] >>> 0)) {
    prefix += 1;
  }

  let suffix = 0;
  const remDraft = draftWords.length - prefix;
  const remTarget = targetWords.length - prefix;
  const maxSuffix = Math.min(remDraft, remTarget);
  while (
    suffix < maxSuffix &&
    (draftWords[draftWords.length - 1 - suffix] >>> 0) === (targetWords[targetWords.length - 1 - suffix] >>> 0)
  ) {
    suffix += 1;
  }

  return {
    startIdx: prefix,
    endIdx: draftWords.length - suffix,
    replacementWords: targetWords.slice(prefix, targetWords.length - suffix).map((w) => w >>> 0),
  };
}

export function parseSurgicalPatch(text: string): { patch: SurgicalPatch | null; error: string | null } {
  const m = /PATCH\s+(\d+)\s+(\d+)\b([\s\S]*?)\bEND\b/i.exec(text.trim());
  if (!m) {
    return {
      patch: null,
      error: 'expected `PATCH <start> <end>\\n<8-hex-digit words>\\nEND`',
    };
  }
  const startIdx = Number.parseInt(m[1], 10);
  const endIdx = Number.parseInt(m[2], 10);
  if (!Number.isInteger(startIdx) || !Number.isInteger(endIdx) || startIdx < 0 || endIdx < startIdx) {
    return { patch: null, error: `invalid span [${startIdx}, ${endIdx}]` };
  }
  const body = m[3].trim();
  const replacementWords: number[] = [];
  if (body.length > 0) {
    const tokens = body.split(/\s+/).filter(Boolean);
    for (const tok of tokens) {
      if (!HEX_WORD_RE.test(tok)) {
        return { patch: null, error: `invalid 32-bit hex word: "${tok}"` };
      }
      replacementWords.push(Number.parseInt(tok, 16) >>> 0);
    }
  }
  return { patch: { startIdx, endIdx, replacementWords }, error: null };
}

export function applySurgicalPatch(
  draftWords: number[],
  patch: SurgicalPatch,
): { words: number[] | null; error: string | null } {
  if (patch.startIdx < 0 || patch.endIdx > draftWords.length || patch.startIdx > patch.endIdx) {
    return {
      words: null,
      error: `patch span [${patch.startIdx}, ${patch.endIdx}] out of bounds for ${draftWords.length}-word baseline`,
    };
  }
  const out = [
    ...draftWords.slice(0, patch.startIdx),
    ...patch.replacementWords,
    ...draftWords.slice(patch.endIdx),
  ];
  if (out.length === 0) {
    return { words: null, error: 'patch produces empty word stream' };
  }
  return { words: out, error: null };
}
