"""Surgical Indexed `PATCH <i0> <i1> ... END` Grammar & Applicator for Round 8 `exp70`.

Implements the append-only surgical PATCH design from `ROADMAP_NOTES.md` §1–2:
  - Every ARM64 function is indexed by fixed 32-bit instruction word index `0..N-1`
    (`idx = byte_offset >> 2`).
  - Instead of regenerating the full kernel (~40-160 tokens), the repair model emits a
    minimal indexed edit (~8-20 tokens):
        PATCH <start_idx> <end_idx>
        <replacement u32_words (optional for pure delete)>
        END
  - Prompts keep immutable task/reference context at the prefix and append only the
    compact `OBSERVATION:` tail so MLX `KVCache` prefix overlap remains high across
    multi-turn CEGIS iterations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_HEX8_RE = re.compile(r"^(?:0x)?([0-9a-fA-F]{8})$")
_PATCH_RE = re.compile(
    r"PATCH\s+(\d+)\s+(\d+)\s*(.*?)\s*END",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class SurgicalPatch:
    start_idx: int
    end_idx: int
    replacement_words: tuple[str, ...]

    def format(self) -> str:
        if self.replacement_words:
            return f"PATCH {self.start_idx} {self.end_idx}\n{' '.join(self.replacement_words)}\nEND"
        return f"PATCH {self.start_idx} {self.end_idx}\nEND"

    def format_compact(self) -> str:
        if self.replacement_words:
            return f"PATCH {self.start_idx} {self.end_idx} {' '.join(self.replacement_words)} END"
        return f"PATCH {self.start_idx} {self.end_idx} END"


def normalize_u32_words(words_or_str: str | list[str]) -> list[str]:
    if isinstance(words_or_str, str):
        toks = [t.strip() for t in words_or_str.replace(",", " ").split() if t.strip()]
    else:
        toks = [str(t).strip() for t in words_or_str if str(t).strip()]
    out: list[str] = []
    for t in toks:
        m = _HEX8_RE.match(t)
        if not m:
            raise ValueError(f"Invalid 32-bit ARM64 word: {t!r}")
        out.append(m.group(1).lower())
    return out


def compute_minimal_patch(draft_words: list[str], target_words: list[str]) -> SurgicalPatch:
    """Compute the exact minimal contiguous `[start_idx, end_idx)` splice transforming draft -> target."""
    d = normalize_u32_words(draft_words)
    t = normalize_u32_words(target_words)
    n_d, n_t = len(d), len(t)

    prefix = 0
    while prefix < n_d and prefix < n_t and d[prefix] == t[prefix]:
        prefix += 1

    suffix = 0
    while (
        suffix < (n_d - prefix)
        and suffix < (n_t - prefix)
        and d[n_d - 1 - suffix] == t[n_t - 1 - suffix]
    ):
        suffix += 1

    start_idx = prefix
    end_idx = n_d - suffix
    repl = tuple(t[prefix : n_t - suffix])
    return SurgicalPatch(start_idx=start_idx, end_idx=end_idx, replacement_words=repl)


def parse_surgical_patch(text: str) -> SurgicalPatch | None:
    """Parse the first `PATCH <i0> <i1> ... END` block from model output."""
    m = _PATCH_RE.search(text or "")
    if not m:
        return None
    start_idx = int(m.group(1))
    end_idx = int(m.group(2))
    if start_idx < 0 or end_idx < start_idx:
        return None
    body = m.group(3).strip()
    if not body:
        return SurgicalPatch(start_idx=start_idx, end_idx=end_idx, replacement_words=())
    try:
        words = normalize_u32_words(body)
    except ValueError:
        return None
    return SurgicalPatch(start_idx=start_idx, end_idx=end_idx, replacement_words=tuple(words))


def apply_surgical_patch(draft_words: list[str], patch: SurgicalPatch) -> list[str]:
    """Apply `patch` to `draft_words`, raising `ValueError` on out-of-range indices."""
    d = normalize_u32_words(draft_words)
    if patch.start_idx < 0 or patch.end_idx < patch.start_idx or patch.end_idx > len(d):
        raise ValueError(
            f"Patch range [{patch.start_idx}, {patch.end_idx}) out of bounds for {len(d)}-word draft"
        )
    return d[: patch.start_idx] + list(patch.replacement_words) + d[patch.end_idx :]


def format_numbered_arm64(words: list[str], disasm_lines: list[str] | None = None) -> str:
    """Render an ARM64 function with O(1) word indices `[00] <hex>  <disasm>`."""
    norm = normalize_u32_words(words)
    lines: list[str] = []
    for idx, w in enumerate(norm):
        asm = disasm_lines[idx].strip() if (disasm_lines and idx < len(disasm_lines)) else ""
        if asm:
            lines.append(f"[{idx:02d}] {w}  {asm}")
        else:
            lines.append(f"[{idx:02d}] {w}")
    return "\n".join(lines)


SYSTEM_MSG_SURGICAL_PATCH = (
    "You are an Apple Silicon ARM64 surgical compiler repair engine (`exp70`). "
    "Given an immutable specification/x86_64 reference, a numbered ARM64 draft `[00]..[N-1]`, "
    "and an exact Z3/M1/CryptoGate failure observation, output ONLY the minimal surgical edit:\n"
    "PATCH <start_idx> <end_idx>\n"
    "<replacement 8-hex-digit ARM64 u32_words>\n"
    "END\n"
    "No markdown, no explanation."
)


def format_surgical_patch_prompt(
    *,
    abi: str,
    reference_spec: str,
    draft_words: list[str],
    draft_disasm: list[str] | None,
    observation: str,
    prior_attempts: list[dict[str, Any]] | None = None,
) -> str:
    """Build a strictly append-only surgical PATCH prompt preserving MLX `KVCache` prefix stability.

    Immutable prefix: ABI -> REFERENCE -> NUMBERED DRAFT -> initial OBSERVATION.
    Append-only suffix: each retry strictly appends `ATTEMPT k` + `OBSERVATION k` AFTER the
    initial `OBSERVATION`, so Turn `k` up to `EMIT_PATCH:` is an exact byte prefix of Turn `k+1`.
    """
    numbered = format_numbered_arm64(draft_words, draft_disasm)
    parts = [
        f"ABI: {abi}",
        f"REFERENCE:\n{reference_spec.strip()}",
        f"DRAFT_WORDS ({len(draft_words)} insns):\n{numbered}",
        f"OBSERVATION: {observation.strip()}",
    ]
    for k, att in enumerate(prior_attempts or [], start=1):
        parts.append(
            f"ATTEMPT {k}:\n"
            f"{str(att.get('patch', '')).strip()}\n"
            f"OBSERVATION {k}: {str(att.get('observation', '')).strip()}"
        )
    parts.append("EMIT_PATCH:")
    return "\n\n".join(parts)
