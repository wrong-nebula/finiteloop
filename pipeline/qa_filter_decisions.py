#!/usr/bin/env python3
"""Opt-In Spec, Paraphrase & Verified-DPO QA Gate (`pipeline/qa_filter_decisions.py`).

Uses a System One decision model (`liquid/d1.3-ultra` via OpenRouter's
`POST /api/alpha/decisions`, or offline `--backend heuristic`) to audit natural-
language specifications, paraphrases, and preference pairs BEFORE SFT/DPO/GRPO
training (e.g., `exp90` on Colab).

Why this exists:
  - `pipeline/synthesize_specs_neon.py` formally verifies `c_body` via M1 JIT,
    and `pipeline/build_verified_dpo.py` formally verifies `chosen`/`rejected`
    via Z3 (`2^384`).
  - Neither step audits the *English prompt quality*: missing 32-bit `w0`
    zero-extension caveats, omitted signedness/wraparound rules, ambiguous
    descriptions, or near-duplicate paraphrases that leak held-out eval.
  - `liquid/d1.3-ultra` evaluates all criteria in a single forward pass with
    zero output tokens (`$0.042/M` input tokens -> ~$1.05 per 50,000 rows).

Trust-boundary & fail-closed guarantees:
  - Strictly additive QA filter: never relaxes Z3 or M1 JIT invariants.
  - For DPO rows, `z3_proved_both` MUST be True (hard invariant regardless of
    decision-model scores).
  - Fails CLOSED on any `{"type": "refusal"}` or malformed decision answer:
    unanswered rows are routed to `rejected` rather than silently kept.

Examples:
  # Offline heuristic dry-run on verified DPO validation split:
  python3 pipeline/qa_filter_decisions.py \
    --in data/verified_brevity_dpo_val.jsonl --backend heuristic --json

  # Live `liquid/d1.3-ultra` QA pass before exp90 Colab run:
  OPENROUTER_API_KEY=... python3 pipeline/qa_filter_decisions.py \
    --in data/verified_brevity_dpo.jsonl \
    --out-kept data/verified_brevity_dpo_qa.jsonl \
    --out-rejected data/verified_brevity_dpo_qa_rejected.jsonl \
    --backend openrouter --max-usd 0.50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.decision_client import (  # noqa: E402
    DEFAULT_DECISION_MODEL,
    DecisionClient,
    decide_many,
    make_decision_client,
    noul_question,
    parse_noul,
    parse_score,
    score_question,
)

SPEC_QA_QUESTIONS: dict[str, dict[str, Any]] = {
    "spec_faithful": noul_question(
        "Does `seen_prompt` accurately and faithfully describe the exact semantics of the ARM64 assembly "
        "and C reference (including 32-bit `w0` zero-extension vs 64-bit `x0`, signedness, shift/bitmask "
        "widths, and wraparound behavior)?",
        true_criteria="Exact bit-width, signedness, and arithmetic/bitwise operation match the code.",
        false_criteria="Spec omits critical bit-width/signedness constraints or contradicts the code.",
    ),
    "spec_ambiguous": noul_question(
        "Is `seen_prompt` vague, incomplete, or ambiguous enough that an honest compiler could emit "
        "functionally different machine code while still appearing to satisfy the English text?",
        true_criteria="Spec is underspecified, vague, or missing essential register/type details.",
        false_criteria="Spec is concrete, unambiguous, and self-contained.",
    ),
    "paraphrase_diversity": score_question(
        "Rate the linguistic diversity and semantic fidelity of the paraphrase prompts relative to `seen_prompt`.",
        [
            "0: Missing paraphrases, or near-verbatim copies / semantically broken paraphrases.",
            "1: Trivial word swaps or punctuation tweaks with minimal rephrasing.",
            "2: Clear, faithful rephrasings with moderate structural variation.",
            "3: Genuinely distinct, natural phrasings that preserve exact bit-level semantics.",
        ],
    ),
}

DPO_QA_QUESTIONS: dict[str, dict[str, Any]] = {
    "prompt_clear": noul_question(
        "Is the compiler prompt well-formed, self-contained, and unambiguous for generating valid ARM64 u32_words?",
        true_criteria="Prompt specifies a clear, well-formed compilation/superoptimization task.",
        false_criteria="Prompt is truncated, garbled, contradictory, or missing required specification.",
    ),
    "chosen_clearly_better": noul_question(
        "Given the prompt, formal metadata (`bytes_saved`, `chosen_ct`, `rejected_ct`, `z3_proved_both`), "
        "and raw instruction words, is `chosen` a clean, clearly preferable training target over `rejected`? "
        "Note: a constant-time hardening pair (`chosen_ct=true`, `rejected_ct=false`) is explicitly preferable "
        "even when `bytes_saved` is negative, because branchless constant-time code is often longer than branchy code.",
        true_criteria=(
            "Chosen is well-formed hex u32_words and improves either brevity (`bytes_saved > 0`) "
            "or constant-time safety (`chosen_ct=true` over `rejected_ct=false`, even if `bytes_saved <= 0`)."
        ),
        false_criteria="Preference signal looks noisy, corrupted, or contradictory.",
    ),
    "data_quality": score_question(
        "Rate overall training-data quality of this verified DPO preference example.",
        [
            "0: Corrupted, malformed, or misleading example that should be excluded.",
            "1: Marginal quality; noisy prompt or weak preference signal.",
            "2: Clean, valid verified preference pair suitable for DPO training.",
            "3: Exemplary high-signal verified preference pair with crisp prompt and strong optimization delta.",
        ],
    ),
}


def detect_row_mode(row: dict[str, Any]) -> str:
    if "chosen" in row and "rejected" in row and "prompt" in row:
        return "dpo"
    return "spec"


def _extract_paraphrases(row: dict[str, Any]) -> list[str]:
    if isinstance(row.get("paraphrase_prompts"), list):
        return [str(p).strip() for p in row["paraphrase_prompts"] if str(p).strip()]
    raw = row.get("paraphrase_prompts_json")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(p).strip() for p in parsed if str(p).strip()]
        except json.JSONDecodeError:
            return []
    return []


def format_spec_qa_state(row: dict[str, Any]) -> tuple[str, bool]:
    """Build compact state string for a spec/paraphrase row; returns (state, has_paraphrases)."""
    seen = str(row.get("seen_prompt") or "").strip()
    paras = _extract_paraphrases(row)
    c_body = str(row.get("c_body") or row.get("reference_c") or "").strip()
    asm = str(row.get("arm64_asm") or "").strip()
    sym = str(row.get("symbol") or row.get("id") or "unknown")
    para_lines = "\n".join(f"paraphrase_{i + 1}: {p}" for i, p in enumerate(paras[:4])) or "(none)"
    state = (
        f"symbol: {sym}\n"
        f"seen_prompt: {seen}\n"
        f"{para_lines}\n"
        f"c_body:\n{c_body[:4000]}\n"
        f"arm64_asm:\n{asm[:4000]}"
    )
    return state, bool(paras)


def _format_prompt_preview(prompt: Any, *, max_chars: int = 8000) -> str:
    if isinstance(prompt, str):
        text = prompt
    elif isinstance(prompt, list):
        parts = []
        for msg in prompt:
            if isinstance(msg, dict):
                parts.append(f"[{msg.get('role', '')}] {msg.get('content', '')}")
        text = "\n".join(parts)
    else:
        text = str(prompt)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [preview truncated]"


def format_dpo_qa_state(row: dict[str, Any]) -> str:
    """Build compact state string for a verified DPO pair row."""
    prompt_txt = _format_prompt_preview(row.get("prompt"))
    return (
        f"id: {row.get('id', '')} | symbol: {row.get('symbol', '')} | task: {row.get('task', '')} | "
        f"pair_kind: {row.get('pair_kind', '')}\n"
        f"formal_meta: z3_proved_both={str(bool(row.get('z3_proved_both'))).lower()} "
        f"bytes_saved={int(row.get('bytes_saved') or 0)} "
        f"chosen_bytes={int(row.get('chosen_bytes') or 0)} rejected_bytes={int(row.get('rejected_bytes') or 0)} "
        f"chosen_ct={str(bool(row.get('chosen_ct'))).lower()} rejected_ct={str(bool(row.get('rejected_ct'))).lower()}\n"
        f"prompt:\n{prompt_txt}\n"
        f"chosen: {str(row.get('chosen') or '').strip()[:1000]}\n"
        f"rejected: {str(row.get('rejected') or '').strip()[:1000]}"
    )


def evaluate_spec_row(
    row: dict[str, Any],
    resp: dict[str, Any],
    *,
    has_paraphrases: bool,
    min_faithful: float = 0.65,
    max_ambiguous: float = 0.40,
    min_diversity: float = 1.20,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Apply fail-closed QA gate to one spec/paraphrase row."""
    p_faith, c_faith, ok_faith = parse_noul(resp, "spec_faithful")
    p_ambig, c_ambig, ok_ambig = parse_noul(resp, "spec_ambiguous")
    s_div, _, c_div, ok_div = parse_score(resp, "paraphrase_diversity")

    reasons: list[str] = []
    if not (ok_faith and ok_ambig and ok_div):
        reasons.append("decision_refusal_or_malformed")
    else:
        assert p_faith is not None and p_ambig is not None and s_div is not None
        if p_faith < min_faithful:
            reasons.append(f"spec_faithful<{min_faithful:.2f} ({p_faith:.3f})")
        if p_ambig > max_ambiguous:
            reasons.append(f"spec_ambiguous>{max_ambiguous:.2f} ({p_ambig:.3f})")
        if has_paraphrases and s_div < min_diversity:
            reasons.append(f"paraphrase_diversity<{min_diversity:.2f} ({s_div:.3f})")

    meta = {
        "mode": "spec",
        "keep": len(reasons) == 0,
        "reject_reasons": reasons,
        "spec_faithful": p_faith,
        "spec_faithful_conf": c_faith,
        "spec_ambiguous": p_ambig,
        "spec_ambiguous_conf": c_ambig,
        "paraphrase_diversity": s_div,
        "paraphrase_diversity_conf": c_div,
    }
    return (len(reasons) == 0), reasons, meta


def evaluate_dpo_row(
    row: dict[str, Any],
    resp: dict[str, Any],
    *,
    min_prompt_clear: float = 0.65,
    min_chosen_better: float = 0.60,
    min_quality: float = 1.50,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Apply fail-closed QA gate to one verified DPO row (preserving hard Z3 invariant)."""
    p_clear, c_clear, ok_clear = parse_noul(resp, "prompt_clear")
    p_better, c_better, ok_better = parse_noul(resp, "chosen_clearly_better")
    s_qual, _, c_qual, ok_qual = parse_score(resp, "data_quality")

    reasons: list[str] = []
    # Hard formal invariant: never keep a DPO row not Z3-proved on both sides.
    if not bool(row.get("z3_proved_both")):
        reasons.append("z3_proved_both_false")
    if not (ok_clear and ok_better and ok_qual):
        reasons.append("decision_refusal_or_malformed")
    else:
        assert p_clear is not None and p_better is not None and s_qual is not None
        if p_clear < min_prompt_clear:
            reasons.append(f"prompt_clear<{min_prompt_clear:.2f} ({p_clear:.3f})")
        if p_better < min_chosen_better:
            reasons.append(f"chosen_clearly_better<{min_chosen_better:.2f} ({p_better:.3f})")
        if s_qual < min_quality:
            reasons.append(f"data_quality<{min_quality:.2f} ({s_qual:.3f})")

    meta = {
        "mode": "dpo",
        "keep": len(reasons) == 0,
        "reject_reasons": reasons,
        "prompt_clear": p_clear,
        "prompt_clear_conf": c_clear,
        "chosen_clearly_better": p_better,
        "chosen_clearly_better_conf": c_better,
        "data_quality": s_qual,
        "data_quality_conf": c_qual,
    }
    return (len(reasons) == 0), reasons, meta


def qa_filter_rows(
    rows: Sequence[dict[str, Any]],
    client: DecisionClient,
    *,
    mode: str = "auto",
    concurrency: int = 4,
    min_faithful: float = 0.65,
    max_ambiguous: float = 0.40,
    min_diversity: float = 1.20,
    min_prompt_clear: float = 0.65,
    min_chosen_better: float = 0.60,
    min_quality: float = 1.50,
    attach_qa_meta: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run decision-model QA filtering over a sequence of spec or DPO JSONL rows."""
    t0 = time.perf_counter()
    if not rows:
        report = {
            "schema": "finiteloop-qa-filter-v1",
            "backend": client.backend,
            "model": client.model,
            "mode": mode,
            "total": 0,
            "kept": 0,
            "rejected": 0,
            "keep_rate": 0.0,
            "reason_counts": {},
            "usage": client.usage.as_dict(),
            "elapsed_sec": 0.0,
        }
        return [], [], report

    resolved_mode = detect_row_mode(rows[0]) if mode == "auto" else mode
    if resolved_mode not in ("spec", "dpo"):
        raise ValueError(f"Unsupported QA mode: {resolved_mode!r}")

    req_items: list[tuple[str, dict[str, dict[str, Any]]]] = []
    has_para_flags: list[bool] = []

    if resolved_mode == "spec":
        for r in rows:
            st, has_p = format_spec_qa_state(r)
            req_items.append((st, SPEC_QA_QUESTIONS))
            has_para_flags.append(has_p)
    else:
        for r in rows:
            req_items.append((format_dpo_qa_state(r), DPO_QA_QUESTIONS))
            has_para_flags.append(False)

    responses = decide_many(client, req_items, concurrency=concurrency)

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}

    for r, resp, has_p in zip(rows, responses, has_para_flags):
        if resolved_mode == "spec":
            ok, reasons, meta = evaluate_spec_row(
                r,
                resp,
                has_paraphrases=has_p,
                min_faithful=min_faithful,
                max_ambiguous=max_ambiguous,
                min_diversity=min_diversity,
            )
        else:
            ok, reasons, meta = evaluate_dpo_row(
                r,
                resp,
                min_prompt_clear=min_prompt_clear,
                min_chosen_better=min_chosen_better,
                min_quality=min_quality,
            )

        out_row = dict(r)
        if attach_qa_meta:
            out_row["decision_qa"] = {
                "backend": client.backend,
                "model": client.model,
                **meta,
            }
        if ok:
            kept.append(out_row)
        else:
            rejected.append(out_row)
            for reason in reasons:
                bucket = reason.split(" ", 1)[0]
                reason_counts[bucket] = reason_counts.get(bucket, 0) + 1

    report = {
        "schema": "finiteloop-qa-filter-v1",
        "backend": client.backend,
        "model": client.model,
        "mode": resolved_mode,
        "total": len(rows),
        "kept": len(kept),
        "rejected": len(rejected),
        "keep_rate": round(len(kept) / len(rows), 4),
        "reason_counts": dict(sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "usage": client.usage.as_dict(),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return kept, rejected, report


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in Spec, Paraphrase & Verified-DPO QA Gate (`liquid/d1.3-ultra`)."
    )
    parser.add_argument("--in", dest="input_path", type=Path, required=True, help="Input JSONL dataset.")
    parser.add_argument("--out-kept", type=Path, default=None, help="Output JSONL for rows passing QA.")
    parser.add_argument("--out-rejected", type=Path, default=None, help="Output JSONL for rows rejected by QA.")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON summary report path.")
    parser.add_argument("--mode", choices=["auto", "spec", "dpo"], default="auto")
    parser.add_argument(
        "--backend",
        choices=["heuristic", "openrouter", "auto"],
        default="heuristic",
        help="Decision backend: offline 'heuristic' (default), 'openrouter' (liquid/d1.3-ultra), or 'auto'.",
    )
    parser.add_argument("--model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--max-usd", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows to inspect (0 = all).")
    parser.add_argument("--min-faithful", type=float, default=0.65)
    parser.add_argument("--max-ambiguous", type=float, default=0.40)
    parser.add_argument("--min-diversity", type=float, default=1.20)
    parser.add_argument("--min-prompt-clear", type=float, default=0.65)
    parser.add_argument("--min-chosen-better", type=float, default=0.60)
    parser.add_argument("--min-quality", type=float, default=1.50)
    parser.add_argument("--strip-qa-meta", action="store_true", help="Do not attach `decision_qa` metadata to kept rows.")
    parser.add_argument("--json", action="store_true", help="Print strict JSON summary to stdout.")
    args = parser.parse_args(argv)

    raw_lines = [ln for ln in args.input_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in raw_lines]
    if args.limit > 0:
        rows = rows[: args.limit]

    client = make_decision_client(
        args.backend,
        model=args.model,
        max_usd=args.max_usd,
    )
    kept, rejected, report = qa_filter_rows(
        rows,
        client,
        mode=args.mode,
        concurrency=args.concurrency,
        min_faithful=args.min_faithful,
        max_ambiguous=args.max_ambiguous,
        min_diversity=args.min_diversity,
        min_prompt_clear=args.min_prompt_clear,
        min_chosen_better=args.min_chosen_better,
        min_quality=args.min_quality,
        attach_qa_meta=not args.strip_qa_meta,
    )

    if args.out_kept is not None:
        _write_jsonl(args.out_kept, kept)
    if args.out_rejected is not None:
        _write_jsonl(args.out_rejected, rejected)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"[qa-filter] mode={report['mode']} backend={report['backend']} model={report['model']} | "
        f"kept={report['kept']}/{report['total']} ({report['keep_rate'] * 100:.1f}%) "
        f"rejected={report['rejected']} | "
        f"tokens={report['usage']['input_tokens']} cost=${report['usage']['cost_usd']:.6f} "
        f"elapsed={report['elapsed_sec']}s"
    )
    if report["reason_counts"]:
        print(f"[qa-filter] reject_reasons: {report['reason_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
