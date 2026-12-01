#!/usr/bin/env python3
"""Opt-In Upstream Crypto & Binary Triage Router (`anc_opt/triage_router.py`).

Uses a System One decision model (`liquid/d1.3-ultra` via OpenRouter's
`POST /api/alpha/decisions`, or offline `--backend heuristic`) to rapidly triage
and prioritize symbols across ARM64 Mach-O and ELF64 `.o` object files BEFORE
spending expensive formal/neural budgets (`dudect`, Z3 region/loop-induction
superoptimization, or MLX CEGIS).

Trust-boundary contract:
  - Strictly ADVISORY and OPT-IN (offline-first).
  - Never replaces Z3 / Bitwuzla SMT equivalence proofs, static CT taint checks,
    or live M1 `MAP_JIT` / `dudect` measurements.
  - Fails CLOSED on any refusal/malformed decision answer by escalating the
    symbol for manual/formal inspection rather than silently dropping it.

Examples:
  # Offline zero-network dry run on bundled Mach-O & ELF64 crypto objects:
  python3 anc_opt/triage_router.py studio/public/samples/*.o --backend heuristic

  # Live `liquid/d1.3-ultra` triage via OpenRouter (~$0.000025/symbol):
  OPENROUTER_API_KEY=... python3 anc_opt/triage_router.py \
    studio/public/samples/*.o --backend openrouter --max-usd 0.50 --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.macho_rewriter import MachOSymbol, parse_macho_obj  # noqa: E402
from anc_opt.optimizer import classify_symbol_abi  # noqa: E402
from mlx_compiler.decision_client import (  # noqa: E402
    DEFAULT_DECISION_MODEL,
    DecisionClient,
    choice_question,
    decide_many,
    make_decision_client,
    noul_question,
    parse_choice,
    parse_noul,
    parse_score,
    score_question,
)
from verifier.client import is_constant_time_arm64  # noqa: E402
from verifier.mem_lifter import disassemble_with_addrs  # noqa: E402

OPT_FAMILY_CRITERIA: dict[str, str] = {
    "feat_sha3_keccak": (
        "Keccak / SHA-3 / ARX xor+rotate+bic pattern that can lower to Apple Silicon "
        "FEAT_SHA3 instructions (xar.2d, eor3.16b, rax1.2d, bcax.16b)."
    ),
    "ct_branchless_cmov": (
        "Secret-dependent branch, conditional swap, table select, or comparison that "
        "should be hardened into constant-time branchless csel/csneg/bsl.16b."
    ),
    "neon_simd_memcmp": (
        "Constant-time byte/word comparison, verification, or fixed-width xor/or reduction "
        "that vectorizes cleanly with NEON SIMD (ldp q, eor.16b, orr.16b, umaxv)."
    ),
    "carry_chain_bignum": (
        "Multi-limb big-integer or finite-field arithmetic (Curve25519, secp256k1, RSA, NTT) "
        "with carry/borrow chains (adds/adcs/sbcs/umulh) or heavy scalar spills."
    ),
    "mem_coalesce": (
        "Scalar byte/word unpack or adjacent stack/buffer loads & stores (ldrb/strb/ldr/str) "
        "that can coalesce into ldp/stp or wider NEON/64-bit accesses."
    ),
    "region_peephole": (
        "Relocation-bearing or larger function with local straight-line basic-block "
        "opportunities (redundant reloads, zero-store coalescing, dead mov/ALU cleanup)."
    ),
    "none": (
        "Small trivial helper, wrapper, or public non-crypto routine with low optimization "
        "and low constant-time audit value."
    ),
}

CT_AUDIT_PRIORITY_LEVELS: list[str] = [
    "0: Benign public-input helper or wrapper with negligible timing side-channel or optimization value.",
    "1: Low-priority routine; minor code-size/hygiene interest, unlikely to handle cryptographic secrets.",
    "2: Moderate priority; likely cryptographic or hot memory kernel with spills, byte loops, or minor CT risk.",
    "3: Critical priority; secret-bearing cryptographic routine with timing-leak risk (branches/divs/table loads) or major Apple Silicon speedup opportunity.",
]

TRIAGE_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_secret_bearing": noul_question(
        "Does this ARM64 function likely process cryptographic secrets (keys, nonces, private scalars, "
        "MAC tags, plaintexts, S-boxes, or sensitive state) rather than purely public data?",
        true_criteria="Symbol name, structure, or instruction pattern indicates secret-bearing cryptographic processing.",
        false_criteria="Routine appears purely public, boilerplate, or unrelated to cryptographic secrets.",
    ),
    "opt_family": choice_question(
        "Select the single highest-leverage FiniteLoop ARM64 optimization or constant-time hardening "
        "family for this symbol.",
        OPT_FAMILY_CRITERIA,
    ),
    "ct_audit_priority": score_question(
        "Rate the priority of running formal Z3/Bitwuzla verification, constant-time dudect auditing, "
        "and superoptimization on this ARM64 symbol.",
        CT_AUDIT_PRIORITY_LEVELS,
    ),
    "worth_cegis_or_mlx": noul_question(
        "Should FiniteLoop escalate this symbol to expensive formal/neural passes (Z3 mem64/region/loop-induction, "
        "CryptoGate dudect, or Stage-2 MLX CEGIS) beyond cheap syntactic checks?",
        true_criteria="High likelihood of a real CT hardening fix or meaningful Apple Silicon cycle/size win.",
        false_criteria="Unlikely to yield a meaningful CT fix or speedup; safe to deprioritize.",
    ),
}


@dataclass
class SymbolFeatures:
    obj_path: str
    obj_format: str
    symbol: str
    code_bytes: int
    slot_bytes: int
    insn_count: int
    has_relocs: bool
    reloc_count: int
    abi: str
    static_ct_ok: bool
    static_ct_reason: str
    branch_count: int
    cond_branch_count: int
    div_count: int
    spill_count: int
    byte_mem_count: int
    neon_count: int
    call_count: int
    disasm_snippet: str


def _detect_obj_format(path: Path) -> str:
    head = path.read_bytes()[:4]
    if head == b"\x7fELF":
        return "elf64"
    return "macho"


def extract_symbol_features(
    obj_path: Path,
    sym: MachOSymbol,
    *,
    obj_format: str,
    max_disasm_lines: int = 80,
) -> SymbolFeatures:
    """Extract deterministic static ARM64 features from one object symbol."""
    abi = classify_symbol_abi(sym)
    ct_ok, ct_reason = is_constant_time_arm64(sym.raw)
    dis_pairs = disassemble_with_addrs(sym.raw)

    branch_count = 0
    cond_branch_count = 0
    div_count = 0
    spill_count = 0
    byte_mem_count = 0
    neon_count = 0
    call_count = 0
    lines: list[str] = []

    for off, text in dis_pairs:
        low = text.strip().lower()
        mnem = low.split(None, 1)[0] if low else ""
        if mnem in ("bl", "blr", "blraa", "blrab"):
            call_count += 1
        elif mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz", "br", "braa", "brab"):
            branch_count += 1
            cond_branch_count += 1
        elif mnem == "b":
            branch_count += 1
        if mnem in ("udiv", "sdiv"):
            div_count += 1
        if mnem in ("ldrb", "strb", "ldrsb", "ldurb", "sturb"):
            byte_mem_count += 1
        if "[sp" in low and mnem.startswith(("ldr", "str", "ldp", "stp", "ldur", "stur")):
            spill_count += 1
        if "." in mnem or any(tok in low for tok in (" v0", " v1", " v2", " q0", " q1", " q2")):
            neon_count += 1
        if len(lines) < max_disasm_lines:
            lines.append(f"0x{off:04x}: {text}")

    if len(dis_pairs) > max_disasm_lines:
        lines.append(f"... ({len(dis_pairs) - max_disasm_lines} more instructions truncated)")

    return SymbolFeatures(
        obj_path=str(obj_path),
        obj_format=obj_format,
        symbol=sym.name,
        code_bytes=len(sym.raw),
        slot_bytes=sym.slot_bytes,
        insn_count=len(dis_pairs),
        has_relocs=sym.has_relocs,
        reloc_count=len(sym.reloc_offsets),
        abi=abi,
        static_ct_ok=ct_ok,
        static_ct_reason=ct_reason,
        branch_count=branch_count,
        cond_branch_count=cond_branch_count,
        div_count=div_count,
        spill_count=spill_count,
        byte_mem_count=byte_mem_count,
        neon_count=neon_count,
        call_count=call_count,
        disasm_snippet="\n".join(lines),
    )


def format_triage_state(feat: SymbolFeatures) -> str:
    """Format compact, token-efficient state text for a single symbol (~400–800 tokens)."""
    secret_branch_risk = (feat.cond_branch_count > 0 or feat.div_count > 0) and not feat.static_ct_ok
    header = (
        f"object: {Path(feat.obj_path).name} ({feat.obj_format})\n"
        f"symbol: {feat.symbol}\n"
        f"metrics: bytes={feat.code_bytes} insns={feat.insn_count} abi={feat.abi} "
        f"has_relocs={str(feat.has_relocs).lower()} relocs={feat.reloc_count} "
        f"static_ct_ok={str(feat.static_ct_ok).lower()} secret_branch_risk={str(secret_branch_risk).lower()} "
        f"branches={feat.branch_count} cond_branches={feat.cond_branch_count} divs={feat.div_count} calls={feat.call_count} "
        f"spills={feat.spill_count} byte_mem={feat.byte_mem_count} neon={feat.neon_count}\n"
        f"static_ct_note: {feat.static_ct_reason}\n"
        "arm64_disassembly:\n"
        f"{feat.disasm_snippet}"
    )
    return header


def _recommend_action(
    feat: SymbolFeatures,
    opt_family: str | None,
    escalate: bool,
    decision_status: str,
) -> str:
    if decision_status != "ok":
        return "manual_or_formal_review_refusal_failclosed"
    if not escalate:
        return "deprioritize_skip"
    if feat.has_relocs:
        return "anc_opt_regions_reloc_safe"
    if opt_family == "ct_branchless_cmov" and (feat.cond_branch_count > 0 or feat.div_count > 0):
        return "cryptogate_ct_repair_and_dudect"
    if opt_family in ("feat_sha3_keccak", "neon_simd_memcmp", "mem_coalesce", "carry_chain_bignum"):
        if feat.abi in ("mem64", "neon", "branched_scalar", "scalar"):
            return "anc_opt_z3_strict_cert"
        return "anc_opt_regions_and_cegis"
    if opt_family == "region_peephole":
        return "anc_opt_regions_z3_strict_cert"
    return "anc_opt_z3_strict_cert"


def triage_object_files(
    obj_paths: Sequence[Path],
    client: DecisionClient,
    *,
    min_bytes: int = 8,
    max_symbols: int = 0,
    include_relocs: bool = True,
    max_disasm_lines: int = 80,
    concurrency: int = 4,
    secret_threshold: float = 0.50,
    escalate_threshold: float = 0.50,
    priority_threshold: float = 1.75,
) -> dict[str, Any]:
    """Extract and triage all symbols across one or more Mach-O / ELF64 `.o` files."""
    t0 = time.perf_counter()
    features: list[SymbolFeatures] = []
    parsed_files: list[str] = []

    for p in obj_paths:
        obj_p = Path(p)
        if not obj_p.exists() or not obj_p.is_file():
            raise FileNotFoundError(f"Object file not found: {obj_p}")
        fmt = _detect_obj_format(obj_p)
        syms = parse_macho_obj(obj_p)
        parsed_files.append(str(obj_p))
        for sym in syms:
            if len(sym.raw) < min_bytes:
                continue
            if not include_relocs and sym.has_relocs:
                continue
            features.append(
                extract_symbol_features(
                    obj_p,
                    sym,
                    obj_format=fmt,
                    max_disasm_lines=max_disasm_lines,
                )
            )

    if max_symbols > 0:
        features = features[:max_symbols]

    req_items = [(format_triage_state(f), TRIAGE_QUESTIONS) for f in features]
    responses = decide_many(client, req_items, concurrency=concurrency)

    entries: list[dict[str, Any]] = []
    allowed_families = tuple(OPT_FAMILY_CRITERIA.keys())

    for feat, resp in zip(features, responses):
        p_sec, c_sec, ok_sec = parse_noul(resp, "is_secret_bearing")
        fam, fam_probs, c_fam, ok_fam = parse_choice(resp, "opt_family", allowed=allowed_families)
        prio, _, c_prio, ok_prio = parse_score(resp, "ct_audit_priority")
        p_cegis, c_cegis, ok_cegis = parse_noul(resp, "worth_cegis_or_mlx")

        all_ok = ok_sec and ok_fam and ok_prio and ok_cegis
        if not all_ok:
            decision_status = "refusal_failclosed"
            escalate = True
            composite_rank = 10.0  # Surface fail-closed items at top for review
        else:
            decision_status = "ok"
            assert p_sec is not None and prio is not None and p_cegis is not None
            has_ct_hazard = feat.cond_branch_count > 0 or feat.div_count > 0
            escalate = bool(
                p_sec >= secret_threshold
                or p_cegis >= escalate_threshold
                or prio >= priority_threshold
                or (has_ct_hazard and p_sec >= 0.25)
            )
            ct_bonus = 0.75 if (has_ct_hazard and p_sec >= 0.35) else 0.0
            composite_rank = round(prio + 1.5 * p_sec + 1.0 * p_cegis + ct_bonus, 4)

        action = _recommend_action(feat, fam, escalate, decision_status)
        entries.append(
            {
                "object": Path(feat.obj_path).name,
                "obj_format": feat.obj_format,
                "symbol": feat.symbol,
                "abi": feat.abi,
                "code_bytes": feat.code_bytes,
                "insn_count": feat.insn_count,
                "has_relocs": feat.has_relocs,
                "static_ct_ok": feat.static_ct_ok,
                "branches": feat.branch_count,
                "cond_branches": feat.cond_branch_count,
                "divs": feat.div_count,
                "spills": feat.spill_count,
                "byte_mem": feat.byte_mem_count,
                "decision_status": decision_status,
                "escalate": escalate,
                "composite_rank": composite_rank,
                "recommended_action": action,
                "decisions": {
                    "is_secret_bearing": p_sec,
                    "is_secret_bearing_conf": c_sec,
                    "opt_family": fam,
                    "opt_family_conf": c_fam,
                    "opt_family_probs": fam_probs,
                    "ct_audit_priority": prio,
                    "ct_audit_priority_conf": c_prio,
                    "worth_cegis_or_mlx": p_cegis,
                    "worth_cegis_or_mlx_conf": c_cegis,
                },
            }
        )

    entries.sort(key=lambda e: (-float(e["composite_rank"]), e["object"], e["symbol"]))

    by_family: dict[str, int] = {}
    for e in entries:
        fk = str(e["decisions"]["opt_family"] or "refusal")
        by_family[fk] = by_family.get(fk, 0) + 1

    escalated = [e for e in entries if e["escalate"]]
    failclosed = [e for e in entries if e["decision_status"] != "ok"]

    return {
        "schema": "finiteloop-triage-router-v1",
        "backend": client.backend,
        "model": client.model,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "files_scanned": len(parsed_files),
        "total_symbols": len(entries),
        "escalated_symbols": len(escalated),
        "deprioritized_symbols": len(entries) - len(escalated),
        "failclosed_refusals": len(failclosed),
        "family_histogram": dict(sorted(by_family.items(), key=lambda kv: (-kv[1], kv[0]))),
        "usage": client.usage.as_dict(),
        "symbols": entries,
    }


def _collect_inputs(paths: Sequence[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out.extend(sorted(p.rglob("*.o")))
        else:
            out.append(p)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in ARM64 Mach-O / ELF64 crypto & binary triage router (`liquid/d1.3-ultra`)."
    )
    parser.add_argument("targets", nargs="+", type=Path, help="One or more `.o` files or directories containing `.o` files.")
    parser.add_argument(
        "--backend",
        choices=["heuristic", "openrouter", "auto"],
        default="heuristic",
        help="Decision backend: offline 'heuristic' (default), 'openrouter' (liquid/d1.3-ultra), or 'auto'.",
    )
    parser.add_argument("--model", default=DEFAULT_DECISION_MODEL, help=f"OpenRouter decision model (default: {DEFAULT_DECISION_MODEL}).")
    parser.add_argument("--max-usd", type=float, default=1.0, help="Hard USD budget cap for OpenRouter Decisions calls.")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent decision API requests.")
    parser.add_argument("--min-bytes", type=int, default=8, help="Skip symbols smaller than this many bytes.")
    parser.add_argument("--max-symbols", type=int, default=0, help="Optional cap on number of symbols (0 = all).")
    parser.add_argument("--leaf-only", action="store_true", help="Exclude relocation-bearing symbols.")
    parser.add_argument("--secret-threshold", type=float, default=0.50)
    parser.add_argument("--escalate-threshold", type=float, default=0.50)
    parser.add_argument("--priority-threshold", type=float, default=1.75)
    parser.add_argument("--top", type=int, default=15, help="Number of top-ranked symbols to print in table mode.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write full JSON triage report.")
    parser.add_argument("--json", action="store_true", help="Print strict JSON report to stdout.")
    args = parser.parse_args(argv)

    obj_files = _collect_inputs(args.targets)
    if not obj_files:
        raise SystemExit("No `.o` object files found in targets.")

    client = make_decision_client(
        args.backend,
        model=args.model,
        max_usd=args.max_usd,
    )
    report = triage_object_files(
        obj_files,
        client,
        min_bytes=args.min_bytes,
        max_symbols=args.max_symbols,
        include_relocs=not args.leaf_only,
        concurrency=args.concurrency,
        secret_threshold=args.secret_threshold,
        escalate_threshold=args.escalate_threshold,
        priority_threshold=args.priority_threshold,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"[triage] backend={report['backend']} model={report['model']} | "
        f"files={report['files_scanned']} symbols={report['total_symbols']} | "
        f"escalated={report['escalated_symbols']} deprioritized={report['deprioritized_symbols']} "
        f"failclosed={report['failclosed_refusals']} | "
        f"tokens={report['usage']['input_tokens']} cost=${report['usage']['cost_usd']:.6f} "
        f"elapsed={report['elapsed_sec']}s"
    )
    print(f"[triage] families: {report['family_histogram']}")
    print(f"\nTop {min(args.top, len(report['symbols']))} symbols:")
    print(f"{'RANK':>6}  {'ESC':>3}  {'CT':>3}  {'BYTES':>5}  {'FAMILY':<19}  {'ACTION':<32}  SYMBOL")
    for row in report["symbols"][: args.top]:
        esc = "YES" if row["escalate"] else "no"
        if row["static_ct_ok"]:
            ct = "ok"
        elif row.get("cond_branches", 0) > 0 or row.get("divs", 0) > 0:
            ct = "VAR"
        else:
            ct = "mem"
        fam = str(row["decisions"]["opt_family"] or "refusal")
        print(
            f"{row['composite_rank']:6.2f}  {esc:>3}  {ct:>3}  {row['code_bytes']:5d}  "
            f"{fam:<19}  {row['recommended_action']:<32}  {row['object']}::{row['symbol']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
