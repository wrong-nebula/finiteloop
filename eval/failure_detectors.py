#!/usr/bin/env python3
"""Deterministic Failure-Detector Registry & Root-Cause Attribution (`eval/failure_detectors.py`).

Inspired by NVIDIA AutoFA's executable detector library, normalized precision
(`ppv@pi0`), coverage ranking, and model-vs-harness-vs-oracle blame attribution —
specialized for `finiteloop`'s deterministic ARM64 JIT / Z3 / CryptoGate /
Best-of-N traces (zero external LLM judge required).

Supports analyzing:
  - Best-of-N JSON outputs (`runs/best_of_n_m1/best_of_16_*.json`, plus optional
    raw candidate pools via `--candidates-gz`),
  - `./anc compile-* --json` / CEGIS / CryptoGate audit JSON / JSONL logs,
  - Upstream object-audit reports (`runs/upstream_full_builds_audit.json`),
  - Checkpoint-to-checkpoint regressions via `--diff <baseline_report.json>`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARM64_RET_WORD = 0xD65F03C0
HEX_TOKEN_RE = re.compile(r"^[0-9a-fA-F]{8}$")


def _parse_u32_words(text: str) -> bytes | None:
    toks = text.strip().split()
    if not toks or not all(HEX_TOKEN_RE.match(t) for t in toks):
        return None
    return b"".join(int(t, 16).to_bytes(4, "little") for t in toks)


@dataclass(frozen=True)
class FailureDetector:
    """One versioned, deterministic root-cause detector."""

    id: str
    blame: str  # "model" | "harness" | "oracle"
    description: str
    remediation: str
    detect: Callable[[dict[str, Any]], bool]


def _extract_u32_words(rec: dict[str, Any]) -> tuple[list[int] | None, bool]:
    """Extract raw ARM64 32-bit words from a normalized trace record.

    Returns `(words_or_none, has_code_text)`.
    """
    raw_text = str(
        rec.get("prediction")
        or rec.get("u32_words")
        or rec.get("candidate")
        or rec.get("arm64_u32_words")
        or ""
    ).strip()
    if not raw_text:
        return None, False
    toks = raw_text.split()
    if toks and all(HEX_TOKEN_RE.match(t) for t in toks):
        return [int(t, 16) for t in toks], True
    raw_bytes = _parse_u32_words(raw_text)
    if raw_bytes and len(raw_bytes) % 4 == 0:
        words = [int.from_bytes(raw_bytes[i : i + 4], "little") for i in range(0, len(raw_bytes), 4)]
        return words, True
    return None, True


def _is_failed_record(rec: dict[str, Any]) -> bool:
    """Return True if this trace record represents a failed compilation / audit / rollout."""
    if "passed_overall" in rec:
        return not bool(rec["passed_overall"])
    if "verified" in rec:
        return not bool(rec["verified"])
    if "certified" in rec:
        return not bool(rec["certified"])
    reason = str(rec.get("reason") or rec.get("status") or "").lower()
    if reason in ("exact_pass", "patched", "verified", "certified_ct"):
        return False
    if "first_pass_k" in rec:
        return rec["first_pass_k"] is None
    if "passed" in rec and "total" in rec and int(rec["total"]) > 0:
        return int(rec["passed"]) < int(rec["total"])
    if reason:
        return True
    return False


def _det_malformed_hex(rec: dict[str, Any]) -> bool:
    reason = str(rec.get("reason") or rec.get("status") or "").lower()
    if reason in ("malformed_hex", "bad_hex", "invalid_hex", "empty_output"):
        return True
    words, has_text = _extract_u32_words(rec)
    return has_text and words is None


def _det_missing_ret(rec: dict[str, Any]) -> bool:
    words, _ = _extract_u32_words(rec)
    if not words:
        return False
    return words[-1] != ARM64_RET_WORD


def _det_abi_or_illegal_insn(rec: dict[str, Any]) -> bool:
    reason = str(rec.get("reason") or rec.get("status") or "").lower()
    if any(k in reason for k in ("abi_unsafe", "illegal_insn", "forbidden", "memory_oob", "sp_unbalanced")):
        return True
    errs = " ".join(str(e) for e in (rec.get("errors") or rec.get("reasons") or [])).lower()
    return any(k in errs for k in ("abi_unsafe", "memory_oob", "non_nop_tail"))


def _det_jit_crash(rec: dict[str, Any]) -> bool:
    if rec.get("crashed") or rec.get("jit_crashed"):
        return True
    sig = int(rec.get("sig", rec.get("jit_sig", 0)) or 0)
    if sig != 0:
        return True
    reason = str(rec.get("reason") or "").lower()
    return "crash" in reason or "sigill" in reason or "sigsegv" in reason


def _det_const_imm_or_off_by_one(rec: dict[str, Any]) -> bool:
    """Detect constant additive or XOR offset error on `first_failure` (classic ARM64 imm12/shift bug)."""
    ff = rec.get("first_failure")
    if not isinstance(ff, dict):
        return False
    exp = ff.get("expected")
    act = ff.get("actual")
    if not isinstance(exp, int) or not isinstance(act, int) or exp == act:
        return False
    diff = (act - exp) & ((1 << 64) - 1)
    sdiff = diff - (1 << 64) if diff >= (1 << 63) else diff
    x = (act ^ exp) & ((1 << 64) - 1)
    # Small constant delta (off-by-1..64) or single-bit / power-of-two immediate mismatch
    return (0 < abs(sdiff) <= 64) or (x != 0 and (x & (x - 1)) == 0)


def _det_partial_pass_edge_case(rec: dict[str, Any]) -> bool:
    if not _is_failed_record(rec):
        return False
    passed = int(rec.get("passed", 0) or 0)
    total = int(rec.get("total", 0) or 0)
    return total >= 4 and 0 < passed < total and (passed / total) >= 0.5


def _det_zero_pass_semantic(rec: dict[str, Any]) -> bool:
    if not _is_failed_record(rec):
        return False
    if _det_malformed_hex(rec) or _det_missing_ret(rec) or _det_jit_crash(rec) or _det_abi_or_illegal_insn(rec):
        return False
    reason = str(rec.get("reason") or "").lower()
    if reason in ("wrong_output", "no_pass"):
        return True
    if "passed" in rec and "total" in rec and int(rec["total"]) > 0:
        return int(rec["passed"]) == 0
    return rec.get("first_pass_k") is None and bool(rec.get("prediction") is None or _extract_u32_words(rec)[0] is not None)


def _det_ct_timing_violation(rec: dict[str, Any]) -> bool:
    if rec.get("ct_static") is False:
        return True
    reason = str(rec.get("reason") or rec.get("verdict") or "").lower()
    if "timing_leak" in reason or "ct_static_failed" in reason or "var_time" in reason:
        return True
    errs = " ".join(str(e) for e in (rec.get("errors") or rec.get("reasons") or [])).lower()
    return "timing_leak" in errs or "var_time" in errs or "secret_branch" in errs


def _det_verbose_bloated_pass(rec: dict[str, Any]) -> bool:
    """Functionally passing candidate that emits >25% more ARM64 bytes than Clang -O2 (DPO brevity target)."""
    if _is_failed_record(rec):
        return False
    words, _ = _extract_u32_words(rec)
    row = rec.get("row") if isinstance(rec.get("row"), dict) else rec
    base_bytes = int(row.get("arm64_bytes", rec.get("baseline_bytes", 0)) or 0)
    cand_bytes = int(rec.get("code_bytes", len(words) * 4 if words else 0) or 0)
    return base_bytes >= 8 and cand_bytes > int(base_bytes * 1.25)


def _det_reloc_or_barrier_harness(rec: dict[str, Any]) -> bool:
    text = " ".join(
        [
            str(rec.get("status") or ""),
            str(rec.get("reason") or ""),
            " ".join(str(e) for e in (rec.get("errors") or [])),
        ]
    ).lower()
    return any(
        k in text
        for k in (
            "skipped_relocs",
            "reloc_instruction_modified",
            "barrier_instruction_modified",
            "branch_target_inside_modified_region",
            "skipped_indirect_branch",
        )
    )


def _det_oracle_z3_or_cert_timeout(rec: dict[str, Any]) -> bool:
    text = " ".join(
        [
            str(rec.get("status") or ""),
            str(rec.get("z3_status") or ""),
            str(rec.get("cert_status") or ""),
            " ".join(str(e) for e in (rec.get("errors") or [])),
        ]
    ).lower()
    return any(
        k in text
        for k in (
            "timeout",
            "rlimit",
            "bounded_unroll_truncated",
            "unsupported_mem64",
            "unsupported_insn",
            "unknown",
        )
    )


REGISTRY: tuple[FailureDetector, ...] = (
    FailureDetector(
        id="malformed_or_non_4b_hex",
        blame="model",
        description="Output is non-hex, empty, or not 4-byte ARM64 word-aligned.",
        remediation="Strengthen u32_words grammar formatting in SFT warm-start and completion-only loss.",
        detect=_det_malformed_hex,
    ),
    FailureDetector(
        id="missing_ret_terminator",
        blame="model",
        description="Valid ARM64 words emitted without trailing `ret` (0xd65f03c0).",
        remediation="Add EOS/ret termination examples and gate length penalties strictly on exact_pass==1.",
        detect=_det_missing_ret,
    ),
    FailureDetector(
        id="illegal_or_abi_unsafe_insn",
        blame="model",
        description="Candidate violates leaf ABI (sp/x18..x30/branch/memory OOB).",
        remediation="Curate negative ABI counterexamples via CEGIS surgical_patch.",
        detect=_det_abi_or_illegal_insn,
    ),
    FailureDetector(
        id="jit_crash_or_sigill",
        blame="model",
        description="Candidate crashed on native Apple Silicon MAP_JIT (SIGILL/SIGSEGV/SIGBUS).",
        remediation="Filter invalid opcodes and add disassembly-grounded CEGIS repair pairs.",
        detect=_det_jit_crash,
    ),
    FailureDetector(
        id="const_imm_or_off_by_one",
        blame="model",
        description="Wrong output differs by small constant (<=64) or single bit (ARM64 imm12/shift bug).",
        remediation="Generate targeted ARM64 immediate-encoding & shift-bitfield synthetic SFT/patch pairs.",
        detect=_det_const_imm_or_off_by_one,
    ),
    FailureDetector(
        id="partial_pass_edge_case",
        blame="model",
        description="Passes >=50% of vectors but fails boundary/sign/overflow cases (e.g. asr vs lsr, csel cond).",
        remediation="Add signed/unsigned boundary-vector CEGIS repair examples.",
        detect=_det_partial_pass_edge_case,
    ),
    FailureDetector(
        id="zero_pass_semantic_mismatch",
        blame="model",
        description="Valid executable ARM64 that fails functional semantics across test vectors.",
        remediation="Expand Best-of-N / STaR self-play coverage on underrepresented op families.",
        detect=_det_zero_pass_semantic,
    ),
    FailureDetector(
        id="ct_violation_variable_time_or_branch",
        blame="model",
        description="Fails CryptoGate constant-time audit (udiv/sdiv, secret branch, or dudect |t|>=4.5).",
        remediation="Increase GRPO branchless CT bonus (`reward_ct_weight`) and csel/cmn synthesis pairs.",
        detect=_det_ct_timing_violation,
    ),
    FailureDetector(
        id="verbose_bloated_passing_code",
        blame="model",
        description="Functionally passing ARM64 is >25% larger than Clang -O2 baseline.",
        remediation="Run verified both-correct brevity DPO (`pipeline/build_verified_dpo.py`) + solved-only GRPO shaping.",
        detect=_det_verbose_bloated_pass,
    ),
    FailureDetector(
        id="reloc_or_barrier_rejected",
        blame="harness",
        description="Object rewriter/rechecker skipped or rejected due to relocation or CFG barrier constraints.",
        remediation="Use reloc-safe straight-line region superopt (`anc_opt/region_opt.py`); do not retrain model.",
        detect=_det_reloc_or_barrier_harness,
    ),
    FailureDetector(
        id="z3_or_cert_timeout",
        blame="oracle",
        description="SMT oracle timed out, hit rlimit, or encountered unsupported lifter opcode (not a model bug).",
        remediation="Extend lifter/induction/chunking in `verifier/`; exclude from model failure training set.",
        detect=_det_oracle_z3_or_cert_timeout,
    ),
)


def normalized_ppv(tp: int, fp: int, *, total_fail: int, total_pass: int, pi0: float = 0.30) -> float:
    """AutoFA normalized precision `ppv@pi0`: expected PPV at standardized failure base rate `pi0`."""
    tpr = tp / max(total_fail, 1)
    fpr = fp / max(total_pass, 1)
    denom = pi0 * tpr + (1.0 - pi0) * fpr
    if denom <= 0.0:
        return 0.0
    return (pi0 * tpr) / denom


def load_trace_records(path: Path) -> list[dict[str, Any]]:
    """Load trace records from JSON, JSONL, or `.json.gz`."""
    raw_text = gzip.open(path, "rt", encoding="utf-8").read() if path.suffix == ".gz" else path.read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        return []
    if path.suffix == ".jsonl":
        return [json.loads(ln) for ln in stripped.splitlines() if ln.strip()]
    obj = json.loads(stripped)
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        for key in ("items", "results", "records", "symbols", "modified_symbols"):
            if isinstance(obj.get(key), list):
                return [x for x in obj[key] if isinstance(x, dict)]
        if isinstance(obj.get("projects"), list):
            # Flatten `runs/upstream_full_builds_audit.json`
            out: list[dict[str, Any]] = []
            for p in obj["projects"]:
                for po in p.get("patched_objects", []):
                    for m in po.get("modified_symbols", []):
                        out.append({"project": p.get("project"), "object": po.get("object"), **m})
            return out
        return [obj]
    return []


def analyze_records(
    records: list[dict[str, Any]],
    *,
    pi0: float = 0.30,
    detectors: tuple[FailureDetector, ...] = REGISTRY,
) -> dict[str, Any]:
    """Run all deterministic failure detectors and compute AutoFA-style attribution & priority ranking."""
    total = len(records)
    fail_flags = [_is_failed_record(r) for r in records]
    total_fail = sum(1 for f in fail_flags if f)
    total_pass = total - total_fail

    blame_counts = {"model": 0, "harness": 0, "oracle": 0, "unclassified_failure": 0}
    detector_stats: list[dict[str, Any]] = []

    # Per-item blame assignment (priority: oracle > harness > model so non-model faults aren't misattributed)
    item_hits: list[list[FailureDetector]] = [[] for _ in range(total)]
    for det in detectors:
        tp = fp = 0
        sample_ids: list[str] = []
        for idx, rec in enumerate(records):
            hit = bool(det.detect(rec))
            if hit:
                item_hits[idx].append(det)
                if fail_flags[idx]:
                    tp += 1
                else:
                    fp += 1
                if len(sample_ids) < 5:
                    sample_ids.append(str(rec.get("id") or rec.get("symbol") or f"item_{idx}"))
        # Special case: `verbose_bloated_passing_code` intentionally targets passing records
        if det.id == "verbose_bloated_passing_code":
            cov = fp / max(total_pass, 1)
            ppv = 1.0 if fp > 0 else 0.0
            hits_total = fp
        else:
            cov = tp / max(total_fail, 1)
            ppv = normalized_ppv(tp, fp, total_fail=total_fail, total_pass=total_pass, pi0=pi0)
            hits_total = tp + fp
        priority = round(cov * ppv, 4)
        detector_stats.append(
            {
                "id": det.id,
                "blame": det.blame,
                "tp_fail_hits": tp,
                "fp_pass_hits": fp,
                "total_hits": hits_total,
                "coverage": round(cov, 4),
                "ppv_at_pi0": round(ppv, 4),
                "priority_score": priority,
                "description": det.description,
                "remediation": det.remediation,
                "sample_ids": sample_ids,
            }
        )

    for idx, is_fail in enumerate(fail_flags):
        if not is_fail:
            continue
        blames = {d.blame for d in item_hits[idx]}
        if "oracle" in blames:
            blame_counts["oracle"] += 1
        elif "harness" in blames:
            blame_counts["harness"] += 1
        elif "model" in blames:
            blame_counts["model"] += 1
        else:
            blame_counts["unclassified_failure"] += 1

    detector_stats.sort(key=lambda x: (-x["priority_score"], -x["total_hits"], x["id"]))
    return {
        "schema": "finiteloop-failure-analysis-v1",
        "pi0": pi0,
        "summary": {
            "total_records": total,
            "passing_records": total_pass,
            "failing_records": total_fail,
            "pass_rate": round(total_pass / max(total, 1), 4),
            "blame_breakdown": blame_counts,
        },
        "detectors": detector_stats,
        "top_training_priorities": [
            {
                "id": d["id"],
                "priority_score": d["priority_score"],
                "coverage": d["coverage"],
                "remediation": d["remediation"],
            }
            for d in detector_stats
            if d["blame"] == "model" and d["total_hits"] > 0
        ][:5],
    }


def diff_reports(base_report: dict[str, Any], cand_report: dict[str, Any]) -> dict[str, Any]:
    """Compare two failure-detector reports across checkpoints to track per-mode improvements/regressions."""
    base_map = {d["id"]: d for d in base_report.get("detectors", [])}
    cand_map = {d["id"]: d for d in cand_report.get("detectors", [])}
    deltas = []
    for det_id in sorted(set(base_map) | set(cand_map)):
        b_hits = int(base_map.get(det_id, {}).get("total_hits", 0))
        c_hits = int(cand_map.get(det_id, {}).get("total_hits", 0))
        if b_hits != c_hits:
            deltas.append(
                {
                    "id": det_id,
                    "blame": cand_map.get(det_id, base_map.get(det_id, {})).get("blame"),
                    "base_hits": b_hits,
                    "cand_hits": c_hits,
                    "delta_hits": c_hits - b_hits,
                }
            )
    return {
        "base_pass_rate": base_report["summary"]["pass_rate"],
        "cand_pass_rate": cand_report["summary"]["pass_rate"],
        "pass_rate_delta": round(cand_report["summary"]["pass_rate"] - base_report["summary"]["pass_rate"], 4),
        "detector_deltas": deltas,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic failure-detector registry & root-cause attribution.")
    ap.add_argument("inputs", nargs="+", type=Path, help="Eval JSON / JSONL / .json.gz trace file(s)")
    ap.add_argument("--pi0", type=float, default=0.30, help="Standardized failure rate for normalized ppv@pi0")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    ap.add_argument("--diff", type=Path, default=None, help="Optional baseline report JSON for checkpoint diff")
    ap.add_argument("--json", action="store_true", help="Emit strict JSON to stdout")
    args = ap.parse_args()

    records: list[dict[str, Any]] = []
    for p in args.inputs:
        records.extend(load_trace_records(p))

    report = analyze_records(records, pi0=args.pi0)
    if args.diff is not None and args.diff.exists():
        base_rep = json.loads(args.diff.read_text(encoding="utf-8"))
        report["checkpoint_diff"] = diff_reports(base_rep, report)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        s = report["summary"]
        print(
            f"[failure-detectors] records={s['total_records']} pass={s['passing_records']} "
            f"fail={s['failing_records']} ({s['pass_rate']*100:.1f}% pass) blame={s['blame_breakdown']}"
        )
        for d in report["detectors"]:
            if d["total_hits"] > 0:
                print(
                    f"  [{d['blame']:7s}] {d['id']:36s} hits={d['total_hits']:4d} "
                    f"cov={d['coverage']:.3f} ppv@{report['pi0']:.2f}={d['ppv_at_pi0']:.3f} "
                    f"prio={d['priority_score']:.4f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
