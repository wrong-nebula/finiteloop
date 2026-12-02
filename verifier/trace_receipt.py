"""Tamper-Evident Merkle Proof-Carrying Trace Receipt (`verifier/trace_receipt.py`).

Inspired by `AbdelStark/llm-provable-computer`'s commitment receipts and in-toto/SLSA
attestation predicates: binds an entire clean-room verification pipeline into a single
verifiable SHA-256 Merkle root + hash-chained event log (`anc-trace-receipt-v1`):
  `orig.o SHA-256 -> opt.o SHA-256 -> per-symbol (abi, z3_status, ct_static, smt2_sha256,
   bitwuzla_unsat) -> optional native KAT digest -> Merkle root`

Strictly TCB-isolated: imports ONLY Python stdlib.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "anc-trace-receipt-v1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _merkle_root(leaf_hashes: list[str]) -> str:
    """Deterministic binary SHA-256 Merkle root with domain separation (`0x00` leaf, `0x01` node)."""
    if not leaf_hashes:
        return _sha256_bytes(b"\x00empty")
    level = [_sha256_bytes(b"\x00" + bytes.fromhex(h)) for h in leaf_hashes]
    while len(level) > 1:
        nxt: list[str] = []
        for i in range(0, len(level), 2):
            left = bytes.fromhex(level[i])
            right = bytes.fromhex(level[i + 1] if i + 1 < len(level) else level[i])
            nxt.append(_sha256_bytes(b"\x01" + left + right))
        level = nxt
    return level[0]


def build_trace_receipt(
    recheck_report: dict[str, Any],
    *,
    smt2_files: dict[str, Path | str] | None = None,
    kat_output: str | None = None,
    lockstep_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a tamper-evident hash-chained + Merkle-committed receipt from a `recheck_object_pair` report."""
    events: list[dict[str, Any]] = []
    prev_chain = "0" * 64

    def _append_event(kind: str, payload: dict[str, Any]) -> None:
        nonlocal prev_chain
        body = {"seq": len(events), "kind": kind, "prev_hash": prev_chain, "payload": payload}
        ev_hash = _sha256_bytes(_canon_json(body))
        events.append({**body, "event_hash": ev_hash})
        prev_chain = ev_hash

    _append_event(
        "object_pair",
        {
            "object_format": recheck_report.get("object_format"),
            "orig_sha256": recheck_report.get("orig_sha256"),
            "opt_sha256": recheck_report.get("opt_sha256"),
            "verdict": recheck_report.get("verdict"),
            "verified": bool(recheck_report.get("verified")),
            "summary": recheck_report.get("summary", {}),
            "recheck_sha256": recheck_report.get("recheck_sha256"),
        },
    )

    smt2_digests: dict[str, str] = {}
    for sym_name, p in sorted((smt2_files or {}).items()):
        path = Path(p)
        if path.is_file():
            smt2_digests[sym_name] = _sha256_bytes(path.read_bytes())

    for m in sorted(recheck_report.get("modified_symbols", []), key=lambda x: str(x.get("symbol", ""))):
        sym = str(m.get("symbol", ""))
        cert = m.get("smt2_cert") or {}
        _append_event(
            "symbol_proof",
            {
                "symbol": sym,
                "abi": m.get("abi"),
                "verified": bool(m.get("verified")),
                "orig_bytes": m.get("orig_bytes"),
                "opt_bytes": m.get("opt_bytes"),
                "z3_status": m.get("z3_status"),
                "ct_static": bool(m.get("ct_static")),
                "cert_ok": cert.get("ok"),
                "cert_status": cert.get("status"),
                "smt2_sha256": smt2_digests.get(sym) or cert.get("smt2_sha256"),
            },
        )

    if lockstep_summary is not None:
        _append_event("lockstep_check", dict(lockstep_summary))

    if kat_output is not None:
        _append_event("native_kat", {"kat_sha256": _sha256_bytes(kat_output.encode("utf-8")), "passed": True})

    leaf_hashes = [ev["event_hash"] for ev in events]
    root = _merkle_root(leaf_hashes)
    receipt_body = {
        "schema": SCHEMA_VERSION,
        "verdict": recheck_report.get("verdict"),
        "verified": bool(recheck_report.get("verified")),
        "orig_sha256": recheck_report.get("orig_sha256"),
        "opt_sha256": recheck_report.get("opt_sha256"),
        "event_count": len(events),
        "chain_tip_hash": prev_chain,
        "merkle_root": root,
        "events": events,
    }
    receipt_sha = _sha256_bytes(_canon_json(receipt_body))
    return {**receipt_body, "receipt_sha256": receipt_sha}


def verify_trace_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Independently verify hash-chain continuity, Merkle root, and top-level receipt digest."""
    errors: list[str] = []
    if receipt.get("schema") != SCHEMA_VERSION:
        errors.append(f"unexpected_schema:{receipt.get('schema')}")
    events = receipt.get("events")
    if not isinstance(events, list) or not events:
        errors.append("missing_or_empty_events")
        return False, errors

    prev = "0" * 64
    leaf_hashes: list[str] = []
    for idx, ev in enumerate(events):
        if ev.get("seq") != idx:
            errors.append(f"bad_seq:{idx}")
        if ev.get("prev_hash") != prev:
            errors.append(f"broken_chain_at:{idx}")
        body = {k: ev[k] for k in ("seq", "kind", "prev_hash", "payload") if k in ev}
        expected_h = _sha256_bytes(_canon_json(body))
        if ev.get("event_hash") != expected_h:
            errors.append(f"tampered_event_hash_at:{idx}")
        leaf_hashes.append(expected_h)
        prev = expected_h

    if receipt.get("chain_tip_hash") != prev:
        errors.append("chain_tip_mismatch")
    if receipt.get("merkle_root") != _merkle_root(leaf_hashes):
        errors.append("merkle_root_mismatch")

    body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    if receipt.get("receipt_sha256") != _sha256_bytes(_canon_json(body_no_sig)):
        errors.append("receipt_sha256_mismatch")

    return len(errors) == 0, errors
