"""Self-improving knowledge store, scoring, and rule evolution (`ct_hunter/knowledge.py`).

Maintains:
  - `knowledge/rules.json`: Dynamic signal weights, crypto priority regexes, learned
    true-positive opcode/instruction motifs, learned false-positive suppression rules,
    and regression canaries.
  - `knowledge/triage_history.jsonl`: Append-only ledger of audited findings and
    human/automated triage verdicts (`true_positive`, `compiler_regression`,
    `false_positive`, `needs_review`).

Every time verdicts are recorded and `evolve_rules()` runs:
  1. Empirical precision per `(signal, motif)` is recomputed with Laplace smoothing.
  2. Recurring instruction n-grams from confirmed leaks become priority boost rules.
  3. Recurring benign motifs from confirmed false positives (e.g., public NULL-pointer
     guard prologues, public length checks) become calibrated downweight rules—never
     suppressing Z3-confirmed leaks.
  4. New confirmed leak patterns are recorded as regression canaries so future sweeps
     automatically test every target for newly discovered bug classes.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"
RULES_PATH = KNOWLEDGE_DIR / "rules.json"
HISTORY_PATH = KNOWLEDGE_DIR / "triage_history.jsonl"

DEFAULT_RULES: dict[str, Any] = {
    "version": 1,
    "evolution_count": 0,
    "updated_at": "",
    "signal_weights": {
        "z3_confirmed_leak": 120.0,
        "opt_branch_regression": 85.0,
        "opt_csel_load_regression": 80.0,
        "csel_load": 65.0,
        "ct_named_inbody_branch": 60.0,
        "secret_table_load": 50.0,
        "var_time_div": 42.0,
        "ct_named_prologue_branch": 10.0,
    },
    "crypto_priority_patterns": [
        {"pattern": r"(mlkem|kyber|dilithium|mldsa|falcon|sphincs|slh|lms|xmss)", "boost": 30.0, "tag": "post_quantum"},
        {"pattern": r"(cmov|cswap|cond_|ct_|const_?time|constant_?compare|ct_select|ct_eq|mask)", "boost": 35.0, "tag": "ct_primitive"},
        {"pattern": r"(ecc|ecdsa|ed25519|ed448|curve25519|curve448|secp256|p256|p384|p521|fe_|ge_|scalar|mont|mulmod)", "boost": 28.0, "tag": "ecc_bignum"},
        {"pattern": r"(aes|gcm|ccm|chacha|poly1305|hmac|hkdf|unpad|pkcs|oaep|pss|rsa|sign|verify|decrypt|decaps)", "boost": 25.0, "tag": "symmetric_aead_pk"},
        {"pattern": r"(frost|monero|clsag|bulletproof|ring|pedersen|mpc|tss|dkg|bip39|hd_?deriv|seed|mnemonic)", "boost": 32.0, "tag": "web3_threshold_wallet"},
        {"pattern": r"(mp_|sp_|fp_|bn_)", "boost": 18.0, "tag": "bignum"},
    ],
    "low_priority_symbol_patterns": [
        {"pattern": r"(init|free|clear|new|delete|alloc|print|dump|debug|test|bench|str|hex|pem|der|asn|oid|encode|decode|parse|format|info|size|version|name|rng_health|selftest)", "penalty": -22.0, "tag": "non_secret_plumbing"},
    ],
    "learned_boost_motifs": [
        {
            "id": "seed_csel_ldr_neon",
            "motif": "csel->ldr_q",
            "boost": 25.0,
            "reason": "LLVM DAGCombiner SimplifySelectOps lowers masked NEON cmov to secret-address ldr qN, [csel]",
            "tp_count": 3,
        },
        {
            "id": "seed_o3_tbz_unswitch",
            "motif": "o2_branchless->o3_tbz",
            "boost": 35.0,
            "reason": "LLVM SimpleLoopUnswitchPass turns branchless masked loop into secret-dependent tbz/tbnz at -O3",
            "tp_count": 4,
        },
    ],
    "learned_fp_signatures": [
        {
            "id": "seed_null_guard",
            "motif": "prologue_cbz_ret_err",
            "penalty": -25.0,
            "reason": "Public NULL-pointer guard at function entry returning BAD_FUNC_ARG / NULL",
            "fp_count": 1,
        },
    ],
    "regression_canaries": [],
}


def ensure_knowledge_files() -> None:
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    if not RULES_PATH.exists():
        rules = dict(DEFAULT_RULES)
        rules["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        RULES_PATH.write_text(json.dumps(rules, indent=2) + "\n")
    if not HISTORY_PATH.exists():
        HISTORY_PATH.write_text("")


def load_rules() -> dict[str, Any]:
    ensure_knowledge_files()
    return json.loads(RULES_PATH.read_text())


def save_rules(rules: dict[str, Any]) -> None:
    ensure_knowledge_files()
    rules["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    RULES_PATH.write_text(json.dumps(rules, indent=2) + "\n")


def compute_asm_fingerprint(mnemonics: list[str], signal_type: str) -> str:
    """Stable short hash of a normalized opcode window + signal type for dedup & learning."""
    window = "|".join(mnemonics[:12])
    raw = f"{signal_type}:{window}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def score_finding(finding: dict[str, Any], rules: dict[str, Any] | None = None) -> tuple[float, list[str]]:
    """Compute self-improving priority score and explanation tags for a finding."""
    if rules is None:
        rules = load_rules()

    sym = str(finding.get("symbol", ""))
    sym_l = sym.lower()
    signals = finding.get("signals", [])
    motifs = set(finding.get("motifs", []))
    sig_weights = rules.get("signal_weights", {})

    score = 0.0
    reasons: list[str] = []

    for sig in signals:
        w = float(sig_weights.get(sig, 15.0))
        score += w
        reasons.append(f"+{w:.0f}:{sig}")

    # Apply crypto priority boosts
    matched_crypto = False
    for entry in rules.get("crypto_priority_patterns", []):
        if re.search(entry["pattern"], sym_l):
            b = float(entry["boost"])
            score += b
            reasons.append(f"+{b:.0f}:sym:{entry['tag']}")
            matched_crypto = True

    # Apply low-priority plumbing penalty unless it is explicitly CT-named or Z3 confirmed
    if "z3_confirmed_leak" not in signals and "ct_named_inbody_branch" not in signals:
        for entry in rules.get("low_priority_symbol_patterns", []):
            if re.search(entry["pattern"], sym_l):
                p = float(entry["penalty"])
                score += p
                reasons.append(f"{p:.0f}:sym:{entry['tag']}")

    # Learned true-positive motif boosts
    for entry in rules.get("learned_boost_motifs", []):
        if entry["motif"] in motifs:
            b = float(entry["boost"])
            score += b
            reasons.append(f"+{b:.0f}:motif:{entry['motif']}")

    # Learned false-positive downweights (never suppress Z3-confirmed leaks)
    if "z3_confirmed_leak" not in signals:
        for entry in rules.get("learned_fp_signatures", []):
            if entry["motif"] in motifs or entry.get("fingerprint") == finding.get("asm_fingerprint"):
                p = float(entry["penalty"])
                score += p
                reasons.append(f"{p:.0f}:fp:{entry['motif']}")

    # Z3 formal proof of constant-time safety clears static-only suspicions
    if finding.get("z3_status") == "proved_relational_ct_2safety":
        score -= 90.0
        reasons.append("-90:z3_proved_ct")

    if not matched_crypto and "z3_confirmed_leak" not in signals and "opt_branch_regression" not in signals:
        score -= 10.0
        reasons.append("-10:generic_symbol")

    return round(score, 2), reasons


def record_verdict(
    *,
    target: str,
    symbol: str,
    opt_level: str,
    signals: list[str],
    motifs: list[str],
    asm_fingerprint: str,
    verdict: str,
    source_loc: str = "",
    notes: str = "",
    canary_snippet: str = "",
) -> dict[str, Any]:
    """Append a human or automated triage verdict to the self-improving ledger."""
    valid = {"true_positive", "compiler_regression", "false_positive", "needs_review"}
    if verdict not in valid:
        raise ValueError(f"verdict must be one of {sorted(valid)}, got {verdict!r}")
    ensure_knowledge_files()
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": target,
        "symbol": symbol,
        "opt_level": opt_level,
        "signals": list(signals),
        "motifs": list(motifs),
        "asm_fingerprint": asm_fingerprint,
        "verdict": verdict,
        "source_loc": source_loc,
        "notes": notes,
        "canary_snippet": canary_snippet,
    }
    with HISTORY_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def load_history() -> list[dict[str, Any]]:
    ensure_knowledge_files()
    out: list[dict[str, Any]] = []
    for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def evolve_rules() -> dict[str, Any]:
    """Recompute weights, mine TP/FP motifs, and register canaries from triage history."""
    rules = load_rules()
    history = load_history()
    if not history:
        return {"evolved": False, "reason": "no_triage_history", "rules_version": rules["version"]}

    sig_tp: Counter[str] = Counter()
    sig_fp: Counter[str] = Counter()
    motif_tp: Counter[str] = Counter()
    motif_fp: Counter[str] = Counter()
    fp_fingerprints: dict[str, dict[str, Any]] = {}
    new_canaries: list[dict[str, Any]] = []

    existing_canary_keys = {
        (c.get("target"), c.get("symbol"), c.get("asm_fingerprint"))
        for c in rules.get("regression_canaries", [])
    }

    for rec in history:
        v = rec.get("verdict")
        is_tp = v in {"true_positive", "compiler_regression"}
        is_fp = v == "false_positive"
        if not (is_tp or is_fp):
            continue
        for s in rec.get("signals", []):
            if is_tp:
                sig_tp[s] += 1
            else:
                sig_fp[s] += 1
        for m in rec.get("motifs", []):
            if is_tp:
                motif_tp[m] += 1
            else:
                motif_fp[m] += 1
        if is_fp and rec.get("asm_fingerprint"):
            fp_fingerprints[rec["asm_fingerprint"]] = {
                "symbol": rec.get("symbol", ""),
                "notes": rec.get("notes", ""),
                "motif": (rec.get("motifs") or ["fp_exact"])[0],
            }
        if is_tp:
            ckey = (rec.get("target"), rec.get("symbol"), rec.get("asm_fingerprint"))
            if ckey not in existing_canary_keys:
                existing_canary_keys.add(ckey)
                new_canaries.append({
                    "target": rec.get("target"),
                    "symbol": rec.get("symbol"),
                    "opt_level": rec.get("opt_level"),
                    "signals": rec.get("signals", []),
                    "motifs": rec.get("motifs", []),
                    "asm_fingerprint": rec.get("asm_fingerprint"),
                    "source_loc": rec.get("source_loc", ""),
                    "notes": rec.get("notes", ""),
                    "canary_snippet": rec.get("canary_snippet", ""),
                })

    # 1. Calibrate signal weights via Laplace-smoothed precision multiplier around base defaults
    base_weights = DEFAULT_RULES["signal_weights"]
    updated_weights = dict(rules.get("signal_weights", base_weights))
    for sig, base_w in base_weights.items():
        tp = sig_tp[sig]
        fp = sig_fp[sig]
        if tp + fp >= 2:
            # Laplace prior: (tp + 2) / (tp + fp + 3) in (0, 1); center around 0.67
            prec = (tp + 2.0) / (tp + fp + 3.0)
            mult = max(0.45, min(1.55, prec / 0.67))
            updated_weights[sig] = round(base_w * mult, 1)
    rules["signal_weights"] = updated_weights

    # 2. Promote high-precision motifs into learned_boost_motifs
    boost_by_motif = {e["motif"]: e for e in rules.get("learned_boost_motifs", [])}
    for m, tp_c in motif_tp.items():
        fp_c = motif_fp[m]
        if tp_c >= 1 and tp_c > fp_c:
            boost_val = min(45.0, round(15.0 + 5.0 * tp_c - 4.0 * fp_c, 1))
            boost_by_motif[m] = {
                "id": f"learned_tp_{m}",
                "motif": m,
                "boost": boost_val,
                "reason": f"Learned from {tp_c} TP vs {fp_c} FP in triage history",
                "tp_count": tp_c,
            }
    rules["learned_boost_motifs"] = list(boost_by_motif.values())

    # 3. Record recurring false-positive motifs & exact fingerprints
    fp_by_key = {
        (e.get("motif"), e.get("fingerprint")): e
        for e in rules.get("learned_fp_signatures", [])
    }
    for m, fp_c in motif_fp.items():
        tp_c = motif_tp[m]
        if fp_c >= 2 and tp_c == 0:
            fp_by_key[(m, None)] = {
                "id": f"learned_fp_{m}",
                "motif": m,
                "fingerprint": None,
                "penalty": -min(35.0, round(10.0 + 4.0 * fp_c, 1)),
                "reason": f"Pure false-positive motif across {fp_c} triaged findings",
                "fp_count": fp_c,
            }
    for fp_hash, meta in fp_fingerprints.items():
        fp_by_key[(meta["motif"], fp_hash)] = {
            "id": f"fp_exact_{fp_hash}",
            "motif": meta["motif"],
            "fingerprint": fp_hash,
            "penalty": -30.0,
            "reason": meta["notes"] or f"Confirmed FP on {meta['symbol']}",
            "fp_count": 1,
        }
    rules["learned_fp_signatures"] = list(fp_by_key.values())

    # 4. Append new regression canaries
    rules.setdefault("regression_canaries", []).extend(new_canaries)
    rules["version"] = int(rules.get("version", 1)) + 1
    rules["evolution_count"] = int(rules.get("evolution_count", 0)) + 1
    save_rules(rules)

    return {
        "evolved": True,
        "rules_version": rules["version"],
        "history_entries": len(history),
        "signal_weights": rules["signal_weights"],
        "learned_boost_motifs": len(rules["learned_boost_motifs"]),
        "learned_fp_signatures": len(rules["learned_fp_signatures"]),
        "new_canaries_added": len(new_canaries),
    }
