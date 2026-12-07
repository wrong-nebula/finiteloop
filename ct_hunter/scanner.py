"""Multi-signal ARM64 Constant-Time Binary Scanner & Z3 Verifier (`ct_hunter/scanner.py`).

Scans Mach-O and Linux AArch64 ELF64 `.o` object files across optimization levels
(`-O1`, `-O2`, `-O3`, `-Os`) for:
  1. `csel -> ldr*` secret-address loads (adjacent & interleaved up to gap 8),
  2. Differential optimization regressions (`-O1/-O2` branchless -> `-O3/-Os` branched or `csel->ldr`),
  3. Constant-time-named functions containing in-body conditional branches,
  4. Secret-indexed table lookups (`ldr* [xBase, xIdx, ...]`),
  5. Variable-latency hardware division (`udiv` / `sdiv`) in crypto symbols,
  6. Formal Z3 2-safety relational CT verification (`verifier.relational_ct`) with
     concrete `(L, R)` counterexample witnesses,
  7. DWARF `-g` source-file & line-number attribution via `objdump -d -l`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.csel_load_repair import detect_csel_load_sites
from anc_opt.elf_rewriter import parse_elf_obj
from anc_opt.macho_rewriter import parse_macho_obj
from ct_hunter.knowledge import compute_asm_fingerprint, load_rules, score_finding
from verifier.mem_lifter import disassemble_with_addrs
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3

COND_BRANCH_PREFIXES = ("b.", "cbz", "cbnz", "tbz", "tbnz")
VAR_DIV_MNEMS = frozenset({"udiv", "sdiv"})
INDEXED_LOAD_RE = re.compile(
    r"^(ldr[bh]?|ldrs[bhw])\s+\S+,\s*\[([xw]\d+),\s*([xw]\d+)(?:,\s*(?:lsl|uxtw|sxtw|sxtx)\s*#\d+)?\]",
    re.IGNORECASE,
)
CT_NAMED_RE = re.compile(
    r"(cmov|cswap|cond_?copy|cond_?swap|cond_?neg|cond_?sub|cond_?add|ct_|const_?time|constant_?compare|ct_?eq|ct_?select|ct_?mask|ct_?lookup|unpad|verify_?16|verify_?32|verify_?64|verify_?tag|tag_?verify|poly1305_?verify)",
    re.IGNORECASE,
)
CRYPTO_SYMBOL_RE = re.compile(
    r"(aes|gcm|ccm|chacha|poly|hmac|hkdf|sha|blake|keccak|ecc|ecdsa|ed25519|ed448|curve25519|curve448|secp|rsa|dh_|dsa_|mlkem|kyber|dilithium|mldsa|falcon|sphincs|slh|lms|xmss|fe_|ge_|mp_|sp_|fp_|bn_|cmov|cswap|cond_|ct_|const|verify|compare|sign|decrypt|decaps|unpad|blind|scalar|frost|monero|clsag|bulletproof|edwards|ristretto|subtle|zeroize)",
    re.IGNORECASE,
)


def _find_working_objdump() -> str:
    for cand in (
        os.environ.get("OBJDUMP", ""),
        "/Library/Developer/CommandLineTools/usr/bin/objdump",
        "/usr/bin/objdump",
        "llvm-objdump",
        "objdump",
    ):
        if cand and Path(cand).exists():
            return cand
    return "objdump"


def parse_any_obj(obj_path: Path, max_func_bytes: int = 65536) -> list[dict[str, Any]]:
    """Parse Mach-O or ELF64 `.o` into normalized symbol records."""
    data = obj_path.read_bytes()
    out: list[dict[str, Any]] = []
    if data[:4] == b"\x7fELF":
        for s in parse_elf_obj(obj_path):
            if 4 <= len(s.raw) <= max_func_bytes:
                out.append({
                    "name": s.name,
                    "raw": s.raw,
                    "size": len(s.raw),
                    "has_relocs": getattr(s, "has_relocs", False),
                    "obj_path": str(obj_path),
                    "fmt": "elf64",
                })
    else:
        for s in parse_macho_obj(obj_path):
            if 4 <= len(s.raw) <= max_func_bytes:
                out.append({
                    "name": s.name,
                    "raw": s.raw,
                    "size": len(s.raw),
                    "has_relocs": s.has_relocs,
                    "obj_path": str(obj_path),
                    "fmt": "macho",
                })
    return out


def _is_prologue_null_guard(dis: list[tuple[int, str]], idx: int) -> bool:
    """Heuristic: cbz/cbnz in the first 4 instructions checking x0..x3 and branching to exit."""
    if idx > 3:
        return False
    _, insn = dis[idx]
    low = insn.lower().strip()
    if not (low.startswith("cbz ") or low.startswith("cbnz ")):
        return False
    parts = low.split()
    if len(parts) < 2:
        return False
    reg = parts[1].rstrip(",")
    # Checking pointer register x0..x3 at entry is overwhelmingly a NULL/length guard
    return reg in {"x0", "x1", "x2", "x3", "w0", "w1", "w2", "w3"}


def _is_loop_backedge(dis: list[tuple[int, str]], idx: int, base_addr: int = 0) -> bool:
    """Detect whether a conditional branch jumps backward (likely loop latch)."""
    pc, insn = dis[idx]
    m = re.search(r"0x([0-9a-fA-F]+)\s*$", insn)
    if not m:
        return False
    target = int(m.group(1), 16)
    return target <= (pc + base_addr)


_OBJDUMP_SYM_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
_OBJDUMP_INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8})\s+(.+?)\s*$")


def _clean_insn(insn: str) -> str:
    # Strip trailing objdump comments (`; ...`) and branch target annotations (`<sym+0x...>`)
    insn = re.sub(r"\s*;.*$", "", insn)
    insn = re.sub(r"\s+<[^>]+>", "", insn)
    insn = re.sub(r"\s+", " ", insn.replace("\t", " ")).strip()
    return insn


def batch_disassemble_obj(obj_path: Path, max_func_bytes: int = 65536) -> list[dict[str, Any]]:
    """Disassemble ALL symbols in a Mach-O or ELF64 `.o` file in a SINGLE `objdump -d` call."""
    objdump = _find_working_objdump()
    proc = subprocess.run(
        [objdump, "-d", str(obj_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return []

    out: list[dict[str, Any]] = []
    cur_name: str | None = None
    cur_base: int = 0
    cur_dis: list[tuple[int, str]] = []
    cur_words: bytearray = bytearray()

    def _flush() -> None:
        if cur_name and cur_dis and 4 <= len(cur_words) <= max_func_bytes:
            # Skip compiler local label fragments like ltmp0
            if not cur_name.startswith("ltmp") and not cur_name.startswith(".L"):
                out.append({
                    "name": cur_name,
                    "dis": cur_dis,
                    "base_addr": cur_base,
                    "raw": bytes(cur_words),
                    "size": len(cur_words),
                    "has_relocs": False,
                    "obj_path": str(obj_path),
                    "fmt": "objdump",
                })

    for line in proc.stdout.splitlines():
        m_sym = _OBJDUMP_SYM_RE.match(line)
        if m_sym:
            _flush()
            cur_base = int(m_sym.group(1), 16)
            cur_name = m_sym.group(2)
            cur_dis = []
            cur_words = bytearray()
            continue
        if cur_name is None:
            continue
        m_in = _OBJDUMP_INSN_RE.match(line)
        if m_in:
            addr = int(m_in.group(1), 16) - cur_base
            word = int(m_in.group(2), 16)
            insn = _clean_insn(m_in.group(3))
            cur_dis.append((addr, insn))
            cur_words.extend(word.to_bytes(4, "little"))

    _flush()
    return out


def _is_stack_canary_branch(dis: list[tuple[int, str]], idx: int) -> bool:
    """Detect epilogue stack-protector check (`b.ne <__stack_chk_fail>` near function end)."""
    if idx < len(dis) - 8:
        return False
    _, insn = dis[idx]
    if not insn.lower().startswith("b.ne "):
        return False
    # Typical Apple ARM64 epilogue: b.ne +X; ldp...; ret; bl __stack_chk_fail
    tail = [d.lower() for _, d in dis[idx + 1 :]]
    return any(t == "ret" for t in tail) and tail[-1].startswith("bl ")


def _is_pac_auth_trap_branch(dis: list[tuple[int, str]], idx: int) -> bool:
    """Detect Apple arm64e pointer-authentication failure trap (`tbz/tbnz xN, #0x3e, +8; brk #0xc47x`)."""
    if idx + 1 >= len(dis):
        return False
    _, insn = dis[idx]
    _, nxt = dis[idx + 1]
    low = insn.lower()
    nxt_low = nxt.lower()
    if not (low.startswith("tbz") or low.startswith("tbnz")):
        return False
    return ("#0x3e" in low or "#62" in low) and nxt_low.startswith("brk") and "#0xc47" in nxt_low


def analyze_symbol(
    sym: dict[str, Any],
    opt_level: str,
    *,
    assume_crypto: bool = False,
) -> dict[str, Any]:
    """Run all static ARM64 CT detectors on a single compiled symbol."""
    name = sym["name"]
    raw = sym["raw"]
    has_pre_dis = "dis" in sym
    dis = sym["dis"] if has_pre_dis else disassemble_with_addrs(raw)
    dis_base = sym.get("base_addr", 0) if has_pre_dis else 0
    mnems = [insn.split(None, 1)[0].lower() for _, insn in dis]

    # 1. csel -> ldr* detection (adjacent & interleaved up to gap 8)
    csel_sites = detect_csel_load_sites(dis, max_gap=8)

    # 2. Conditional branches (excluding backward loop latches for non-CT counting)
    all_cond_branches: list[dict[str, Any]] = []
    forward_cond_branches: list[dict[str, Any]] = []
    prologue_branches: list[dict[str, Any]] = []
    inbody_branches: list[dict[str, Any]] = []
    tbz_branches: list[dict[str, Any]] = []

    for idx, (pc, insn) in enumerate(dis):
        m = mnems[idx]
        if any(m.startswith(p) for p in COND_BRANCH_PREFIXES):
            if _is_pac_auth_trap_branch(dis, idx):
                continue
            back = _is_loop_backedge(dis, idx, dis_base)
            entry = {"idx": idx, "pc": hex(pc), "insn": insn, "backedge": back}
            all_cond_branches.append(entry)
            if not back and not _is_stack_canary_branch(dis, idx):
                forward_cond_branches.append(entry)
                if _is_prologue_null_guard(dis, idx):
                    prologue_branches.append(entry)
                else:
                    inbody_branches.append(entry)
            if m in {"tbz", "tbnz"}:
                tbz_branches.append(entry)

    # 3. Register-indexed loads (S-box / precomputed table lookups)
    indexed_loads: list[dict[str, Any]] = []
    for idx, (pc, insn) in enumerate(dis):
        m = INDEXED_LOAD_RE.match(insn.strip())
        if m:
            base_reg = m.group(2).lower()
            idx_reg = m.group(3).lower()
            # Ignore stack/frame-relative loads
            if base_reg not in {"sp", "x29"} and idx_reg not in {"xzr", "wzr"}:
                indexed_loads.append({"idx": idx, "pc": hex(pc), "insn": insn})

    # 4. Variable-time hardware division (udiv / sdiv)
    var_divs: list[dict[str, Any]] = []
    for idx, (pc, insn) in enumerate(dis):
        if mnems[idx] in VAR_DIV_MNEMS:
            var_divs.append({"idx": idx, "pc": hex(pc), "insn": insn})

    signals: list[str] = []
    motifs: list[str] = []
    details: dict[str, Any] = {}

    is_ct_named = bool(CT_NAMED_RE.search(name))
    is_crypto = assume_crypto or is_ct_named or bool(CRYPTO_SYMBOL_RE.search(name))

    if csel_sites:
        signals.append("csel_load")
        details["csel_sites"] = [
            {
                "csel_pc": hex(dis[s["idx"]][0]),
                "csel": dis[s["idx"]][1],
                "load_pc": hex(dis[s["load_idx"]][0]),
                "load": dis[s["load_idx"]][1],
                "gap": s["load_idx"] - s["idx"],
            }
            for s in csel_sites[:6]
        ]
        if any("q" in dis[s["load_idx"]][1].lower() for s in csel_sites):
            motifs.append("csel->ldr_q")
        else:
            motifs.append("csel->ldr_gp")

    if is_ct_named and inbody_branches:
        signals.append("ct_named_inbody_branch")
        details["ct_inbody_branches"] = inbody_branches[:6]
        if tbz_branches:
            motifs.append("ct_named_tbz")
        else:
            motifs.append("ct_named_bcond")
    elif is_ct_named and prologue_branches and not inbody_branches:
        signals.append("ct_named_prologue_branch")
        details["ct_prologue_branches"] = prologue_branches[:4]
        motifs.append("prologue_cbz_ret_err")

    if is_crypto and indexed_loads:
        # Filter out trivial linear stride loops where index is just incremented by 1?
        # Keep as signal with count so triage + Z3 can confirm S-box vs linear array walk
        signals.append("secret_table_load")
        details["indexed_loads"] = indexed_loads[:8]
        details["indexed_load_count"] = len(indexed_loads)
        if any(x["insn"].lower().startswith("ldrb") for x in indexed_loads):
            motifs.append("indexed_ldrb_table")
        else:
            motifs.append("indexed_ldr_table")

    if is_crypto and var_divs:
        signals.append("var_time_div")
        details["var_divs"] = var_divs[:6]
        motifs.append("crypto_udiv_sdiv")

    # Opcode window around first interesting site for fingerprinting
    anchor = 0
    if csel_sites:
        anchor = max(0, csel_sites[0]["idx"] - 2)
    elif inbody_branches:
        anchor = max(0, inbody_branches[0]["idx"] - 2)
    elif var_divs:
        anchor = max(0, var_divs[0]["idx"] - 2)
    elif indexed_loads:
        anchor = max(0, indexed_loads[0]["idx"] - 2)

    fp = compute_asm_fingerprint(mnems[anchor : anchor + 12], signals[0] if signals else "clean")

    rec: dict[str, Any] = {
        "symbol": name,
        "opt_level": opt_level,
        "obj_path": sym["obj_path"],
        "size": sym["size"],
        "insn_count": len(dis),
        "has_relocs": sym["has_relocs"],
        "is_ct_named": is_ct_named,
        "is_crypto": is_crypto,
        "cond_branch_count": len(all_cond_branches),
        "forward_branch_count": len(forward_cond_branches),
        "inbody_branch_count": len(inbody_branches),
        "tbz_count": len(tbz_branches),
        "csel_load_count": len(csel_sites),
        "indexed_load_count": len(indexed_loads),
        "var_div_count": len(var_divs),
        "signals": signals,
        "motifs": motifs,
        "details": details,
        "asm_fingerprint": fp,
        "raw_hex": raw.hex() if len(raw) <= 2048 else "",
        "sample_disasm": [f"{hex(pc)}: {insn}" for pc, insn in dis[anchor : anchor + 16]],
    }
    if sym.get("address"):
        rec["address"] = sym["address"]
    if sym.get("image"):
        rec["image"] = sym["image"]
    if sym.get("binary_id"):
        rec["binary_id"] = sym["binary_id"]
    return rec


def detect_opt_regressions(per_opt_results: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Compare the same symbol across optimization levels (-O1/-O2/-O3/-Os).

    Returns differential compiler-regression findings where higher opt levels
    introduce branches or `csel -> ldr` that were absent at lower opt levels.
    """
    all_syms: set[str] = set()
    for sym_map in per_opt_results.values():
        all_syms |= set(sym_map.keys())

    regressions: list[dict[str, Any]] = []
    opt_order = [o for o in ("-O1", "-O2", "-O3", "-Os") if o in per_opt_results]
    if len(opt_order) < 2:
        return regressions

    for sym in sorted(all_syms):
        present = {o: per_opt_results[o][sym] for o in opt_order if sym in per_opt_results[o]}
        # Ignore tiny tail-call thunks (< 16 bytes) so stub folding isn't misread as branchless baseline
        real_present = {o: r for o, r in present.items() if r["size"] >= 16}
        if len(real_present) < 2:
            continue

        rank = {"-O1": 1, "-O2": 2, "-O3": 3, "-Os": 3}

        for opt, rec in real_present.items():
            lower_opts = {o: r for o, r in real_present.items() if rank.get(o, 0) < rank.get(opt, 0)}
            if not lower_opts:
                continue
            min_lower_inbody = min(r["inbody_branch_count"] for r in lower_opts.values())
            min_lower_csel = min(r["csel_load_count"] for r in lower_opts.values())
            min_lower_tbz = min(r["tbz_count"] for r in lower_opts.values())

            added_signals: list[str] = []
            added_motifs: list[str] = []
            diff_notes: list[str] = []

            # Upward regression only: lower opt had 0 in-body branches -> higher opt introduced branches
            if min_lower_inbody == 0 and rec["inbody_branch_count"] > 0:
                clean_opts = [o for o, r in lower_opts.items() if r["inbody_branch_count"] == 0]
                added_signals.append("opt_branch_regression")
                if rec["tbz_count"] > 0:
                    added_motifs.append("o2_branchless->o3_tbz")
                else:
                    added_motifs.append("branchless->branched_opt_diff")
                diff_notes.append(
                    f"0 in-body branches at {clean_opts} -> {rec['inbody_branch_count']} at {opt} (tbz={rec['tbz_count']})"
                )

            # Upward tbz/tbnz introduction at -O3/-Os in a crypto symbol
            elif rec["is_crypto"] and min_lower_tbz == 0 and rec["tbz_count"] > 0 and opt in ("-O3", "-Os"):
                clean_opts = [o for o, r in lower_opts.items() if r["tbz_count"] == 0]
                added_signals.append("opt_branch_regression")
                added_motifs.append("new_tbz_at_high_opt")
                diff_notes.append(f"0 tbz/tbnz at {clean_opts} -> {rec['tbz_count']} at {opt}")

            # Upward csel -> ldr introduction at higher opt level
            if min_lower_csel == 0 and rec["csel_load_count"] > 0:
                clean_opts = [o for o, r in lower_opts.items() if r["csel_load_count"] == 0]
                added_signals.append("opt_csel_load_regression")
                added_motifs.append("clean->csel_load_opt_diff")
                diff_notes.append(f"0 csel->ldr at {clean_opts} -> {rec['csel_load_count']} at {opt}")

            if added_signals:
                merged = dict(rec)
                merged["signals"] = list(dict.fromkeys(rec["signals"] + added_signals))
                merged["motifs"] = list(dict.fromkeys(rec["motifs"] + added_motifs))
                merged["opt_diff"] = {
                    "summary": "; ".join(diff_notes),
                    "by_opt": {
                        o: {
                            "size": r["size"],
                            "inbody_branches": r["inbody_branch_count"],
                            "tbz": r["tbz_count"],
                            "csel_load": r["csel_load_count"],
                        }
                        for o, r in real_present.items()
                    },
                }
                regressions.append(merged)

    return regressions


def map_source_lines(obj_path: str, symbol: str) -> list[str]:
    """Use `objdump -d -l` on a `-g` object file to extract unique source file:line refs for `symbol`."""
    objdump = _find_working_objdump()
    try:
        proc = subprocess.run(
            [objdump, "-d", "-l", f"--disassemble-symbols={symbol}", obj_path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            # macOS objdump sometimes needs --disassemble=symbol or full dump slice
            proc = subprocess.run(
                [objdump, "-d", "-l", obj_path],
                capture_output=True,
                text=True,
                timeout=15,
            )
            lines = proc.stdout.splitlines()
            in_sym = False
            locs: list[str] = []
            for ln in lines:
                if f"<{symbol}>:" in ln:
                    in_sym = True
                    continue
                if in_sym:
                    if re.match(r"^[0-9a-fA-F]+\s+<[^>]+>:", ln):
                        break
                    if ln.startswith("; ") and ":" in ln:
                        loc = ln[2:].strip()
                        if loc not in locs:
                            locs.append(loc)
            return locs[:8]
        locs = []
        for ln in proc.stdout.splitlines():
            if ln.startswith("; ") and ":" in ln:
                loc = ln[2:].strip()
                if loc not in locs:
                    locs.append(loc)
        return locs[:8]
    except Exception:
        return []


def verify_finding_with_z3(
    finding: dict[str, Any],
    *,
    timeout_ms: int = 4000,
    max_bytes: int = 1024,
) -> dict[str, Any]:
    """Run Z3 2-safety relational CT proof on a leaf/bounded-CFG candidate."""
    raw_hex = finding.get("raw_hex", "")
    if not raw_hex:
        return {"z3_status": "skipped_large"}
    raw = bytes.fromhex(raw_hex)
    if len(raw) > max_bytes:
        return {"z3_status": "skipped_large"}
    if finding.get("has_relocs"):
        # Still try if no bl/adrp call relocations block lifting; relational_ct handles unsupported cleanly
        pass

    # Try abi_secret_all_args first for CT-named functions (where x2/x3 flag is secret!)
    # and abi_secret_mem for general pointer-taking functions
    preset = "abi_secret_all_args" if finding.get("is_ct_named") else "abi_secret_mem"
    try:
        res = prove_cfg_relational_ct_z3(
            raw,
            policy=CTPolicy.from_preset(preset),
            timeout_ms=timeout_ms,
        )
        status = res.get("status", "unknown")
        out: dict[str, Any] = {
            "z3_status": status,
            "z3_policy": preset,
            "z3_checks": res.get("checks_total", 0),
        }
        if status.startswith("ct_leak_found"):
            out["z3_witness"] = res.get("witness") or res.get("leaks", [])[:2]
        elif status == "proved_relational_ct_2safety" and preset == "abi_secret_mem":
            # Also check if secret scalar args (x2..x7) leak
            res2 = prove_cfg_relational_ct_z3(
                raw,
                policy=CTPolicy.from_preset("abi_secret_all_args"),
                timeout_ms=timeout_ms,
            )
            if str(res2.get("status", "")).startswith("ct_leak_found"):
                out["z3_status"] = res2["status"]
                out["z3_policy"] = "abi_secret_all_args"
                out["z3_witness"] = res2.get("witness") or res2.get("leaks", [])[:2]
        return out
    except Exception as exc:
        return {"z3_status": f"error:{type(exc).__name__}", "z3_error": str(exc)[:200]}


def scan_object_matrix(
    opt_to_objs: dict[str, list[Path]],
    *,
    run_z3_top_k: int = 20,
    z3_timeout_ms: int = 3500,
    map_sources_top_k: int = 30,
    zword_top_k: int = 0,
    zword_bin: str | None = None,
    zword_store: Path | str | None = None,
    zword_max_lines: int = 80,
    zword_timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Scan a full `{opt_level: [obj_paths]}` matrix and return ranked, self-improving findings."""
    rules = load_rules()
    per_opt: dict[str, dict[str, dict[str, Any]]] = {}
    total_symbols = 0

    for opt, obj_paths in opt_to_objs.items():
        sym_map: dict[str, dict[str, Any]] = {}
        for obj_p in obj_paths:
            for sym in batch_disassemble_obj(obj_p):
                total_symbols += 1
                rec = analyze_symbol(sym, opt)
                # Keep first or unique key if duplicate static symbol name across TUs
                key = f"{obj_p.stem}::{sym['name']}" if sym["name"] in sym_map else sym["name"]
                sym_map[key] = rec
        per_opt[opt] = sym_map

    # 1. Collect differential optimization regressions
    regressions = detect_opt_regressions(per_opt)
    reg_keys = {(r["symbol"], r["opt_level"]) for r in regressions}

    # 2. Collect single-opt findings not already in regressions
    all_findings: list[dict[str, Any]] = list(regressions)
    for opt, sym_map in per_opt.items():
        for rec in sym_map.values():
            if rec["signals"] and (rec["symbol"], opt) not in reg_keys:
                all_findings.append(rec)

    # 3. Initial score with self-improving knowledge base
    for f in all_findings:
        sc, reasons = score_finding(f, rules)
        f["score"] = sc
        f["score_reasons"] = reasons

    all_findings.sort(key=lambda x: (-x["score"], x["symbol"], x["opt_level"]))

    # 4. Run formal Z3 2-safety check on top-K eligible candidates
    z3_ran = 0
    for f in all_findings:
        if z3_ran >= run_z3_top_k:
            break
        if f.get("raw_hex") and f["size"] <= 1024:
            z3_info = verify_finding_with_z3(f, timeout_ms=z3_timeout_ms)
            f.update(z3_info)
            if str(z3_info.get("z3_status", "")).startswith("ct_leak_found"):
                if "z3_confirmed_leak" not in f["signals"]:
                    f["signals"].append("z3_confirmed_leak")
            sc, reasons = score_finding(f, rules)
            f["score"] = sc
            f["score_reasons"] = reasons
            z3_ran += 1

    # Re-sort after Z3 formal confirmations/refutations
    all_findings.sort(key=lambda x: (-x["score"], x["symbol"], x["opt_level"]))

    # 5. Map DWARF source lines for top-K findings
    for f in all_findings[:map_sources_top_k]:
        f["source_locs"] = map_source_lines(f["obj_path"], f["symbol"])

    # 6. Optional non-TCB Zword decompilation & caller/callee context for top-K findings
    zword_summary: dict[str, Any] | None = None
    if zword_top_k > 0:
        from ct_hunter.zword_bridge import enrich_findings

        zword_summary = enrich_findings(
            all_findings,
            top_k=zword_top_k,
            zword_bin=zword_bin,
            store_dir=zword_store,
            max_lines=zword_max_lines,
            timeout_s=zword_timeout_s,
        )

    # Drop bulky raw_hex from output JSON
    for f in all_findings:
        f.pop("raw_hex", None)

    report: dict[str, Any] = {
        "rules_version": rules.get("version", 1),
        "opt_levels": sorted(opt_to_objs.keys()),
        "objects_scanned": sum(len(v) for v in opt_to_objs.values()),
        "symbols_scanned": total_symbols,
        "opt_regressions_found": len(regressions),
        "total_flagged": len(all_findings),
        "z3_verified_count": z3_ran,
        "findings": all_findings,
    }
    if zword_summary is not None:
        report["zword"] = zword_summary
    return report


def scan_binary(
    binary_path: Path | str,
    *,
    image: str | None = None,
    symbol_filter: str | None = None,
    assume_crypto: bool = False,
    max_functions: int = 4000,
    max_func_bytes: int = 65536,
    run_z3_top_k: int = 20,
    z3_timeout_ms: int = 3500,
    zword_top_k: int = 10,
    zword_bin: str | None = None,
    zword_store: Path | str | None = None,
    zword_max_lines: int = 80,
    zword_timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Scan a linked/stripped ARM64 binary or Apple `dyld_shared_cache` image for CT leaks.

    Uses Zword outside the TCB for function discovery and optional decompiled C / caller
    triage context; all CT pattern detection and formal 2-safety proofs run inside
    FiniteLoop's Capstone + Z3 pipeline.
    """
    from ct_hunter.zword_bridge import ZwordSession, enrich_findings

    rules = load_rules()
    src = Path(binary_path)

    with ZwordSession(
        zword_bin=zword_bin,
        store_dir=zword_store,
        timeout_s=zword_timeout_s,
    ) as session:
        if not session.available:
            return {
                "status": "zword_unavailable",
                "rules_version": rules.get("version", 1),
                "binary_path": str(src),
                "image": image,
                "symbols_scanned": 0,
                "total_flagged": 0,
                "z3_verified_count": 0,
                "findings": [],
                "message": "scan-binary requires the optional `zword` CLI binary on PATH or via --zword-bin",
            }

        disc = session.discover_binary_functions(
            src,
            image=image,
            symbol_filter=symbol_filter,
            max_functions=max_functions,
            max_func_bytes=max_func_bytes,
        )
        if disc.get("status") != "complete":
            return {
                "status": str(disc.get("status", "error")),
                "rules_version": rules.get("version", 1),
                "binary_path": str(src),
                "image": image,
                "mode": disc.get("mode"),
                "message": disc.get("message", "function discovery failed"),
                "symbols_scanned": 0,
                "total_flagged": 0,
                "z3_verified_count": 0,
                "findings": [],
            }

        funcs = disc.get("functions") or []
        all_findings: list[dict[str, Any]] = []
        for sym in funcs:
            rec = analyze_symbol(sym, "binary", assume_crypto=assume_crypto)
            if rec["signals"]:
                sc, reasons = score_finding(rec, rules)
                rec["score"] = sc
                rec["score_reasons"] = reasons
                all_findings.append(rec)

        all_findings.sort(key=lambda x: (-x["score"], x["symbol"]))

        # Run formal Z3 2-safety verification on top-K eligible candidates
        z3_ran = 0
        for f in all_findings:
            if z3_ran >= run_z3_top_k:
                break
            if f.get("raw_hex") and f["size"] <= 1024:
                z3_info = verify_finding_with_z3(f, timeout_ms=z3_timeout_ms)
                f.update(z3_info)
                if str(z3_info.get("z3_status", "")).startswith("ct_leak_found"):
                    if "z3_confirmed_leak" not in f["signals"]:
                        f["signals"].append("z3_confirmed_leak")
                sc, reasons = score_finding(f, rules)
                f["score"] = sc
                f["score_reasons"] = reasons
                z3_ran += 1

        all_findings.sort(key=lambda x: (-x["score"], x["symbol"]))

        zword_summary: dict[str, Any] | None = None
        if zword_top_k > 0:
            zword_summary = enrich_findings(
                all_findings,
                top_k=zword_top_k,
                max_lines=zword_max_lines,
                timeout_s=zword_timeout_s,
                session=session,
            )

    for f in all_findings:
        f.pop("raw_hex", None)

    report: dict[str, Any] = {
        "status": "ok",
        "rules_version": rules.get("version", 1),
        "binary_path": str(src),
        "mode": disc.get("mode"),
        "architecture": disc.get("architecture"),
        "image": disc.get("install_name") or image,
        "image_index": disc.get("image_index"),
        "binary_id": disc.get("binary_id"),
        "total_discovered": disc.get("total_discovered", len(funcs)),
        "symbols_scanned": len(funcs),
        "total_flagged": len(all_findings),
        "z3_verified_count": z3_ran,
        "findings": all_findings,
    }
    if zword_summary is not None:
        report["zword"] = zword_summary
    return report


def diff_binaries(
    old_path: Path | str,
    new_path: Path | str,
    *,
    symbol_filter: str | None = None,
    assume_crypto: bool = False,
    include_added: bool = True,
    no_names: bool = False,
    max_pairs: int = 256,
    max_func_bytes: int = 65536,
    run_z3_top_k: int = 20,
    z3_timeout_ms: int = 3500,
    zword_top_k: int = 10,
    zword_bin: str | None = None,
    zword_store: Path | str | None = None,
    zword_max_lines: int = 80,
    zword_timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Compare two linked/stripped ARM64 builds and flag newly introduced CT regressions.

    Uses `zword diff` outside the TCB to identify changed/added functions and optional
    pair-diff/pseudocode triage context; all CT regression checks and formal 2-safety
    proofs run inside FiniteLoop's Capstone + Z3 pipeline.
    """
    from ct_hunter.zword_bridge import ZwordSession, enrich_findings

    rules = load_rules()
    old_p = Path(old_path)
    new_p = Path(new_path)
    sym_re = re.compile(symbol_filter, re.IGNORECASE) if symbol_filter else None

    with ZwordSession(
        zword_bin=zword_bin,
        store_dir=zword_store,
        timeout_s=zword_timeout_s,
    ) as session:
        if not session.available:
            return {
                "status": "zword_unavailable",
                "rules_version": rules.get("version", 1),
                "old_path": str(old_p),
                "new_path": str(new_p),
                "regressions_found": 0,
                "added_ct_found": 0,
                "total_flagged": 0,
                "z3_verified_count": 0,
                "findings": [],
                "message": "diff-binary requires the optional `zword` CLI binary on PATH or via --zword-bin",
            }

        diff_res = session.diff_binaries(
            old_p,
            new_p,
            include_added=include_added,
            no_names=no_names,
            max_rows=max_pairs,
        )
        if diff_res.get("status") not in ("complete", "partial"):
            return {
                "status": str(diff_res.get("status", "error")),
                "rules_version": rules.get("version", 1),
                "old_path": str(old_p),
                "new_path": str(new_p),
                "message": diff_res.get("message", "zword diff failed"),
                "regressions_found": 0,
                "added_ct_found": 0,
                "total_flagged": 0,
                "z3_verified_count": 0,
                "findings": [],
            }

        old_disc = session.discover_binary_functions(old_p, max_func_bytes=max_func_bytes)
        new_disc = session.discover_binary_functions(new_p, max_func_bytes=max_func_bytes)
        if old_disc.get("status") != "complete" or new_disc.get("status") != "complete":
            return {
                "status": "discovery_failed",
                "rules_version": rules.get("version", 1),
                "old_path": str(old_p),
                "new_path": str(new_p),
                "message": (
                    old_disc.get("message")
                    if old_disc.get("status") != "complete"
                    else new_disc.get("message", "new binary discovery failed")
                ),
                "regressions_found": 0,
                "added_ct_found": 0,
                "total_flagged": 0,
                "z3_verified_count": 0,
                "findings": [],
            }

        def _norm_addr(addr: Any) -> int | None:
            if isinstance(addr, int):
                return addr
            if isinstance(addr, str) and addr.strip():
                try:
                    return int(addr, 16) if addr.lower().startswith("0x") else int(addr)
                except ValueError:
                    return None
            return None

        old_by_addr = {
            _norm_addr(fn.get("address")): fn
            for fn in (old_disc.get("functions") or [])
            if _norm_addr(fn.get("address")) is not None
        }
        new_by_addr = {
            _norm_addr(fn.get("address")): fn
            for fn in (new_disc.get("functions") or [])
            if _norm_addr(fn.get("address")) is not None
        }

        regressions: list[dict[str, Any]] = []
        added_findings: list[dict[str, Any]] = []
        changed_inspected = 0

        for row in diff_res.get("changed") or []:
            old_meta = row.get("old") or {}
            new_meta = row.get("new") or {}
            old_addr = _norm_addr(old_meta.get("address"))
            new_addr = _norm_addr(new_meta.get("address"))
            old_sym = old_by_addr.get(old_addr) if old_addr is not None else None
            new_sym = new_by_addr.get(new_addr) if new_addr is not None else None
            if not old_sym or not new_sym:
                continue

            old_name = str(old_meta.get("name") or old_sym["name"])
            new_name = str(new_meta.get("name") or new_sym["name"])
            if sym_re and not (sym_re.search(old_name) or sym_re.search(new_name)):
                continue

            changed_inspected += 1
            old_rec = analyze_symbol(old_sym, "old", assume_crypto=assume_crypto)
            new_rec = analyze_symbol(new_sym, "new", assume_crypto=assume_crypto)

            added_signals: list[str] = []
            added_motifs: list[str] = []
            diff_notes: list[str] = []

            if old_rec["inbody_branch_count"] == 0 and new_rec["inbody_branch_count"] > 0:
                added_signals.append("opt_branch_regression")
                added_motifs.append("o2_branchless->o3_tbz" if new_rec["tbz_count"] > 0 else "branchless->branched_opt_diff")
                diff_notes.append(
                    f"0 in-body branches in old -> {new_rec['inbody_branch_count']} in new (tbz={new_rec['tbz_count']})"
                )
            elif new_rec["is_crypto"] and old_rec["tbz_count"] == 0 and new_rec["tbz_count"] > 0:
                added_signals.append("opt_branch_regression")
                added_motifs.append("new_tbz_at_high_opt")
                diff_notes.append(f"0 tbz/tbnz in old -> {new_rec['tbz_count']} in new")

            if new_rec["csel_load_count"] > old_rec["csel_load_count"]:
                added_signals.append("opt_csel_load_regression")
                added_motifs.append("clean->csel_load_opt_diff")
                diff_notes.append(
                    f"csel->ldr increased {old_rec['csel_load_count']} -> {new_rec['csel_load_count']}"
                )

            if new_rec["is_crypto"] and new_rec["indexed_load_count"] > old_rec["indexed_load_count"]:
                added_signals.append("diff_table_load_regression")
                diff_notes.append(
                    f"indexed table loads increased {old_rec['indexed_load_count']} -> {new_rec['indexed_load_count']}"
                )

            if new_rec["is_crypto"] and new_rec["var_div_count"] > old_rec["var_div_count"]:
                added_signals.append("diff_var_div_regression")
                diff_notes.append(
                    f"variable-time divisions increased {old_rec['var_div_count']} -> {new_rec['var_div_count']}"
                )

            if added_signals:
                merged = dict(new_rec)
                merged["diff_kind"] = "changed_regression"
                merged["signals"] = list(dict.fromkeys(new_rec["signals"] + added_signals))
                merged["motifs"] = list(dict.fromkeys(new_rec["motifs"] + added_motifs))
                merged["binary_diff"] = {
                    "old_symbol": old_name,
                    "old_address": hex(old_addr) if old_addr is not None else None,
                    "new_symbol": new_name,
                    "new_address": hex(new_addr) if new_addr is not None else None,
                    "basis": row.get("basis"),
                    "similarity": row.get("similarity"),
                    "changes": row.get("changes") or [],
                    "summary": "; ".join(diff_notes),
                    "old_metrics": {
                        "size": old_rec["size"],
                        "inbody_branches": old_rec["inbody_branch_count"],
                        "tbz": old_rec["tbz_count"],
                        "csel_load": old_rec["csel_load_count"],
                        "indexed_loads": old_rec["indexed_load_count"],
                        "var_divs": old_rec["var_div_count"],
                    },
                    "new_metrics": {
                        "size": new_rec["size"],
                        "inbody_branches": new_rec["inbody_branch_count"],
                        "tbz": new_rec["tbz_count"],
                        "csel_load": new_rec["csel_load_count"],
                        "indexed_loads": new_rec["indexed_load_count"],
                        "var_divs": new_rec["var_div_count"],
                    },
                }
                regressions.append(merged)

        if include_added:
            for row in diff_res.get("added") or []:
                new_meta = row.get("new") if isinstance(row.get("new"), dict) else row
                new_addr = _norm_addr(new_meta.get("address"))
                new_sym = new_by_addr.get(new_addr) if new_addr is not None else None
                if not new_sym:
                    continue
                new_name = str(new_meta.get("name") or new_sym["name"])
                if sym_re and not sym_re.search(new_name):
                    continue
                new_rec = analyze_symbol(new_sym, "new", assume_crypto=assume_crypto)
                if new_rec["signals"]:
                    new_rec["diff_kind"] = "added_ct_signal"
                    added_findings.append(new_rec)

        all_findings: list[dict[str, Any]] = regressions + added_findings
        for f in all_findings:
            sc, reasons = score_finding(f, rules)
            f["score"] = sc
            f["score_reasons"] = reasons
        all_findings.sort(key=lambda x: (-x["score"], x["symbol"]))

        # Formal Z3 2-safety verification on top-K eligible candidates
        z3_ran = 0
        for f in all_findings:
            if z3_ran >= run_z3_top_k:
                break
            if f.get("raw_hex") and f["size"] <= 1024:
                z3_info = verify_finding_with_z3(f, timeout_ms=z3_timeout_ms)
                f.update(z3_info)
                if str(z3_info.get("z3_status", "")).startswith("ct_leak_found"):
                    if "z3_confirmed_leak" not in f["signals"]:
                        f["signals"].append("z3_confirmed_leak")
                sc, reasons = score_finding(f, rules)
                f["score"] = sc
                f["score_reasons"] = reasons
                z3_ran += 1
        all_findings.sort(key=lambda x: (-x["score"], x["symbol"]))

        zword_summary: dict[str, Any] | None = None
        if zword_top_k > 0:
            zword_summary = enrich_findings(
                all_findings,
                top_k=zword_top_k,
                max_lines=zword_max_lines,
                timeout_s=zword_timeout_s,
                session=session,
            )
            old_bid = diff_res.get("old_binary_id")
            new_bid = diff_res.get("new_binary_id")
            if old_bid and new_bid:
                for f in all_findings[:zword_top_k]:
                    if f.get("diff_kind") == "changed_regression" and isinstance(f.get("zword"), dict):
                        ref = f.get("address") or f.get("symbol")
                        if ref:
                            f["zword"]["pair_diff"] = session.diff_pair_detail(
                                old_bid,
                                new_bid,
                                str(ref),
                                side="new",
                                no_names=no_names,
                                max_lines=zword_max_lines,
                            )

    for f in all_findings:
        f.pop("raw_hex", None)

    report: dict[str, Any] = {
        "status": "ok",
        "rules_version": rules.get("version", 1),
        "old_path": str(old_p),
        "new_path": str(new_p),
        "diff_id": diff_res.get("diff_id"),
        "diff_counts": diff_res.get("counts") or {},
        "changed_inspected": changed_inspected,
        "regressions_found": len(regressions),
        "added_ct_found": len(added_findings),
        "total_flagged": len(all_findings),
        "z3_verified_count": z3_ran,
        "findings": all_findings,
    }
    if zword_summary is not None:
        report["zword"] = zword_summary
    return report
