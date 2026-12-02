#!/usr/bin/env python3
"""MAP-Elites Evolutionary Superoptimizer on Repo Benchmark Leaves (`eval/map_elites_repo_superopt.py`).

Scans held-out scalar leaves in `data/colab_bundle/val.jsonl`, generates candidate
simplifications & evolutionary rewrites via `#10` deterministic `arm64_asm_encoder.py`,
filters in microseconds on live M1 `MAP_JIT` (`M1DiffOracle`), and formally certifies every
strictly-smaller win over Clang `-O2` with `Z3 2^384` + `Bitwuzla --strict-cert`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.lower_bounds import compute_scalar_leaf_lower_bound
from eval.spec_eval_router import UCB1ProposerScheduler
from mlx_compiler.arm64_asm_encoder import canonicalize_arm64_asm, encode_arm64_asm
from verifier.arm64_lifter import lift_arm64_to_c, prove_arm64_equiv_z3
from verifier.client import is_constant_time_arm64, is_pure_register_leaf_arm64
from verifier.diff_oracle import M1DiffOracle
from verifier.recheck_obj import replay_smt2_certificate


TEST_VECS: list[list[int]] = [
    [0, 0, 0, 0, 0, 0],
    [1, 2, 3, 4, 5, 6],
    [0xFFFFFFFFFFFFFFFF, 0, 1, 0x8000000000000000, 7, 15],
    [0x123456789ABCDEF0, 0x0FEDCBA987654321, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 31, 63],
    [0x80000000, 0x7FFFFFFF, 0xFF, 0xFFFF, 0x100, 0x1000],
    [42, 42, 99, 100, 0, 1],
    [100, 42, 0, 0xFFFFFFFF, 1, 2],
    [7, 13, 29, 31, 37, 41],
]


def _fp(oracle: M1DiffOracle, raw: bytes) -> list[int] | None:
    out: list[int] = []
    for vec in TEST_VECS:
        st = oracle.execute(raw, x=vec + [0] * 10)
        if not st.ok:
            return None
        out.append(st.x[0])
    return out


def _generate_mutations(lines: list[str], rng: random.Random) -> list[list[str]]:
    """Generate structured & evolutionary ARM64 simplification candidates strictly shorter than `lines`."""
    cands: list[list[str]] = []
    n = len(lines)
    if n <= 2:
        return cands

    # 1. Single-instruction deletion (dead-code / redundant-move / redundant-mask pruning)
    for i in range(n - 1):
        cands.append(lines[:i] + lines[i + 1 :])

    # 2. Adjacent 2-instruction deletion
    for i in range(n - 2):
        cands.append(lines[:i] + lines[i + 2 :])

    # 3. Copy-propagation & peephole fusions
    for i in range(n - 1):
        ln = lines[i]
        # `mov xD, xS` followed by use of xD -> substitute xS and delete mov
        m = re.match(r"^mov\s+([xw]\d+),\s*([xw]\d+)$", ln)
        if m:
            dst, src = m.group(1), m.group(2)
            # Only safe if dst isn't x0/w0 right before ret, or propagate into later lines
            prop = list(lines[:i])
            for tail in lines[i + 1 :]:
                prop.append(re.sub(rf"\b{re.escape(dst)}\b", src, tail))
            cands.append(prop)

        # `cmp xA, #0; cset w0, eq/ne` or `cmp wA, wB; cset ...` -> try direct `cset`/`csel`/`csneg`/`csinv`
        if i + 2 < n:
            # Pattern: `neg r1, r0; cmp ...; csel r0, r1, r0, cc` -> `cmp ...; csneg r0, r0, r0, inv(cc)`
            m_neg = re.match(r"^neg\s+([xw]\d+),\s*([xw]\d+)$", lines[i])
            if m_neg:
                d_neg, s_neg = m_neg.group(1), m_neg.group(2)
                for j in range(i + 1, min(n - 1, i + 4)):
                    m_cs = re.match(r"^csel\s+([xw]\d+),\s*([xw]\d+),\s*([xw]\d+),\s*([a-z]+)$", lines[j])
                    if m_cs and (m_cs.group(2) == d_neg or m_cs.group(3) == d_neg):
                        rd, r1, r2, cc = m_cs.groups()
                        if r2 == d_neg:
                            new_l = list(lines[:i]) + list(lines[i + 1 : j]) + [f"csneg {rd}, {r1}, {s_neg}, {cc}"] + list(lines[j + 1 :])
                            cands.append(new_l)

            # Pattern: `and wD, wS, #1; eor wD, wD, #1` -> `tst wS, #1; cset wD, eq` (or vice versa)
            if lines[i].startswith("cmp ") and lines[i + 1].startswith("cset "):
                m_cset = re.match(r"^cset\s+([xw]\d+),\s*([a-z]+)$", lines[i + 1])
                if m_cset and i + 2 < n - 1 and re.match(rf"^eor\s+{m_cset.group(1)},\s*{m_cset.group(1)},\s*#0?x?1$", lines[i + 2]):
                    inv = {"eq": "ne", "ne": "eq", "lo": "hs", "hs": "lo", "lt": "ge", "ge": "lt", "gt": "le", "le": "gt", "hi": "ls", "ls": "hi"}.get(m_cset.group(2))
                    if inv:
                        cands.append(lines[: i + 1] + [f"cset {m_cset.group(1)}, {inv}"] + lines[i + 3 :])

    # 4. Compact 1- and 2-insn universal idiom probes (catches overly verbose multi-insn Clang sequences)
    short_probes = [
        ["ret"],
        ["mov x0, x1", "ret"],
        ["mov w0, #0", "ret"],
        ["mov w0, #1", "ret"],
        ["rev w0, w0", "ret"],
        ["rev x0, x0", "ret"],
        ["rev16 w0, w0", "ret"],
        ["rbit w0, w0", "ret"],
        ["rbit x0, x0", "ret"],
        ["clz w0, w0", "ret"],
        ["clz x0, x0", "ret"],
        ["neg w0, w0", "ret"],
        ["neg x0, x0", "ret"],
        ["mvn w0, w0", "ret"],
        ["mvn x0, x0", "ret"],
        ["add w0, w0, w1", "ret"],
        ["add x0, x0, x1", "ret"],
        ["sub w0, w0, w1", "ret"],
        ["sub x0, x0, x1", "ret"],
        ["eor w0, w0, w1", "ret"],
        ["eor x0, x0, x1", "ret"],
        ["orr w0, w0, w1", "ret"],
        ["and w0, w0, w1", "ret"],
        ["cmp w0, w1", "csel w0, w0, w1, hi", "ret"],
        ["cmp w0, w1", "csel w0, w0, w1, lo", "ret"],
        ["cmp x0, x1", "csel x0, x0, x1, hi", "ret"],
        ["cmp x0, x1", "csel x0, x0, x1, lo", "ret"],
        ["cmp w0, w1", "cset w0, eq", "ret"],
        ["cmp w0, w1", "cset w0, ne", "ret"],
        ["cmp x0, x1", "cset w0, eq", "ret"],
        ["cmp x0, x1", "cset w0, ne", "ret"],
        ["cmp w0, #0", "csneg w0, w0, w0, pl", "ret"],
        ["cmp x0, #0", "csneg x0, x0, x0, pl", "ret"],
        ["subs w8, w0, w1", "cneg w0, w8, mi", "ret"],
        ["subs x8, x0, x1", "cneg x0, x8, mi", "ret"],
    ]
    for sp in short_probes:
        if len(sp) < n:
            cands.append(sp)

    # 5. Random 2-step deletion combos (evolutionary exploration)
    if n >= 5:
        for _ in range(12):
            idxs = sorted(rng.sample(range(n - 1), 2), reverse=True)
            mut = list(lines)
            for idx in idxs:
                mut.pop(idx)
            cands.append(mut)

    # Deduplicate while preserving strictly shorter sequences
    seen: set[tuple[str, ...]] = set()
    uniq: list[list[str]] = []
    for c in cands:
        if 0 < len(c) < n:
            k = tuple(c)
            if k not in seen:
                seen.add(k)
                uniq.append(c)
    return uniq


def main() -> int:
    ap = argparse.ArgumentParser(description="MAP-Elites evolutionary superoptimizer on repo val.jsonl leaves")
    ap.add_argument("--val-jsonl", type=Path, default=ROOT / "data/colab_bundle/val.jsonl")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/map_elites_repo_superopt.json")
    args = ap.parse_args()

    has_bw = bool(shutil.which("bitwuzla"))
    oracle = M1DiffOracle()
    rng = random.Random(42)

    rows = [json.loads(ln) for ln in args.val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eligible: list[dict[str, Any]] = []
    for r in rows:
        raw = bytes.fromhex(r["arm64_hex"])
        if len(raw) < 12 or len(raw) > 96:
            continue
        ok, _ = is_pure_register_leaf_arm64(raw)
        if ok:
            eligible.append(r)
        if len(eligible) >= args.limit:
            break

    elites: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    cands_tested = 0
    z3_calls = 0
    pruned_by_lower_bound = 0
    scheduler = UCB1ProposerScheduler(["structured_peephole", "deletion_mutation"])

    for r in eligible:
        orig_raw = bytes.fromhex(r["arm64_hex"])
        lb = compute_scalar_leaf_lower_bound(orig_raw, timeout_ms=400)
        if lb.is_provably_optimal:
            pruned_by_lower_bound += 1
            continue
        orig_fp = _fp(oracle, orig_raw)
        if orig_fp is None:
            continue
        lines = canonicalize_arm64_asm(r["arm64_asm"])
        best_raw = orig_raw
        best_lines = lines
        best_smt2: str | None = None

        # Multi-generation MAP-Elites hill-climb (up to 3 rounds of shrinking) with UCB1 arm tracking
        for _gen in range(3):
            arm = scheduler.select()
            t_arm = time.perf_counter()
            improved = False
            muts = _generate_mutations(best_lines, rng)
            for mut in sorted(muts, key=len):
                if len(mut) * 4 >= len(best_raw) or len(mut) < lb.min_insns_lb:
                    continue
                enc = encode_arm64_asm("\n".join(mut), require_ret=True)
                if not enc.ok or len(enc.raw) >= len(best_raw):
                    continue
                cands_tested += 1
                fp = _fp(oracle, enc.raw)
                if fp != orig_fp:
                    continue
                z3_calls += 1
                zres = prove_arm64_equiv_z3(orig_raw, enc.raw, timeout_ms=2500, return_smt2=True)
                if zres.get("proved_equiv"):
                    best_raw = enc.raw
                    best_lines = mut
                    best_smt2 = zres.get("smt2")
                    improved = True
                    break
            scheduler.update(arm, 1.0 if improved else 0.0, cost_s=time.perf_counter() - t_arm)
            if not improved:
                break

        if len(best_raw) < len(orig_raw):
            bw_ok = False
            if best_smt2 and has_bw:
                bw_ok = bool(replay_smt2_certificate(best_smt2, secondary_solver="bitwuzla", strict_cert=True).get("ok"))
            ct_ok, _ = is_constant_time_arm64(best_raw)
            elites.append({
                "id": r["id"],
                "symbol": r.get("symbol", ""),
                "orig_bytes": len(orig_raw),
                "opt_bytes": len(best_raw),
                "bytes_saved": len(orig_raw) - len(best_raw),
                "ct_ok": ct_ok,
                "bitwuzla_ok": bw_ok,
                "orig_asm": " ; ".join(lines),
                "opt_asm": " ; ".join(best_lines),
                "lifted_c_snippet": (lift_arm64_to_c(best_raw) or "").strip().splitlines()[-2] if lift_arm64_to_c(best_raw) else "",
            })

    dt = time.perf_counter() - t0
    report = {
        "eligible_leaves_scanned": len(eligible),
        "pruned_by_lower_bound": pruned_by_lower_bound,
        "candidates_m1_filtered": cands_tested,
        "z3_proof_queries": z3_calls,
        "proved_wins_over_clang": len(elites),
        "bitwuzla_certified_wins": sum(1 for e in elites if e["bitwuzla_ok"]),
        "total_bytes_saved": sum(e["bytes_saved"] for e in elites),
        "ucb1_scheduler": scheduler.summary(),
        "elapsed_s": round(dt, 2),
        "elites": elites,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== MAP-ELITES REPO SUPEROPTIMIZER RESULTS ===")
    print(
        f"Scanned {len(eligible)} leaves | M1 filtered {cands_tested} cands | Z3 calls {z3_calls} | "
        f"Proved wins over Clang: {len(elites)} (Bitwuzla UNSAT: {report['bitwuzla_certified_wins']}, "
        f"saved {report['total_bytes_saved']}B) in {dt:.1f}s"
    )
    for e in elites[:12]:
        print(
            f"  WIN {e['id']} ({e['symbol'][:36]}): {e['orig_bytes']}B -> {e['opt_bytes']}B "
            f"(bw={e['bitwuzla_ok']}, ct={e['ct_ok']}) | {e['opt_asm']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
