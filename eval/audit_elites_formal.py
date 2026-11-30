"""Formal Z3 (2^384) + Constant-Time Audit of all verified elites in `runs/map_elites_archive.json`.

Runs pure CPU (`nice -n 10`, zero GPU load) to classify every MAP-Elites solution into:
  - `identical_bytes`: exact byte match with Clang -O2
  - `proved_equiv_all_2_384`: DIFFERENT ARM64 machine code MATHEMATICALLY PROVED equivalent across all 2^384 inputs!
  - `counterexample_found`: Z3 synthesized an exact (x0..x5) input distinguishing candidate from Clang (CEGAR!)
  - `unsupported_insn` / `timeout`: contains branches or ops outside the straight-line SMT fragment

Also highlights **branchless constant-time upgrades** (where Clang emitted branches or udiv/sdiv,
and ANC synthesized a mathematically-proved constant-time replacement) and **smaller-than-Clang proved wins**.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.client import is_constant_time_arm64


def main() -> None:
    try:
        os.nice(10)
    except OSError:
        pass

    t0 = time.perf_counter()
    arch_path = ROOT / "runs" / "map_elites_archive.json"
    archive = json.loads(arch_path.read_text())
    elites = archive.get("elites_by_id", {})
    all_rows = {
        r["id"]: r
        for r in (json.loads(ln) for ln in (ROOT / "data" / "colab_bundle" / "all.jsonl").read_text().splitlines() if ln.strip())
    }

    counts = {
        "identical_bytes": 0,
        "proved_equiv_all_2_384": 0,
        "counterexample_found": 0,
        "unsupported_insn": 0,
        "timeout": 0,
    }
    proved_smaller: list[dict] = []
    ct_upgrades: list[dict] = []
    counterexamples: list[dict] = []

    for fid, elite in sorted(elites.items()):
        row = all_rows.get(fid)
        if not row:
            continue
        base_raw = bytes.fromhex(row["arm64_hex"])
        cand_raw = bytes.fromhex(elite["cand_hex"])
        base_ct, _ = is_constant_time_arm64(base_raw)
        cand_ct, _ = is_constant_time_arm64(cand_raw)

        if base_raw == cand_raw:
            counts["identical_bytes"] += 1
            continue

        res = prove_arm64_equiv_z3(base_raw, cand_raw, timeout_ms=2000)
        st = res.get("status", "unsupported_insn")
        counts[st] = counts.get(st, 0) + 1

        if st == "proved_equiv_all_2_384":
            if len(cand_raw) < len(base_raw):
                proved_smaller.append({
                    "id": fid,
                    "symbol": row.get("symbol", ""),
                    "source_kind": row.get("source_kind", ""),
                    "base_bytes": len(base_raw),
                    "cand_bytes": len(cand_raw),
                    "cand_ct": cand_ct,
                })
            if cand_ct and not base_ct:
                ct_upgrades.append({
                    "id": fid,
                    "symbol": row.get("symbol", ""),
                    "base_bytes": len(base_raw),
                    "cand_bytes": len(cand_raw),
                })
        elif st == "counterexample_found":
            counterexamples.append({
                "id": fid,
                "symbol": row.get("symbol", ""),
                "source_kind": row.get("source_kind", ""),
                "counterexample": res["counterexample"],
            })

    report = {
        "total_elites": len(elites),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "counts": counts,
        "proved_smaller_than_clang": proved_smaller,
        "proved_ct_upgrades_over_clang": ct_upgrades,
        "z3_counterexamples": counterexamples,
    }
    out_path = ROOT / "runs" / "map_elites_formal_audit.json"
    out_path.write_text(json.dumps(report, indent=2))

    print(f"Formal Z3 audit of {len(elites)} MAP-Elites completed in {report['elapsed_s']}s:")
    for k, v in counts.items():
        print(f"  {k:24s}: {v}")
    print(f"  proved_smaller_than_clang: {len(proved_smaller)}")
    for w in proved_smaller:
        print(f"    WIN {w['id']} ({w['symbol']}): {w['cand_bytes']}B vs Clang {w['base_bytes']}B (ct={w['cand_ct']})")
    print(f"  proved_ct_upgrades       : {len(ct_upgrades)}")
    print(f"  z3_counterexamples       : {len(counterexamples)}")
    for c in counterexamples[:10]:
        ce = c["counterexample"]
        print(f"    CE  {c['id']} ({c['symbol'][:40]}): inputs={ce['inputs']} exp={ce['expected']} got={ce['actual']}")


if __name__ == "__main__":
    main()
