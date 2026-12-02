"""Harden test vectors against sparse-predicate reward hacking (e.g. `x0 in {0, 90, 180, 270}`).

Extracts immediate constants `c` from each function's `arm64_asm` and `x86_64_asm`, appends targeted
boundary inputs `{c-1, c, c+1}` across argument registers `x0..x2`, and re-computes exact ground-truth
`test_outputs` live on native Apple Silicon (`ARM64VerifierPool`) for all functions in `data/colab_bundle/`.

Runs in ~1.5 seconds for all 2,834 functions and repacks `data/colab_bundle/colab_bundle.tar.gz`.
"""

from __future__ import annotations

import json
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.client import ARM64VerifierPool

IMM_RE = re.compile(r"(?:#|\$)(-?0x[0-9a-fA-F]+|-?\d+)\b")
MASK64 = 0xFFFFFFFFFFFFFFFF


def extract_immediates(arm_asm: str, x86_asm: str) -> list[int]:
    vals: set[int] = set()
    for text in (arm_asm, x86_asm):
        for m in IMM_RE.finditer(text or ""):
            raw = m.group(1)
            try:
                v = int(raw, 16) if ("0x" in raw.lower()) else int(raw, 10)
            except ValueError:
                continue
            # Filter out tiny already-covered constants and huge stack/addr artifacts
            if -4096 <= v <= 1_000_000:
                vals.add(v)
    return sorted(vals)[:12]


def build_hardened_inputs(row: dict[str, Any]) -> tuple[list[list[int]], int]:
    # Idempotent: always build from the base 64 vectors and cap at <= 128 (C verifier limit)
    base_inputs: list[list[int]] = json.loads(row["test_inputs_json"])[:64]
    imms = extract_immediates(row.get("arm64_asm", ""), row.get("x86_64_asm", ""))
    seen_x0 = {int(v[0]) for v in base_inputs}
    extra: list[list[int]] = []

    # Include single immediates AND pairwise sums/differences (catches `sub w8, w0, #6; cmp w8, #3` -> x0 == 9!)
    targets: list[int] = list(imms)
    small_imms = [c for c in imms if -4096 <= c <= 65536][:8]
    for i, c1 in enumerate(small_imms):
        for c2 in small_imms[i:]:
            for comb in (c1 + c2, c1 - c2, c2 - c1):
                if -4096 <= comb <= 1_000_000 and comb not in targets:
                    targets.append(comb)

    max_extra = max(0, 128 - len(base_inputs))
    for c in targets:
        for delta in (-1, 0, 1):
            v = (c + delta) & MASK64
            if v not in seen_x0:
                seen_x0.add(v)
                extra.append([v, (c + 1) & MASK64, (c + delta) & MASK64, 1, 2, 3])
            if len(extra) < 36 and c in imms:
                extra.append([0, v, v, v, 0, 0])
        if len(extra) >= max_extra:
            break

    return base_inputs + extra[:max_extra], len(extra[:max_extra])


def main() -> None:
    import os
    try:
        os.nice(10)
    except OSError:
        pass
    t0 = time.perf_counter()
    bundle_dir = ROOT / "data" / "colab_bundle"
    rows = [json.loads(ln) for ln in (bundle_dir / "all.jsonl").read_text().splitlines() if ln.strip()]

    hardened_inputs_list: list[list[list[int]]] = []
    added_total = 0
    funcs_hardened = 0
    for r in rows:
        vecs, n_add = build_hardened_inputs(r)
        hardened_inputs_list.append(vecs)
        if n_add > 0:
            funcs_hardened += 1
            added_total += n_add

    print(f"[harden] Adding {added_total} constant & pairwise-sum boundary vectors across {funcs_hardened}/{len(rows)} functions...")
    pool = ARM64VerifierPool(num_workers=2)
    try:
        batch = [
            {
                "code_hex": r["arm64_hex"],
                "inputs": vecs,
                "expected": None,
                "bench_iters": 0,
                "require_pure_leaf": False,
                "return_outputs": True,
            }
            for r, vecs in zip(rows, hardened_inputs_list)
        ]
        results = pool.verify_batch(batch)
    finally:
        pool.close()

    ok_count = 0
    for r, vecs, res in zip(rows, hardened_inputs_list, results):
        if res["ok"] and "outputs" in res and len(res["outputs"]) == len(vecs):
            r["test_inputs_json"] = json.dumps(vecs)
            r["test_outputs_json"] = json.dumps([str(int(x)) for x in res["outputs"]])
            ok_count += 1

    splits: dict[str, list[dict[str, Any]]] = {"all": rows, "train": [], "val": [], "test": [], "test_dsc": []}
    for r in rows:
        sp = r.get("split", "train")
        splits.setdefault(sp, []).append(r)

    for name, srows in splits.items():
        if not srows:
            continue
        pq.write_table(pa.Table.from_pylist(srows), bundle_dir / f"{name}.parquet")
        with (bundle_dir / f"{name}.jsonl").open("w") as f:
            for r in srows:
                f.write(json.dumps(r) + "\n")

    summary_path = bundle_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["constant_hardened_functions"] = funcs_hardened
    summary["constant_boundary_vectors_added"] = added_total
    summary["hardened_verified_ok"] = ok_count
    summary["split_counts"] = {k: len(v) for k, v in splits.items()}
    summary_path.write_text(json.dumps(summary, indent=2))

    tar_path = bundle_dir / "colab_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for fn in ["train.parquet", "val.parquet", "test.parquet", "test_dsc.parquet", "all.parquet", "summary.json"]:
            fp = bundle_dir / fn
            if fp.exists():
                tar.add(fp, arcname=f"data/{fn}")
        sp = ROOT / "autoresearch"
        if sp.exists():
            for fp in sorted(sp.rglob("*")):
                if fp.is_file() and "__pycache__" not in str(fp):
                    tar.add(fp, arcname=str(fp.relative_to(ROOT)))

    print(
        f"[done] Hardened & M1-verified {ok_count}/{len(rows)} functions (+{added_total} boundary vectors) "
        f"in {time.perf_counter() - t0:.2f}s -> {tar_path}"
    )


if __name__ == "__main__":
    main()
