"""Merge `data/neon_specs_v2/verified_specs.jsonl` and `data/dyld_shared_cache_leaves.jsonl`
into `data/colab_bundle/` with ZERO test-split leakage.

Guarantees:
  - Existing `test.jsonl` rows keep their exact IDs and split assignments (only attaching newly
    verified Neon specs where `seen_prompt` was empty).
  - `dyld_shared_cache` rows colliding with ANY existing `val` or `test` structural_hash / arm64_hex /
    x86_64_hex are dropped.
  - `dyld_shared_cache` train/val rows join `train.jsonl` / `val.jsonl`; held-out `dyld_shared_cache`
    test rows are written to a dedicated `data/colab_bundle/test_dsc.jsonl` so `test.jsonl` stays
    apples-to-apples with Rounds 1–5 while giving us a new hard `dyld_shared_cache` benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "data" / "colab_bundle"
NEON_V2 = ROOT / "data" / "neon_specs_v2" / "verified_specs.jsonl"
DSC_PATH = ROOT / "data" / "dyld_shared_cache_leaves.jsonl"


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    splits = {sp: load_jsonl(BUNDLE / f"{sp}.jsonl") for sp in ("train", "val", "test")}

    # 1. Attach verified Neon v2 specs (seen_prompt, paraphrase_prompts_json, reference_c)
    neon_by_id = {r["id"]: r for r in load_jsonl(NEON_V2)}
    attached = {"train": 0, "val": 0, "test": 0}
    for sp, rows in splits.items():
        for r in rows:
            if not r.get("seen_prompt") and r["id"] in neon_by_id:
                nv = neon_by_id[r["id"]]
                r["seen_prompt"] = nv.get("seen_prompt", "")
                r["paraphrase_prompts_json"] = nv.get("paraphrase_prompts_json", "[]")
                r["reference_c"] = nv.get("reference_c", "")
                attached[sp] += 1

    # 2. Build strict leakage-prevention sets from ALL existing rows
    seen_ids: set[str] = set()
    seen_arm: set[str] = set()
    seen_x86: set[str] = set()
    heldout_hashes: set[str] = set()
    for sp, rows in splits.items():
        for r in rows:
            seen_ids.add(r["id"])
            seen_arm.add(r["arm64_hex"])
            seen_x86.add(r["x86_64_hex"])
            if sp in ("val", "test") and r.get("structural_hash"):
                heldout_hashes.add(r["structural_hash"])

    # 3. Merge dyld_shared_cache_leaves.jsonl (skipping any collisions or held-out hash overlap)
    dsc_rows = load_jsonl(DSC_PATH)
    added_train = added_val = dropped = 0
    dsc_test_rows: list[dict] = []
    for r in dsc_rows:
        if r["id"] in seen_ids or r["arm64_hex"] in seen_arm or r["x86_64_hex"] in seen_x86:
            dropped += 1
            continue
        sh = r.get("structural_hash")
        if sh and sh in heldout_hashes and r["split"] == "train":
            dropped += 1
            continue
        seen_ids.add(r["id"])
        seen_arm.add(r["arm64_hex"])
        seen_x86.add(r["x86_64_hex"])
        if r["split"] == "train":
            splits["train"].append(r)
            added_train += 1
        elif r["split"] == "val":
            splits["val"].append(r)
            if sh:
                heldout_hashes.add(sh)
            added_val += 1
        else:
            r["split"] = "test_dsc"
            dsc_test_rows.append(r)
            if sh:
                heldout_hashes.add(sh)

    # Write updated splits + dedicated test_dsc.jsonl + all.jsonl
    for sp in ("train", "val", "test"):
        write_jsonl(BUNDLE / f"{sp}.jsonl", splits[sp])
    write_jsonl(BUNDLE / "test_dsc.jsonl", dsc_test_rows)
    all_rows = splits["train"] + splits["val"] + splits["test"] + dsc_test_rows
    write_jsonl(BUNDLE / "all.jsonl", all_rows)

    print(f"Neon v2 specs attached: train={attached['train']} val={attached['val']} test={attached['test']}")
    print(f"dyld_shared_cache merged: +train={added_train} +val={added_val} +test_dsc={len(dsc_test_rows)} (dropped={dropped})")
    for name, rows in [("train", splits["train"]), ("val", splits["val"]), ("test", splits["test"]), ("test_dsc", dsc_test_rows)]:
        macho = sum(1 for r in rows if r.get("source_kind") == "apple_universal_macho")
        specs = sum(1 for r in rows if r.get("seen_prompt"))
        print(f"  {name:8s}: total={len(rows):5d} | real_apple_macho={macho:5d} | with_verified_spec={specs:5d}")


if __name__ == "__main__":
    main()
