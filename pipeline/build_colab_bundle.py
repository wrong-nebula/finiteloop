"""Bundle Stage 0 (Universal Mach-O leaves) + $0 Synthetic Seed (+ optional Stage 1 verified specs)
into a clean, leakage-free Google Colab upload bundle (`data/colab_bundle/colab_bundle.tar.gz`).

Usage:
    python3 pipeline/build_colab_bundle.py
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def normalize_record(r: dict[str, Any], source_kind: str) -> dict[str, Any]:
    return {
        "id": r["id"],
        "split": r["split"],
        "source_kind": source_kind,
        "source_binary": r.get("source_binary", r.get("family", "seed")),
        "symbol": r["symbol"],
        "abi": r.get("abi", "u64_reg"),
        "seen_prompt": r.get("seen_prompt", ""),
        "paraphrase_prompts_json": json.dumps(r.get("paraphrase_prompts", [])),
        "c_body": r.get("c_body", ""),
        "x86_64_hex": r["x86_64_hex"],
        "x86_64_spaced": r["x86_64_spaced"],
        "x86_64_asm": r.get("x86_64_asm", ""),
        "x86_64_bytes": int(r["x86_64_bytes"]),
        "arm64_hex": r["arm64_hex"],
        "arm64_spaced": r["arm64_spaced"],
        "arm64_u32_words": r["arm64_u32_words"],
        "arm64_asm": r.get("arm64_asm", ""),
        "arm64_bytes": int(r["arm64_bytes"]),
        "arm64_insns": int(r["arm64_insns"]),
        "baseline_ns": float(r["baseline_ns"]),
        "test_inputs_json": json.dumps(r["test_inputs"]),
        "test_outputs_json": json.dumps(r["test_outputs"]),
    }


def main() -> None:
    out_dir = ROOT / "data" / "colab_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)

    univ = load_jsonl(ROOT / "data" / "universal_leaves" / "all.jsonl")
    seed = load_jsonl(ROOT / "data" / "synthetic_seed" / "all.jsonl")
    proc = load_jsonl(ROOT / "data" / "procedural_seed" / "all.jsonl")
    neon_specs = {r["id"]: r for r in load_jsonl(ROOT / "data" / "neon_specs" / "verified_specs.jsonl")}

    merged: list[dict[str, Any]] = []
    for r in univ:
        if r["id"] in neon_specs:
            r = neon_specs[r["id"]]
        merged.append(normalize_record(r, "apple_universal_macho"))
    for r in seed:
        merged.append(normalize_record(r, "synthetic_clang_o2"))
    for r in proc:
        merged.append(normalize_record(r, "procedural_clang_o2"))

    splits: dict[str, list[dict[str, Any]]] = {"all": merged, "train": [], "val": [], "test": []}
    for r in merged:
        splits[r["split"]].append(r)

    for name, rows in splits.items():
        if not rows:
            continue
        pq.write_table(pa.Table.from_pylist(rows), out_dir / f"{name}.parquet")
        with (out_dir / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    summary = {
        "total": len(merged),
        "apple_universal_macho": len(univ),
        "apple_macho_with_verified_specs": len(neon_specs),
        "synthetic_clang_o2": len(seed),
        "procedural_clang_o2": len(proc),
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "with_english_spec": sum(1 for r in merged if r["seen_prompt"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Build a single uploadable archive containing data + autoresearch scripts
    tar_path = out_dir / "colab_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for fn in ["train.parquet", "val.parquet", "test.parquet", "all.parquet", "summary.json"]:
            fp = out_dir / fn
            if fp.exists():
                tar.add(fp, arcname=f"data/{fn}")
        for sub in ["autoresearch"]:
            sp = ROOT / sub
            if sp.exists():
                for fp in sorted(sp.rglob("*")):
                    if fp.is_file() and "__pycache__" not in str(fp):
                        tar.add(fp, arcname=str(fp.relative_to(ROOT)))

    print("[done] Colab bundle built:", tar_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
