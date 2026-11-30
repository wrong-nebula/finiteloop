"""Scale Real Apple Universal Mach-O Leaf Corpus (`487` -> `2,000+` real macOS functions).

Mac-safe & gentle (`os.nice(10)`, `num_workers=2`, zero GPU/Metal load):
  - Preserves 100% of existing functions and their exact train/val/test split assignments in
    `data/colab_bundle/all.jsonl` (so held-out benchmarks remain apples-to-apples with Rounds 1–5!).
  - Scans the richest Universal (`x86_64 + arm64`) Mach-O binaries across macOS/CLT/Frameworks.
  - Verifies every new candidate natively on Apple Silicon (`MAP_JIT`), filters trivial functions,
    attaches clean `llvm-objdump` x86_64 + arm64 disassembly, deduplicates by ARM64 & x86_64 bytes,
    and writes the expanded corpus + `data/new_macho_ids.json` (for Stage 1 Neon spec synthesis).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.extract_universal_leaves import (
    CPU_TYPE_ARM64,
    CPU_TYPE_X86_64,
    _find_fat_slices,
    assign_split,
    disassemble_via_clang_objdump,
    generate_deterministic_vectors,
    is_nontrivial_function,
    parse_macho_functions,
    trim_arm64_trailing_nops,
    trim_x86_trailing_padding,
)
from verifier.client import (
    ARM64VerifierPool,
    bytes_hex_to_spaced_bytes,
    bytes_hex_to_u32_words,
    is_pure_register_leaf_arm64,
)

FAT_MAGICS = {0xCAFEBABE, 0xBEBAFECA, 0xCAFEBABF, 0xBFBAFECA}
SCAN_ROOTS = [
    "/Library/Developer/CommandLineTools",
    "/Applications/Xcode.app/Contents",
    "/usr/bin",
    "/usr/sbin",
    "/usr/libexec",
    "/System/Library/PrivateFrameworks/GPUCompiler.framework",
    "/System/Library/Frameworks",
    "/System/Library/PrivateFrameworks",
    "/System/Library/CoreServices",
]


def discover_universal_binaries(max_binaries: int = 350) -> list[Path]:
    found: list[tuple[int, Path]] = []
    seen_real: set[str] = set()
    for root in SCAN_ROOTS:
        if not os.path.exists(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in ("Headers", "PrivateHeaders", "Resources", "Documentation", "include", "share", "man", "SDKs")
            ]
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(fp)
                    if not os.path.isfile(fp) or os.path.islink(fp) or st.st_size < 32768 or st.st_size > 220_000_000:
                        continue
                    rp = os.path.realpath(fp)
                    if rp in seen_real:
                        continue
                    with open(fp, "rb") as f:
                        hdr = f.read(4)
                    if len(hdr) == 4 and struct.unpack(">I", hdr)[0] in FAT_MAGICS:
                        seen_real.add(rp)
                        found.append((st.st_size, Path(fp)))
                except OSError:
                    continue
    # Prefer rich compiler/system binaries largest-first
    found.sort(key=lambda t: -t[0])
    return [p for _, p in found[:max_binaries]]


def main() -> None:
    try:
        os.nice(10)
    except OSError:
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-binaries", type=int, default=350)
    parser.add_argument("--max-new", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle_dir = ROOT / "data" / "colab_bundle"
    existing_rows = [json.loads(ln) for ln in (bundle_dir / "all.jsonl").read_text().splitlines() if ln.strip()]
    seen_arm64 = {bytes.fromhex(r["arm64_hex"]) for r in existing_rows}
    seen_x86 = {bytes.fromhex(r["x86_64_hex"]) for r in existing_rows}
    existing_macho = sum(1 for r in existing_rows if r.get("source_kind") == "apple_universal_macho")
    next_univ_idx = 1 + max(
        (int(r["id"].split("_")[1]) for r in existing_rows if r["id"].startswith("univ_") and r["id"].split("_")[1].isdigit()),
        default=existing_macho,
    )
    print(f"[init] Existing corpus: {len(existing_rows)} total ({existing_macho} real Apple Mach-O, next univ_{next_univ_idx:05d})", flush=True)

    binaries = discover_universal_binaries(max_binaries=args.max_binaries)
    print(f"[scan] Inspecting top {len(binaries)} Universal Mach-O binaries on disk (gentle CPU mode)...", flush=True)

    candidates: list[dict[str, Any]] = []
    scanned_ok = 0
    for idx, p in enumerate(binaries):
        try:
            with p.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw_mm:
                with memoryview(raw_mm) as mm:
                    slices = _find_fat_slices(mm)
                    if CPU_TYPE_X86_64 not in slices or CPU_TYPE_ARM64 not in slices:
                        continue
                    x86_funcs = parse_macho_functions(mm, *slices[CPU_TYPE_X86_64])
                    arm_funcs = parse_macho_functions(mm, *slices[CPU_TYPE_ARM64])
        except Exception:
            continue

        scanned_ok += 1
        common = sorted(set(x86_funcs.keys()) & set(arm_funcs.keys()))
        kept_here = 0
        for name in common:
            arm_raw = trim_arm64_trailing_nops(arm_funcs[name].raw)
            x86_raw = trim_x86_trailing_padding(x86_funcs[name].raw)
            if not (8 <= len(arm_raw) <= 256) or not (2 <= len(x86_raw) <= 256):
                continue
            ok_leaf, _why = is_pure_register_leaf_arm64(arm_raw, max_bytes=256)
            if not ok_leaf:
                continue
            if arm_raw in seen_arm64 or x86_raw in seen_x86:
                continue
            seen_arm64.add(arm_raw)
            seen_x86.add(x86_raw)
            candidates.append({
                "source_binary": p.name,
                "symbol": name,
                "arm64_hex": arm_raw.hex(),
                "x86_64_hex": x86_raw.hex(),
                "arm64_bytes": len(arm_raw),
                "x86_64_bytes": len(x86_raw),
            })
            kept_here += 1
            if len(candidates) >= args.max_new * 2:
                break

        if kept_here >= 5:
            print(f"  [{idx+1:3d}/{len(binaries)}] {p.name:34s} +{kept_here:4d} new leaves (total cands={len(candidates)})", flush=True)
        if len(candidates) >= args.max_new * 2:
            break

    print(f"[verify] Live-executing {len(candidates)} new candidate ARM64 leaves on M1 ({args.workers} gentle workers)...", flush=True)
    vectors = generate_deterministic_vectors(seed=20261130, count=64)
    pool = ARM64VerifierPool(num_workers=args.workers)
    new_verified: list[dict[str, Any]] = []
    crashed = trivial = 0
    try:
        for start in range(0, len(candidates), 256):
            chunk = candidates[start : start + 256]
            batch_items = [
                {
                    "code_hex": c["arm64_hex"],
                    "inputs": vectors,
                    "expected": None,
                    "bench_iters": 100,
                    "require_pure_leaf": True,
                    "return_outputs": True,
                }
                for c in chunk
            ]
            results = pool.verify_batch(batch_items)
            for cand, res in zip(chunk, results):
                if not res["ok"] or res["crashed"] or "outputs" not in res:
                    crashed += 1
                    continue
                outs = [int(x) for x in res["outputs"]]
                raw_arm = bytes.fromhex(cand["arm64_hex"])
                if not is_nontrivial_function(raw_arm, outs):
                    trivial += 1
                    continue
                shash = hashlib.sha256(
                    ("|".join(str(x) for x in outs) + f"|{cand['arm64_bytes']}").encode()
                ).hexdigest()[:16]
                fid = f"univ_{next_univ_idx:05d}"
                next_univ_idx += 1
                new_verified.append({
                    "id": fid,
                    "split": assign_split(shash),
                    "structural_hash": shash,
                    "abi": "u64_reg",
                    "source_kind": "apple_universal_macho",
                    "source_binary": cand["source_binary"],
                    "symbol": cand["symbol"],
                    "x86_64_hex": cand["x86_64_hex"],
                    "x86_64_spaced": bytes_hex_to_spaced_bytes(cand["x86_64_hex"]),
                    "x86_64_bytes": cand["x86_64_bytes"],
                    "arm64_hex": cand["arm64_hex"],
                    "arm64_spaced": bytes_hex_to_spaced_bytes(cand["arm64_hex"]),
                    "arm64_u32_words": bytes_hex_to_u32_words(cand["arm64_hex"]),
                    "arm64_bytes": cand["arm64_bytes"],
                    "arm64_insns": cand["arm64_bytes"] // 4,
                    "baseline_ns": round(float(res["ns_per_call"]), 4),
                    "test_inputs_json": json.dumps(vectors),
                    "test_outputs_json": json.dumps([str(x) for x in outs]),
                    "seen_prompt": "",
                    "paraphrase_prompts_json": "[]",
                    "reference_c": "",
                })
                if len(new_verified) >= args.max_new:
                    break
            if len(new_verified) >= args.max_new:
                break
    finally:
        pool.close()

    print(f"[verify] NEW verified real Apple Mach-O: +{len(new_verified)} (trivial={trivial}, crashed={crashed})", flush=True)
    if new_verified:
        print("[disasm] Attaching clean x86_64 + arm64 disassembly via Apple llvm-objdump...", flush=True)
        disassemble_via_clang_objdump(new_verified)

    # Normalize schema keys across existing + new rows
    all_keys = list(existing_rows[0].keys())
    for r in new_verified:
        for k in all_keys:
            r.setdefault(k, "" if isinstance(existing_rows[0].get(k), str) else existing_rows[0].get(k))

    merged = existing_rows + new_verified
    splits: dict[str, list[dict[str, Any]]] = {"all": merged, "train": [], "val": [], "test": []}
    for r in merged:
        splits[r["split"]].append(r)

    for name, srows in splits.items():
        if not srows:
            continue
        pq.write_table(pa.Table.from_pylist(srows), bundle_dir / f"{name}.parquet")
        with (bundle_dir / f"{name}.jsonl").open("w") as f:
            for r in srows:
                f.write(json.dumps(r) + "\n")

    (ROOT / "data" / "new_macho_ids.json").write_text(json.dumps([r["id"] for r in new_verified], indent=2))
    macho_splits = {
        sp: sum(1 for r in splits[sp] if r.get("source_kind") == "apple_universal_macho")
        for sp in ("all", "train", "val", "test")
    }
    print(
        f"[done] Expanded corpus in {time.perf_counter()-t0:.1f}s -> total={len(merged)} | "
        f"Real Apple Mach-O={macho_splits['all']} (train={macho_splits['train']}, val={macho_splits['val']}, test={macho_splits['test']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
