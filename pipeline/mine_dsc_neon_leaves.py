"""Mine REAL Apple `dyld_shared_cache` paired (x86_64 SSE/AVX <-> arm64 NEON/SIMD) pure-register leaves.

Zero-copy read-only `mmap` directly over:
  /System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld/dyld_shared_cache_{arm64e,x86_64}*

Targets all 3,225 paired Apple frameworks (`libswiftsimd`, `UIKitCore`, `CoreImage`, `AppKit`,
`PencilKit`, `libvMisc`, `JavaScriptCore`, `CoreRE`, `SceneKit`, `Accelerate`, etc.), verifies
every candidate natively on Apple Silicon M1 (`verifier/neon_jit_verifier`), attaches clean
x86_64 + arm64 disassembly, and outputs `data/neon_simd/dsc_neon_leaves.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.extract_universal_leaves import (  # noqa: E402
    disassemble_via_clang_objdump,
    trim_arm64_trailing_nops,
    trim_x86_trailing_padding,
)
from pipeline.mine_dyld_shared_cache import (  # noqa: E402
    SharedCache,
    parse_dsc_dylib_functions,
)
from verifier.client import bytes_hex_to_spaced_bytes, bytes_hex_to_u32_words  # noqa: E402
from verifier.neon_client import (  # noqa: E402
    NeonVerifierPool,
    default_neon_test_vectors,
    is_pure_neon_leaf_arm64,
)

PRIORITY_SIMD_SUBSTRINGS = (
    "libswiftsimd",
    "libvMisc",
    "libvDSP",
    "vImage",
    "libBLAS",
    "CoreImage",
    "libsystem_m",
    "UIKitCore",
    "AppKit",
    "PencilKit",
    "JavaScriptCore",
    "CoreRE",
    "SceneKit",
    "ModelIO",
    "QuartzCore",
    "Metal",
    "AudioDSP",
)


def _is_nontrivial_neon(outputs: list[list[int]]) -> bool:
    """Reject constant-output functions (all vectors produce identical 128-bit value)."""
    uniq = {(int(lo), int(hi)) for lo, hi in outputs}
    return len(uniq) >= 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=3500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "data/neon_simd/dsc_neon_leaves.jsonl")
    args = ap.parse_args()

    try:
        os.nice(10)
    except OSError:
        pass

    t0 = time.perf_counter()
    # Deduplicate against already-built Clang SSE4.2 <-> NEON corpus
    seen_arm: set[bytes] = set()
    seen_x86: set[bytes] = set()
    existing_neon = ROOT / "data/neon_simd/all_neon.jsonl"
    if existing_neon.exists():
        for ln in existing_neon.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                seen_arm.add(bytes.fromhex(r["arm64_hex"]))
                seen_x86.add(bytes.fromhex(r["x86_64_hex"]))

    print("[dsc-neon] Opening dyld_shared_cache_{arm64e,x86_64} via zero-copy read-only mmap...", flush=True)
    arm_dsc = SharedCache("dyld_shared_cache_arm64e")
    x86_dsc = SharedCache("dyld_shared_cache_x86_64")

    candidates: list[dict[str, Any]] = []
    try:
        common_paths = sorted(set(arm_dsc.images) & set(x86_dsc.images))

        def prio(p: str) -> tuple[int, str]:
            for i, sub in enumerate(PRIORITY_SIMD_SUBSTRINGS):
                if sub in p:
                    return (i, p)
            return (len(PRIORITY_SIMD_SUBSTRINGS), p)

        common_paths.sort(key=prio)
        print(f"[dsc-neon] Scanning ALL {len(common_paths)} paired Apple system dylibs for pure-register NEON leaves...", flush=True)

        for idx, dpath in enumerate(common_paths):
            try:
                arm_fns = parse_dsc_dylib_functions(arm_dsc, arm_dsc.images[dpath])
                if not arm_fns:
                    continue
                x86_fns = parse_dsc_dylib_functions(x86_dsc, x86_dsc.images[dpath])
                if not x86_fns:
                    continue
            except Exception:
                continue

            common_syms = sorted(set(arm_fns) & set(x86_fns))
            kept_here = 0
            dname = Path(dpath).name
            for sym in common_syms:
                arm_raw = trim_arm64_trailing_nops(arm_fns[sym])
                x86_raw = trim_x86_trailing_padding(x86_fns[sym])
                if not (8 <= len(arm_raw) <= 192) or not (2 <= len(x86_raw) <= 224):
                    continue
                ok_leaf, _why = is_pure_neon_leaf_arm64(arm_raw, max_bytes=192)
                if not ok_leaf:
                    continue
                if arm_raw in seen_arm or x86_raw in seen_x86:
                    continue
                seen_arm.add(arm_raw)
                seen_x86.add(x86_raw)
                candidates.append({
                    "source_binary": f"dsc:{dname}",
                    "dylib_path": dpath,
                    "symbol": sym,
                    "arm64_hex": arm_raw.hex(),
                    "x86_64_hex": x86_raw.hex(),
                    "arm64_bytes": len(arm_raw),
                    "x86_64_bytes": len(x86_raw),
                })
                kept_here += 1
                if len(candidates) >= args.max_new * 2:
                    break
            if kept_here >= 15 or (idx < 20 and kept_here > 0):
                print(f"  [{idx+1:4d}/{len(common_paths)}] {dname:34s} +{kept_here:4d} NEON leaves (cands={len(candidates)})", flush=True)
            if len(candidates) >= args.max_new * 2:
                break
    finally:
        arm_dsc.close()
        x86_dsc.close()

    print(f"[dsc-neon] Live-executing {len(candidates)} real Apple NEON leaves on M1 (`neon_jit_verifier`)...", flush=True)
    # Include both integer/bit-pattern vectors and clean IEEE-754 float/double bit patterns!
    vecs = default_neon_test_vectors(24)
    # Add 8 clean IEEE-754 f32x4 / f64x2 vectors (values like 0.5, -1.25, 2.0, 3.5, 10.0) so FP SIMD doesn't collapse to NaN!
    fp_vecs = [
        [0x3F80000040000000, 0xC040000040800000, 0x3F000000BF800000, 0x40A00000C0C00000,
         0x400000003F800000, 0x41200000C1200000, 0x3E8000003FC00000, 0x41800000BF000000],
        [0x3FF0000000000000, 0x4000000000000000, 0xBFF0000000000000, 0x4008000000000000,
         0x3FE0000000000000, 0xC014000000000000, 0x4024000000000000, 0x3FD0000000000000],
        [0x40490FDB3F800000, 0x402DF85440000000, 0x3F3504F33EAAAAAB, 0x41C80000C1C80000,
         0x42C800003F000000, 0xBF80000040400000, 0x3DCCCCCD3E4CCCCD, 0x40E00000C0E00000],
        [0x400921FB54442D18, 0x4005BF0A8B145769, 0x3FE6A09E667F3BCD, 0xC024000000000000,
         0x4059000000000000, 0x3FC0000000000000, 0xBFE0000000000000, 0x4010000000000000],
        [0x000000003F800000, 0x80000000BF800000, 0x3F80000000000000, 0x4000000040400000,
         0x4080000040A00000, 0x40C0000040E00000, 0x4100000041100000, 0x4120000041300000],
        [0x0000000000000000, 0x3FF0000000000000, 0x4014000000000000, 0xC018000000000000,
         0x401C000000000000, 0x4020000000000000, 0x4022000000000000, 0x4026000000000000],
        [0x3E2000003F200000, 0x3FA0000040100000, 0xC0200000C0500000, 0x4090000040B00000,
         0x3E0000003E800000, 0x3F0000003F400000, 0x3F8000003FC00000, 0x4000000040200000],
        [0x3FB999999999999A, 0x3FC999999999999A, 0x3FD999999999999A, 0x3FE3333333333333,
         0x3FE999999999999A, 0x3FF3333333333333, 0x3FF6666666666666, 0x3FF999999999999A],
    ]
    vecs = vecs + fp_vecs

    pool = NeonVerifierPool(num_workers=args.workers)
    verified: list[dict[str, Any]] = []
    crashed = trivial = 0
    try:
        for cand in candidates:
            vr = pool.verify_one(cand["arm64_hex"], vecs, expected=None, bench_iters=64, return_outputs=True)
            if not vr.ok or vr.crashed or not vr.outputs:
                crashed += 1
                continue
            if not _is_nontrivial_neon(vr.outputs):
                trivial += 1
                continue
            shash = hashlib.sha256(
                (json.dumps(vr.outputs) + f"|{cand['arm64_bytes']}").encode()
            ).hexdigest()[:16]
            verified.append({
                "id": f"dsc_neon_{len(verified)+1:05d}",
                "name": cand["symbol"],
                "category": "apple_dsc_simd",
                "abi": "arm64-neon-v128",
                "source": "apple_dyld_shared_cache_simd",
                "source_binary": cand["source_binary"],
                "symbol": cand["symbol"],
                "structural_hash": shash,
                "x86_64_hex": cand["x86_64_hex"],
                "x86_64_spaced": bytes_hex_to_spaced_bytes(cand["x86_64_hex"]),
                "x86_64_bytes": cand["x86_64_bytes"],
                "arm64_hex": cand["arm64_hex"],
                "arm64_u32_words": bytes_hex_to_u32_words(cand["arm64_hex"]),
                "arm64_bytes": cand["arm64_bytes"],
                "baseline_ns": round(float(vr.ns_per_call), 3),
                "test_inputs": vecs,
                "test_outputs": vr.outputs,
            })
            if len(verified) >= args.max_new:
                break
    finally:
        pool.close()

    print(f"[dsc-neon] Verified {len(verified)} real Apple NEON leaves (trivial={trivial}, crashed={crashed})", flush=True)
    if verified:
        print("[dsc-neon] Disassembling x86_64 SSE/AVX + arm64 NEON via Apple objdump...", flush=True)
        disassemble_via_clang_objdump(verified)
        # Drop any x86 functions that reference RIP-relative memory constant pools (`(%rip)`) so x86->NEON is self-contained!
        before = len(verified)
        verified = [r for r in verified if "(%rip)" not in r.get("x86_64_asm", "")]
        print(f"[dsc-neon] Self-contained pure-register x86 SSE/AVX <-> NEON pairs: {len(verified)}/{before}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in verified) + ("\n" if verified else ""))
    print(f"[done] Saved {len(verified)} real Apple dyld_shared_cache NEON leaves in {time.perf_counter()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
