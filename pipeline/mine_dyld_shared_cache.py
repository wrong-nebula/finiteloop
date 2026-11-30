"""Mine paired (x86_64, arm64) pure-register leaf functions directly from macOS `dyld_shared_cache` via zero-copy mmap.

Zero temp disk copies; gentle CPU mode (`os.nice(10)`, `workers=2`, zero Metal GPU load).
Reads BOTH `dyld_shared_cache_arm64e` (+ subcaches) and `dyld_shared_cache_x86_64` (+ subcaches)
across all 3,200+ paired Apple system frameworks (`libcorecrypto`, `libsystem_c`, `libz`, `libdispatch`,
`CoreFoundation`, `libsqlite3`, `Accelerate`, `Metal`, `QuartzCore`, etc.), filters for pure-register
ARM64 leaves, live-verifies every candidate on Apple M1 (`MAP_JIT`), tags static constant-time status
(`is_constant_time_arm64`), attaches clean `llvm-objdump` x86_64 + arm64 disassembly, and writes
`data/dyld_shared_cache_leaves.jsonl` (does not touch `data/colab_bundle/` directly).
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.extract_universal_leaves import (
    assign_split,
    disassemble_via_clang_objdump,
    generate_deterministic_vectors,
    is_nontrivial_function,
    trim_arm64_trailing_nops,
    trim_x86_trailing_padding,
)
from verifier.client import (
    ARM64VerifierPool,
    bytes_hex_to_spaced_bytes,
    bytes_hex_to_u32_words,
    is_constant_time_arm64,
    is_pure_register_leaf_arm64,
)

DSC_DIR = Path("/System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld")

# Prioritize core algorithmic/crypto/C/compression/system dylibs first
PRIORITY_PREFIXES = (
    "/usr/lib/system/libcorecrypto",
    "/usr/lib/system/libsystem_",
    "/usr/lib/system/libdispatch",
    "/usr/lib/libz.",
    "/usr/lib/libcompression",
    "/usr/lib/libsqlite3",
    "/usr/lib/libcrypto",
    "/usr/lib/libiconv",
    "/usr/lib/libxml2",
    "/System/Library/Frameworks/Accelerate.framework",
    "/System/Library/Frameworks/CoreFoundation.framework",
    "/System/Library/Frameworks/Security.framework",
    "/System/Library/Frameworks/Metal.framework",
    "/System/Library/Frameworks/CoreGraphics.framework",
    "/System/Library/Frameworks/QuartzCore.framework",
)


class SharedCache:
    def __init__(self, base_name: str):
        self.base_name = base_name
        self.files: list[Any] = []
        self.mmaps: list[mmap.mmap] = []
        # Sorted list of (va_start, va_end, file_off, mm)
        self.segs: list[tuple[int, int, int, mmap.mmap]] = []
        self.seg_starts: list[int] = []
        self.images: dict[str, int] = {}

        paths = sorted(
            p for p in DSC_DIR.glob(base_name + "*")
            if not p.name.endswith((".map", ".atlas")) and ".symbols" not in p.name
        )
        for p in paths:
            f = p.open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.files.append(f)
            self.mmaps.append(mm)
            map_off, map_cnt = struct.unpack_from("<II", mm, 16)
            for i in range(map_cnt):
                va, sz, foff = struct.unpack_from("<QQQ", mm, map_off + i * 32)
                self.segs.append((va, va + sz, foff, mm))
            if p.name == base_name:
                img_off, img_cnt = struct.unpack_from("<II", mm, 0x1C0)
                for i in range(img_cnt):
                    addr, _mt, _ino, poff, _pad = struct.unpack_from("<QQQII", mm, img_off + i * 32)
                    end = mm.find(b"\x00", poff)
                    if end > poff:
                        self.images[mm[poff:end].decode("utf-8", "ignore")] = addr

        self.segs.sort(key=lambda t: t[0])
        self.seg_starts = [t[0] for t in self.segs]

    def read_va(self, va: int, n: int) -> bytes:
        idx = bisect.bisect_right(self.seg_starts, va) - 1
        if idx < 0:
            return b""
        vs, ve, foff, mm = self.segs[idx]
        if va < vs or va >= ve:
            return b""
        off = foff + (va - vs)
        avail = min(n, ve - va)
        return mm[off : off + avail]

    def close(self) -> None:
        for mm in self.mmaps:
            try:
                mm.close()
            except Exception:
                pass
        for f in self.files:
            try:
                f.close()
            except Exception:
                pass


def parse_dsc_dylib_functions(dsc: SharedCache, img_va: int, max_func_bytes: int = 256) -> dict[str, bytes]:
    """Return {symbol_name: raw_machine_bytes} for functions in a dyld_shared_cache Mach-O image."""
    hdr = dsc.read_va(img_va, 32)
    if len(hdr) < 32:
        return {}
    magic, _cpu, _sub, _ft, ncmds, sizeofcmds, _flags, _res = struct.unpack_from("<IIIIIIII", hdr, 0)
    if magic != 0xFEEDFACF or sizeofcmds > 1_000_000:
        return {}
    cmds = dsc.read_va(img_va + 32, sizeofcmds)
    if len(cmds) < sizeofcmds:
        return {}

    off = 0
    text_va = text_sz = 0
    linkedit_va = linkedit_foff = 0
    symoff = nsyms = stroff = strsize = 0
    fstarts_off = fstarts_sz = 0

    for _ in range(ncmds):
        if off + 8 > len(cmds):
            break
        cmd, cmdsize = struct.unpack_from("<II", cmds, off)
        if cmdsize < 8 or off + cmdsize > len(cmds):
            break
        if cmd == 0x19 and cmdsize >= 56:  # LC_SEGMENT_64
            segname = cmds[off + 8 : off + 24].split(b"\x00", 1)[0].decode("ascii", "ignore")
            vmaddr, vmsize, fileoff, _filesize = struct.unpack_from("<QQQQ", cmds, off + 24)
            if segname == "__TEXT":
                text_va, text_sz = vmaddr, vmsize
            elif segname == "__LINKEDIT":
                linkedit_va, linkedit_foff = vmaddr, fileoff
        elif cmd == 0x2 and cmdsize >= 24:  # LC_SYMTAB
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", cmds, off + 8)
        elif cmd == 0x26 and cmdsize >= 16:  # LC_FUNCTION_STARTS
            fstarts_off, fstarts_sz = struct.unpack_from("<II", cmds, off + 8)
        off += cmdsize

    if not text_va or not linkedit_va or not nsyms or not fstarts_sz:
        return {}

    def read_le(foff: int, n: int) -> bytes:
        if foff < linkedit_foff or n <= 0:
            return b""
        return dsc.read_va(linkedit_va + (foff - linkedit_foff), n)

    fs_bytes = read_le(fstarts_off, fstarts_sz)
    starts: list[int] = []
    pos = 0
    cur = text_va
    while pos < len(fs_bytes):
        val = 0
        shift = 0
        while pos < len(fs_bytes):
            b = fs_bytes[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        if val == 0:
            break
        cur += val
        starts.append(cur)
    if not starts:
        return {}
    starts.sort()
    end_by_start: dict[int, int] = {}
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if (i + 1) < len(starts) else (text_va + text_sz)
        end_by_start[s] = min(nxt, s + max_func_bytes + 32)

    sym_bytes = read_le(symoff, nsyms * 16)
    str_bytes = read_le(stroff, strsize)
    if len(sym_bytes) < nsyms * 16 or not str_bytes:
        return {}

    out: dict[str, bytes] = {}
    text_end = text_va + text_sz
    for i in range(nsyms):
        n_strx, n_type, _n_sect, _n_desc, n_value = struct.unpack_from("<IBBHQ", sym_bytes, i * 16)
        if (n_type & 0x0E) != 0x0E or not (text_va <= n_value < text_end):
            continue
        fend = end_by_start.get(n_value)
        if fend is None:
            continue
        flen = fend - n_value
        if not (4 <= flen <= max_func_bytes + 32):
            continue
        if n_strx >= len(str_bytes):
            continue
        send = str_bytes.find(b"\x00", n_strx)
        if send <= n_strx:
            continue
        name = str_bytes[n_strx:send].decode("utf-8", "ignore")
        if not name or name.startswith(("ltmp", "l_", "L_", ".L")):
            continue
        raw = dsc.read_va(n_value, flen)
        if raw:
            out[name] = raw
    return out


def main() -> None:
    try:
        os.nice(10)
    except OSError:
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-dylibs", type=int, default=3500)
    parser.add_argument("--max-new", type=int, default=3500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--id-offset", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "dyld_shared_cache_leaves.jsonl")
    args = parser.parse_args()

    t0 = time.perf_counter()
    existing_rows = [json.loads(ln) for ln in (ROOT / "data" / "colab_bundle" / "all.jsonl").read_text().splitlines() if ln.strip()]
    seen_arm64 = {bytes.fromhex(r["arm64_hex"]) for r in existing_rows}
    seen_x86 = {bytes.fromhex(r["x86_64_hex"]) for r in existing_rows}
    next_dsc_idx = int(args.id_offset)

    print(f"[dsc] Opening dyld_shared_cache_arm64e + dyld_shared_cache_x86_64 via read-only mmap...", flush=True)
    arm_dsc = SharedCache("dyld_shared_cache_arm64e")
    x86_dsc = SharedCache("dyld_shared_cache_x86_64")

    try:
        common_paths = sorted(set(arm_dsc.images) & set(x86_dsc.images))
        # Sort priority system/crypto/algorithmic dylibs first
        def prio_key(path: str) -> tuple[int, str]:
            for i, pref in enumerate(PRIORITY_PREFIXES):
                if path.startswith(pref):
                    return (i, path)
            return (len(PRIORITY_PREFIXES), path)

        common_paths.sort(key=prio_key)
        common_paths = common_paths[: args.max_dylibs]
        print(f"[dsc] Scanning {len(common_paths)} paired Apple system dylibs...", flush=True)

        candidates: list[dict[str, Any]] = []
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
                if not (8 <= len(arm_raw) <= 256) or not (2 <= len(x86_raw) <= 256):
                    continue
                ok_leaf, _why = is_pure_register_leaf_arm64(arm_raw, max_bytes=256)
                if not ok_leaf:
                    continue
                if arm_raw in seen_arm64 or x86_raw in seen_x86:
                    continue
                seen_arm64.add(arm_raw)
                seen_x86.add(x86_raw)
                ct_ok, _ = is_constant_time_arm64(arm_raw, max_bytes=256)
                candidates.append({
                    "source_binary": f"dsc:{dname}",
                    "dylib_path": dpath,
                    "symbol": sym,
                    "arm64_hex": arm_raw.hex(),
                    "x86_64_hex": x86_raw.hex(),
                    "arm64_bytes": len(arm_raw),
                    "x86_64_bytes": len(x86_raw),
                    "ct_static": ct_ok,
                })
                kept_here += 1
                if len(candidates) >= args.max_new * 2:
                    break

            if kept_here >= 8 or (idx < 25 and kept_here > 0):
                print(f"  [{idx+1:4d}/{len(common_paths)}] {dname:36s} +{kept_here:4d} leaves (cands={len(candidates)})", flush=True)
            if len(candidates) >= args.max_new * 2:
                break
    finally:
        arm_dsc.close()
        x86_dsc.close()

    print(f"[verify] Live-executing {len(candidates)} dyld_shared_cache ARM64 leaves on M1 ({args.workers} gentle workers)...", flush=True)
    vectors = generate_deterministic_vectors(seed=20261130, count=64)
    pool = ARM64VerifierPool(num_workers=args.workers)
    verified: list[dict[str, Any]] = []
    crashed = trivial = 0
    try:
        for start in range(0, len(candidates), 256):
            chunk = candidates[start : start + 256]
            batch = [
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
            results = pool.verify_batch(batch)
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
                fid = f"dsc_{next_dsc_idx:05d}"
                next_dsc_idx += 1
                verified.append({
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
                if len(verified) >= args.max_new:
                    break
            if len(verified) >= args.max_new:
                break
    finally:
        pool.close()

    print(f"[verify] NEW verified dyld_shared_cache leaves: +{len(verified)} (trivial={trivial}, crashed={crashed})", flush=True)
    if verified:
        print("[disasm] Attaching clean x86_64 + arm64 disassembly via Apple llvm-objdump...", flush=True)
        disassemble_via_clang_objdump(verified)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in verified:
            f.write(json.dumps(r) + "\n")

    by_sp = {"train": 0, "val": 0, "test": 0}
    ct_cnt = 0
    crypto_cnt = 0
    for r in verified:
        by_sp[r["split"]] += 1
        if is_constant_time_arm64(bytes.fromhex(r["arm64_hex"]))[0]:
            ct_cnt += 1
        if "crypto" in r["source_binary"].lower():
            crypto_cnt += 1

    print(
        f"[done] Mined {len(verified)} unique M1-verified Apple dyld_shared_cache leaves in {time.perf_counter()-t0:.1f}s -> {args.out}\n"
        f"       splits={by_sp} | static_constant_time={ct_cnt}/{len(verified)} | crypto_dylibs={crypto_cnt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
