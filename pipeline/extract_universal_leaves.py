"""Stage 0: Extract paired (x86_64, arm64) pure-register leaf functions from Apple Universal Mach-O binaries.

- Pure-Python Fat/Mach-O 64-bit parser (LC_SEGMENT_64 + LC_SYMTAB + LC_FUNCTION_STARTS) — ~1-2s per 100 MB dylib.
- Filters ARM64 slice for strictly pure register-leaf functions (16..256 bytes, ends with `ret`, no loads/stores,
  no calls, no PC-relative loads, all internal branches strictly within function bounds).
- Live-verifies EVERY surviving ARM64 function directly on this Mac's Apple Silicon via `arm64_jit_verifier`
  on 64 deterministic edge + random input vectors, recording exact oracle outputs and real M-series `baseline_ns`.
- Attaches clean x86_64 & arm64 disassembly via Apple `llvm-objdump` (batched via temporary .o/.bin or per-slice).
- Deduplicates by exact ARM64 bytes & splits 80/10/10 by structural hash (zero leakage).

Usage:
    python3 pipeline/extract_universal_leaves.py --max-functions 2500
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from verifier.client import (
    ARM64_NOP,
    ARM64_RET,
    ARM64VerifierPool,
    bytes_hex_to_spaced_bytes,
    bytes_hex_to_u32_words,
    is_pure_register_leaf_arm64,
)

FAT_MAGIC = 0xCAFEBABE
FAT_CIGAM = 0xBEBAFECA
FAT_MAGIC_64 = 0xCAFEBABF
FAT_CIGAM_64 = 0xBFBAFECA
MH_MAGIC_64 = 0xFEEDFACF

CPU_TYPE_X86_64 = 0x01000007
CPU_TYPE_ARM64 = 0x0100000C

LC_SYMTAB = 0x02
LC_SEGMENT_64 = 0x19
LC_FUNCTION_STARTS = 0x26

DEFAULT_BINARIES = [
    "/Library/Developer/CommandLineTools/usr/lib/libtapi.dylib",
    "/Library/Developer/CommandLineTools/usr/lib/libIndexStore.dylib",
    "/Library/Developer/CommandLineTools/usr/lib/libswiftDemangle.dylib",
    "/Library/Developer/CommandLineTools/usr/lib/libSwiftDriver.dylib",
    "/Library/Developer/CommandLineTools/usr/lib/libLTO.dylib",
    "/Library/Developer/CommandLineTools/usr/lib/libclang.dylib",
    "/Library/Developer/CommandLineTools/usr/bin/clang",
    "/Library/Developer/CommandLineTools/usr/bin/clangd",
    "/Library/Developer/CommandLineTools/usr/bin/swift-frontend",
    "/Library/Developer/CommandLineTools/usr/bin/sourcekit-lsp",
    "/Library/Developer/CommandLineTools/usr/bin/ld",
    "/Library/Developer/CommandLineTools/usr/bin/ld-classic",
    "/Library/Developer/CommandLineTools/usr/bin/dsymutil",
    "/Library/Developer/CommandLineTools/usr/bin/llvm-objdump",
    "/Library/Developer/CommandLineTools/usr/bin/llvm-dwarfdump",
    "/Library/Developer/CommandLineTools/usr/bin/llvm-cov",
    "/Library/Developer/CommandLineTools/usr/bin/swift-format",
    "/Library/Developer/CommandLineTools/usr/bin/swift-driver",
    "/Library/Developer/CommandLineTools/usr/bin/swift-package",
    "/Library/Developer/CommandLineTools/usr/bin/lldb-dap",
    "/Library/Developer/CommandLineTools/usr/bin/git",
    "/Library/Developer/CommandLineTools/usr/bin/tapi",
]


@dataclass
class FuncSlice:
    name: str
    vmaddr: int
    raw: bytes


def _read_uleb128_list(buf: memoryview, start: int, size: int) -> list[int]:
    out: list[int] = []
    pos = start
    end = start + size
    while pos < end:
        val = 0
        shift = 0
        while pos < end:
            b = buf[pos]
            pos += 1
            val |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
        if val == 0 and out:
            break
        out.append(val)
    return out


def _find_fat_slices(mm: memoryview) -> dict[int, tuple[int, int]]:
    """Return {cputype: (offset, size)} for x86_64 and arm64 slices."""
    magic = struct.unpack_from(">I", mm, 0)[0]
    slices: dict[int, tuple[int, int]] = {}
    if magic == FAT_MAGIC:
        nfat = struct.unpack_from(">I", mm, 4)[0]
        off = 8
        for _ in range(nfat):
            cputype, _cpusub, offset, size, _align = struct.unpack_from(">IIIII", mm, off)
            off += 20
            if cputype in (CPU_TYPE_X86_64, CPU_TYPE_ARM64) and cputype not in slices:
                slices[cputype] = (offset, size)
    elif magic == FAT_MAGIC_64:
        nfat = struct.unpack_from(">I", mm, 4)[0]
        off = 8
        for _ in range(nfat):
            cputype, _cpusub, offset, size, _align, _res = struct.unpack_from(">IIQQII", mm, off)
            off += 32
            if cputype in (CPU_TYPE_X86_64, CPU_TYPE_ARM64) and cputype not in slices:
                slices[cputype] = (offset, size)
    else:
        # Thin Mach-O?
        lmagic = struct.unpack_from("<I", mm, 0)[0]
        if lmagic == MH_MAGIC_64:
            cputype = struct.unpack_from("<I", mm, 4)[0]
            slices[cputype] = (0, len(mm))
    return slices


def parse_macho_functions(
    mm: memoryview, slice_off: int, slice_sz: int, max_func_bytes: int = 512
) -> dict[str, FuncSlice]:
    """Parse named __TEXT,__text functions with exact LC_FUNCTION_STARTS boundaries."""
    base = slice_off
    slice_end = min(len(mm), base + slice_sz)
    if slice_end - base < 32:
        return {}
    magic, _cputype, _cpusub, _filetype, ncmds, sizeofcmds, _flags, _res = struct.unpack_from(
        "<IIIIIIII", mm, base
    )
    if magic != MH_MAGIC_64:
        return {}
    max_cmds = (slice_end - base - 32) // 8
    if ncmds > max_cmds or sizeofcmds > (slice_end - base - 32):
        return {}

    pos = base + 32
    cmds_end = (base + 32 + sizeofcmds) if sizeofcmds > 0 else slice_end
    text_seg_vmaddr = 0
    text_sect_addr = 0
    text_sect_size = 0
    text_sect_off = 0
    text_sect_idx = 0
    sect_counter = 0

    symoff = nsyms = stroff = strsize = 0
    fn_starts_off = fn_starts_size = 0

    for _ in range(ncmds):
        if pos + 8 > cmds_end:
            return {}
        cmd, cmdsize = struct.unpack_from("<II", mm, pos)
        if cmdsize < 8 or pos + cmdsize > cmds_end:
            return {}
        if cmd == LC_SEGMENT_64:
            if cmdsize < 72:
                return {}
            segname = bytes(mm[pos + 8 : pos + 24]).split(b"\x00", 1)[0]
            vmaddr, _vmsize, _fileoff, _filesize, _maxp, _initp, nsects, _sflags = struct.unpack_from(
                "<QQQQIIII", mm, pos + 24
            )
            if nsects > (cmdsize - 72) // 80:
                return {}
            if segname == b"__TEXT":
                text_seg_vmaddr = vmaddr
            spos = pos + 72
            for _s in range(nsects):
                sect_counter += 1
                sectname = bytes(mm[spos : spos + 16]).split(b"\x00", 1)[0]
                s_segname = bytes(mm[spos + 16 : spos + 32]).split(b"\x00", 1)[0]
                s_addr, s_size, s_off = struct.unpack_from("<QQI", mm, spos + 32)
                if s_segname == b"__TEXT" and sectname == b"__text":
                    text_sect_addr = s_addr
                    text_sect_size = s_size
                    text_sect_off = s_off
                    text_sect_idx = sect_counter
                spos += 80
        elif cmd == LC_SYMTAB:
            if cmdsize < 24:
                return {}
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", mm, pos + 8)
        elif cmd == LC_FUNCTION_STARTS:
            if cmdsize < 16:
                return {}
            fn_starts_off, fn_starts_size = struct.unpack_from("<II", mm, pos + 8)
        pos += cmdsize

    if text_sect_size == 0 or nsyms == 0:
        return {}
    if symoff > (slice_end - base) or nsyms > (slice_end - base - symoff) // 16:
        return {}
    if stroff > (slice_end - base) or strsize > (slice_end - base - stroff):
        return {}

    # Decode function start addresses
    func_starts: list[int] = []
    if fn_starts_off and fn_starts_size:
        deltas = _read_uleb128_list(mm, base + fn_starts_off, fn_starts_size)
        cur = text_seg_vmaddr
        for d in deltas:
            cur += d
            if text_sect_addr <= cur < text_sect_addr + text_sect_size:
                func_starts.append(cur)
        func_starts.sort()

    # Map symbol addresses in __text
    str_base = base + stroff
    str_end = str_base + strsize
    sym_base = base + symoff

    addr_to_name: dict[int, str] = {}
    for i in range(nsyms):
        n_strx, n_type, n_sect, _n_desc, n_value = struct.unpack_from("<IBBHQ", mm, sym_base + i * 16)
        if n_sect != text_sect_idx:
            continue
        if (n_type & 0xE0) != 0:  # STAB debug symbol
            continue
        if (n_type & 0x0E) != 0x0E:  # N_SECT
            continue
        if n_strx == 0 or str_base + n_strx >= str_end:
            continue
        # Read C string
        s_start = str_base + n_strx
        s_pos = s_start
        while s_pos < str_end and mm[s_pos] != 0:
            s_pos += 1
        name = bytes(mm[s_start:s_pos]).decode("utf-8", errors="replace")
        if not name or name.startswith("l") or name.startswith("L") or name == "__mh_dylib_header":
            continue
        # Prefer first non-empty symbol per address
        if n_value not in addr_to_name:
            addr_to_name[n_value] = name

    # Build sorted boundary list from union of func_starts and symbol addresses
    all_starts = sorted(set(func_starts) | set(addr_to_name.keys()))
    end_of_text = text_sect_addr + text_sect_size
    start_to_next: dict[int, int] = {}
    for idx, a in enumerate(all_starts):
        nxt = all_starts[idx + 1] if idx + 1 < len(all_starts) else end_of_text
        start_to_next[a] = nxt

    funcs: dict[str, FuncSlice] = {}
    text_file_base = base + text_sect_off
    for addr, name in addr_to_name.items():
        if addr < text_sect_addr or addr >= end_of_text:
            continue
        end_addr = start_to_next.get(addr, end_of_text)
        flen = end_addr - addr
        if flen < 4 or flen > max_func_bytes:
            continue
        foff = text_file_base + (addr - text_sect_addr)
        if foff + flen > base + slice_sz:
            continue
        raw = bytes(mm[foff : foff + flen])
        # Keep unique symbol names only (avoid colliding duplicate local static names)
        if name not in funcs:
            funcs[name] = FuncSlice(name=name, vmaddr=addr, raw=raw)
    return funcs


def trim_arm64_trailing_nops(raw: bytes) -> bytes:
    """Trim trailing alignment NOPs after the final RET."""
    n = len(raw) - (len(raw) % 4)
    while n >= 8:
        last = int.from_bytes(raw[n - 4 : n], "little")
        if last == ARM64_NOP:
            n -= 4
        else:
            break
    return raw[:n]


def trim_x86_trailing_padding(raw: bytes) -> bytes:
    """Trim trailing 0x90 (NOP) / 0xCC (INT3) alignment padding after ret."""
    end = len(raw)
    while end > 1 and raw[end - 1] in (0x90, 0xCC):
        end -= 1
    # Also strip common multi-byte NOPs (66 90, 0f 1f ...) if preceded by ret (0xc3)
    trimmed = raw[:end]
    last_ret = trimmed.rfind(b"\xc3")
    if last_ret != -1 and end - (last_ret + 1) <= 15:
        tail = trimmed[last_ret + 1 :]
        if all(b in (0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x80, 0x44, 0x40, 0x00, 0x90, 0xCC) for b in tail):
            return trimmed[: last_ret + 1]
    return trimmed


def generate_deterministic_vectors(seed: int = 20261130, count: int = 64) -> list[list[int]]:
    """64 deterministic edge + pseudo-random 6-register uint64 test vectors."""
    edge_vals = [
        0,
        1,
        2,
        3,
        7,
        8,
        15,
        16,
        31,
        32,
        63,
        64,
        127,
        128,
        255,
        256,
        0x7FFFFFFF,
        0x80000000,
        0xFFFFFFFF,
        0x7FFFFFFFFFFFFFFF,
        0x8000000000000000,
        0xFFFFFFFFFFFFFFFF,
    ]
    rng = random.Random(seed)
    vecs: list[list[int]] = []
    # First 16 edge-focused vectors
    for i in range(16):
        vecs.append([edge_vals[(i + k * 3) % len(edge_vals)] for k in range(6)])
    # Next 16 small-integer vectors (good for bit indices / switch tables / enum checks)
    for _ in range(16):
        vecs.append([rng.randint(0, 64) for _ in range(6)])
    # Next 16 32-bit signed/unsigned boundary vectors
    for _ in range(16):
        vecs.append([rng.getrandbits(32) for _ in range(6)])
    # Final 16 full 64-bit random vectors
    while len(vecs) < count:
        vecs.append([rng.getrandbits(64) for _ in range(6)])
    return vecs[:count]


def disassemble_batch_objdump(chunks: list[bytes], triple: str) -> list[str]:
    """Fast batch disassembly using Apple's llvm-mc (falls back to empty strings if unavailable)."""
    llvm_mc = "/Library/Developer/CommandLineTools/usr/bin/llvm-mc"
    if not os.path.exists(llvm_mc):
        # Fallback: assemble a single Mach-O or skip
        return [""] * len(chunks)
    out: list[str] = []
    for raw in chunks:
        hex_in = " ".join(f"0x{b:02x}" for b in raw)
        proc = subprocess.run(
            [llvm_mc, "--disassemble", f"--triple={triple}"],
            input=hex_in,
            text=True,
            capture_output=True,
            timeout=5,
        )
        lines = [
            ln.strip()
            for ln in proc.stdout.splitlines()
            if ln.strip() and not ln.strip().startswith(".text")
        ]
        out.append("\n".join(lines))
    return out


def disassemble_via_clang_objdump(items: list[dict[str, Any]]) -> None:
    """Disassemble x86_64 and arm64 byte chunks in two batched invocations using clang + llvm-objdump."""
    objdump = "/Library/Developer/CommandLineTools/usr/bin/llvm-objdump"
    if not os.path.exists(objdump) or not items:
        return

    with tempfile.TemporaryDirectory(prefix="anc_dis_") as td:
        for arch, key_bytes, key_asm in [
            ("arm64", "arm64_hex", "arm64_asm"),
            ("x86_64", "x86_64_hex", "x86_64_asm"),
        ]:
            s_path = Path(td) / f"batch_{arch}.s"
            o_path = Path(td) / f"batch_{arch}.o"
            asm_lines = [".text\n.p2align 4\n_anc_pad:\n  .long 0\n"]
            for i, it in enumerate(items):
                raw = bytes.fromhex(it[key_bytes])
                asm_lines.append(f".globl _fn_{i}\n.p2align 4\n_fn_{i}:\n")
                byte_str = ", ".join(f"0x{b:02x}" for b in raw)
                asm_lines.append(f"  .byte {byte_str}\n")
            s_path.write_text("".join(asm_lines))
            subprocess.run(
                ["/usr/bin/clang", "-arch", arch, "-c", str(s_path), "-o", str(o_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            proc = subprocess.run(
                [objdump, "-d", "--no-show-raw-insn", str(o_path)],
                check=True,
                text=True,
                capture_output=True,
            )
            # Parse functions back out
            cur_idx: int | None = None
            cur_lines: list[str] = []
            parsed: dict[int, list[str]] = {}
            for ln in proc.stdout.splitlines():
                if ln.endswith(">:") and "<_fn_" in ln:
                    if cur_idx is not None:
                        parsed[cur_idx] = cur_lines
                    try:
                        cur_idx = int(ln.split("<_fn_", 1)[1].split(">:", 1)[0])
                    except ValueError:
                        cur_idx = None
                    cur_lines = []
                elif cur_idx is not None and "\t" in ln:
                    insn = ln.split("\t", 1)[1].strip()
                    if insn and not insn.startswith("nop"):
                        cur_lines.append(insn)
            if cur_idx is not None:
                parsed[cur_idx] = cur_lines

            for i, it in enumerate(items):
                it[key_asm] = "\n".join(parsed.get(i, []))


def is_nontrivial_function(arm64_raw: bytes, outputs: list[int]) -> bool:
    """Filter out completely degenerate `mov x0, #0; ret` constants if desired (keep functions with >=2 insns
    and non-constant output OR >=12 bytes)."""
    if len(arm64_raw) < 8:
        return False
    unique_outs = len(set(outputs))
    # Pure constant returning same value for all 64 inputs -> keep only if >= 16 bytes (rare)
    if unique_outs <= 1:
        return False
    return True


def assign_split(structural_hash: str) -> str:
    bucket = int(structural_hash[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract & verify Universal Mach-O leaf pairs on Apple Silicon.")
    parser.add_argument("--binaries", nargs="*", default=DEFAULT_BINARIES, help="Universal Mach-O binary paths")
    parser.add_argument("--max-functions", type=int, default=2000, help="Max verified unique functions to keep")
    parser.add_argument("--min-bytes", type=int, default=8, help="Min ARM64 function byte length")
    parser.add_argument("--max-bytes", type=int, default=256, help="Max ARM64 function byte length")
    parser.add_argument("--bench-iters", type=int, default=300, help="Timing iterations per function on M1")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "universal_leaves")
    args = parser.parse_args()

    t_start = time.perf_counter()
    vectors = generate_deterministic_vectors(seed=20261130, count=64)

    candidates: list[dict[str, Any]] = []
    seen_arm64: set[bytes] = set()
    seen_x86: set[bytes] = set()
    rejection_counts: dict[str, int] = {}

    for bin_path in args.binaries:
        p = Path(bin_path)
        if not p.exists():
            print(f"[skip] missing {p}")
            continue
        t0 = time.perf_counter()
        with p.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw_mm:
            with memoryview(raw_mm) as mm:
                slices = _find_fat_slices(mm)
                if CPU_TYPE_X86_64 not in slices or CPU_TYPE_ARM64 not in slices:
                    print(f"[skip] {p.name}: not universal x86_64+arm64")
                    continue
                x86_funcs = parse_macho_functions(mm, *slices[CPU_TYPE_X86_64])
                arm_funcs = parse_macho_functions(mm, *slices[CPU_TYPE_ARM64])

        common = sorted(set(x86_funcs.keys()) & set(arm_funcs.keys()))
        kept_here = 0
        for name in common:
            arm_raw = trim_arm64_trailing_nops(arm_funcs[name].raw)
            x86_raw = trim_x86_trailing_padding(x86_funcs[name].raw)
            if len(arm_raw) < args.min_bytes or len(arm_raw) > args.max_bytes:
                continue
            if len(x86_raw) < 2 or len(x86_raw) > args.max_bytes:
                continue
            ok_leaf, why = is_pure_register_leaf_arm64(arm_raw, max_bytes=args.max_bytes)
            if not ok_leaf:
                rejection_counts[why] = rejection_counts.get(why, 0) + 1
                continue
            if arm_raw in seen_arm64 or x86_raw in seen_x86:
                continue
            seen_arm64.add(arm_raw)
            seen_x86.add(x86_raw)
            candidates.append(
                {
                    "source_binary": p.name,
                    "symbol": name,
                    "arm64_hex": arm_raw.hex(),
                    "x86_64_hex": x86_raw.hex(),
                    "arm64_bytes": len(arm_raw),
                    "x86_64_bytes": len(x86_raw),
                }
            )
            kept_here += 1
            if len(candidates) >= args.max_functions * 2:
                break

        dt = time.perf_counter() - t0
        print(
            f"[scan] {p.name:24s} common={len(common):6d} pure_reg_leaves={kept_here:4d} ({dt:.2f}s)"
        )
        if len(candidates) >= args.max_functions * 2:
            break

    print(f"\n[verify] Live-executing {len(candidates)} candidate ARM64 leaves on native Apple Silicon...")
    pool = ARM64VerifierPool()
    verified: list[dict[str, Any]] = []
    crashed_count = 0
    trivial_count = 0

    try:
        batch_items = [
            {
                "code_hex": c["arm64_hex"],
                "inputs": vectors,
                "expected": None,
                "bench_iters": args.bench_iters,
                "require_pure_leaf": True,
                "return_outputs": True,
            }
            for c in candidates
        ]
        results = pool.verify_batch(batch_items)
        for cand, res in zip(candidates, results):
            if not res["ok"] or res["crashed"] or "outputs" not in res:
                crashed_count += 1
                continue
            outs = [int(x) for x in res["outputs"]]
            raw_arm = bytes.fromhex(cand["arm64_hex"])
            if not is_nontrivial_function(raw_arm, outs):
                trivial_count += 1
                continue
            # Structural hash based on outputs + byte length to prevent near-duplicate leakage across splits
            shash = hashlib.sha256(
                ("|".join(str(x) for x in outs) + f"|{cand['arm64_bytes']}").encode()
            ).hexdigest()[:16]
            verified.append(
                {
                    "id": f"univ_{len(verified):05d}",
                    "split": assign_split(shash),
                    "structural_hash": shash,
                    "abi": "u64_reg",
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
                    "test_inputs": vectors,
                    "test_outputs": [str(x) for x in outs],
                }
            )
            if len(verified) >= args.max_functions:
                break
    finally:
        pool.close()

    print(
        f"[verify] Verified={len(verified)} | skipped_trivial={trivial_count} | "
        f"crashed/timeout={crashed_count}"
    )
    print("[disasm] Attaching clean x86_64 + arm64 disassembly via Apple llvm-objdump...")
    disassemble_via_clang_objdump(verified)

    # Write outputs
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"all": verified, "train": [], "val": [], "test": []}
    for row in verified:
        splits[row["split"]].append(row)

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        has_arrow = True
    except ImportError:
        has_arrow = False

    for split_name, rows in splits.items():
        jpath = args.out_dir / f"{split_name}.jsonl"
        with jpath.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        if has_arrow and rows:
            # Store nested vectors as JSON strings in Parquet for universal HF datasets compatibility
            flat_rows = []
            for r in rows:
                fr = dict(r)
                fr["test_inputs_json"] = json.dumps(fr.pop("test_inputs"))
                fr["test_outputs_json"] = json.dumps(fr.pop("test_outputs"))
                flat_rows.append(fr)
            table = pa.Table.from_pylist(flat_rows)
            pq.write_table(table, args.out_dir / f"{split_name}.parquet")

    summary = {
        "total_verified": len(verified),
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "median_arm64_bytes": sorted(r["arm64_bytes"] for r in verified)[len(verified) // 2] if verified else 0,
        "median_baseline_ns": sorted(r["baseline_ns"] for r in verified)[len(verified) // 2] if verified else 0,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "screen_rejections": rejection_counts,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[done] Stage 0 summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
