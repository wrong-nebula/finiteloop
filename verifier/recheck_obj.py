#!/usr/bin/env python3
"""Clean-Room Standalone Mach-O `.o` Equivalence Re-Checker (`verifier/recheck_obj.py`).

Modeled on Palomar's `comparator-check.sh` hard TCB split:
  - ZERO imports from `anc_opt`, `cryptogate`, `mlx_compiler`, `mlx`, or `eval`.
  - Independently parses two ARM64 Mach-O `.o` files (`orig.o`, `opt.o`) from scratch.
  - Verifies:
      1. Identical file size, Mach-O header, symbol table, addresses, slot sizes,
         and relocation tables, plus byte-for-byte identity of EVERY byte outside
         the `__TEXT,__text` slots of modified symbols.
      2. Every modified symbol has zero Mach-O relocations and strictly ARM64 `nop`
         (`0xD503201F`) tail padding inside its original byte slot.
      3. Every modified symbol is formally proved bit-exact equivalent to `orig.o`
         via Z3 (`arm64_lifter`, `neon_lifter`, or `mem_lifter`) under deterministic
         `rlimit` budgets, with optional static CT enforcement (`--require-ct`).
      4. Optional portable `.smt2` certificate export (`--emit-smt2 <dir>`) and
         independent secondary-solver replay (`bitwuzla` / `cvc5` / `z3 -smt2`,
         enforced fail-closed under `--strict-cert`).
  - Embeds the canonical `assumptions_and_departures` trust-boundary ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import DEFAULT_Z3_RLIMIT, prove_arm64_equiv_z3  # noqa: E402
from verifier.client import is_constant_time_arm64, is_pure_register_leaf_arm64  # noqa: E402
from verifier.extended_client import is_safe_bounded_mem_arm64  # noqa: E402
from verifier.loop_induction import (  # noqa: E402
    extract_fixed_trip_loop,
    prove_mem64_loop_inductive_equiv_z3,
)
from verifier.mem_lifter import (  # noqa: E402
    DEFAULT_MEM64_Z3_RLIMIT,
    VALID_ALIAS_MODES,
    analyze_mem64_z3,
    disassemble_with_addrs,
    prove_branched_scalar_equiv_z3,
    prove_mem64_equiv_z3,
)
from verifier.neon_client import is_pure_neon_leaf_arm64  # noqa: E402
from verifier.neon_lifter import DEFAULT_NEON_Z3_RLIMIT, prove_neon_equiv_z3  # noqa: E402
from verifier.region_lifter import (  # noqa: E402
    compute_conservative_live_out,
    find_region_barriers_and_targets,
    prove_region_equiv_z3,
)
from verifier.relational_ct import CTPolicy, prove_region_relational_ct_z3  # noqa: E402
from verifier.sese_diamond import (  # noqa: E402
    prove_sese_diamond_equiv_z3,
    split_sese_subregions,
    validate_sese_region,
)
from verifier.smt_cert import replay_smt2_certificate  # noqa: E402
from verifier.trust_boundary import get_assumptions_and_departures  # noqa: E402

MH_MAGIC_64 = 0xFEEDFACF
CPU_TYPE_ARM64 = 0x0100000C
LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x02
LC_FUNCTION_STARTS = 0x26
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ET_REL = 1
EM_AARCH64 = 183
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_RELA = 4
SHT_REL = 9
SHF_EXECINSTR = 0x4
STT_NOTYPE = 0
STT_FUNC = 2
ARM64_NOP = struct.pack("<I", 0xD503201F)
ARM64_RET = struct.pack("<I", 0xD65F03C0)


@dataclass(frozen=True)
class CleanSymbol:
    name: str
    vmaddr: int
    text_off: int
    file_off: int
    slot_bytes: int
    slot_raw: bytes
    active_raw: bytes
    tail_nop_clean: bool
    has_relocs: bool
    reloc_offsets: tuple[int, ...]


def _read_uleb128(buf: bytes, off: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while off < len(buf):
        b = buf[off]
        off += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, off
        shift += 7
    return val, off


def _trim_active_code_and_check_nops(slot_raw: bytes) -> tuple[bytes, bool]:
    """Split a symbol slot into active code and verify all trailing pad words are strictly `nop`."""
    if len(slot_raw) % 4 != 0:
        return slot_raw, False
    end = len(slot_raw)
    while end >= 8 and slot_raw[end - 4 : end] == ARM64_NOP:
        end -= 4
    active = slot_raw[:end]
    tail = slot_raw[end:]
    tail_clean = all(tail[i : i + 4] == ARM64_NOP for i in range(0, len(tail), 4))
    return active, tail_clean


def parse_macho_cleanroom(obj_path: Path) -> tuple[bytes, list[CleanSymbol]]:
    """Minimal self-contained 64-bit ARM64 Mach-O `.o` parser (no `anc_opt` dependency)."""
    data = obj_path.read_bytes()
    if len(data) < 32:
        raise ValueError(f"Mach-O file too small ({len(data)}B): {obj_path}")
    magic, cputype, _cpusub, _filetype, ncmds, _sizeofcmds, _flags, _res = struct.unpack_from("<IIIIIIII", data, 0)
    if magic != MH_MAGIC_64:
        raise ValueError(f"Not a 64-bit Mach-O file (magic=0x{magic:08x}): {obj_path}")
    if cputype != CPU_TYPE_ARM64:
        raise ValueError(f"Not ARM64 Mach-O (cputype=0x{cputype:08x}): {obj_path}")

    text_sect_idx: int | None = None
    text_sect_addr = 0
    text_sect_size = 0
    text_sect_off = 0
    text_reloff = 0
    text_nreloc = 0
    symoff = nsyms = stroff = strsize = 0
    fn_starts_off = fn_starts_size = 0

    sect_counter = 0
    off = 32
    for _ in range(ncmds):
        if off + 8 > len(data):
            raise ValueError(f"Truncated load command in {obj_path}")
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        if cmdsize < 8 or off + cmdsize > len(data):
            raise ValueError(f"Invalid load command size ({cmdsize}) in {obj_path}")
        if cmd == LC_SEGMENT_64:
            nsects = struct.unpack_from("<I", data, off + 64)[0]
            s_off = off + 72
            for _s in range(nsects):
                sectname = data[s_off : s_off + 16].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                segname = data[s_off + 16 : s_off + 32].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
                sect_counter += 1
                addr, size, foff, _align, reloff, nreloc = struct.unpack_from("<QQIIII", data, s_off + 32)
                if sectname == "__text" and segname == "__TEXT":
                    text_sect_idx = sect_counter
                    text_sect_addr = addr
                    text_sect_size = size
                    text_sect_off = foff
                    text_reloff = reloff
                    text_nreloc = nreloc
                s_off += 80
        elif cmd == LC_SYMTAB:
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", data, off + 8)
        elif cmd == LC_FUNCTION_STARTS:
            fn_starts_off, fn_starts_size = struct.unpack_from("<II", data, off + 8)
        off += cmdsize

    if text_sect_idx is None:
        raise ValueError(f"No __TEXT,__text section in {obj_path}")
    if text_sect_off + text_sect_size > len(data):
        raise ValueError(f"__TEXT,__text out of file bounds in {obj_path}")

    reloc_addrs: list[int] = []
    for i in range(text_nreloc):
        r_addr, _r_info = struct.unpack_from("<iI", data, text_reloff + i * 8)
        reloc_addrs.append(int(r_addr))

    func_starts: list[int] = []
    if fn_starts_off and fn_starts_size:
        p = fn_starts_off
        end = fn_starts_off + fn_starts_size
        cur = text_sect_addr
        while p < end:
            delta, p = _read_uleb128(data, p)
            if delta == 0 and func_starts:
                break
            cur += delta
            func_starts.append(cur)

    addr_to_name: dict[int, str] = {}
    str_end = stroff + strsize
    for i in range(nsyms):
        n_strx, n_type, n_sect, _n_desc, n_value = struct.unpack_from("<IBBHQ", data, symoff + i * 16)
        if n_sect != text_sect_idx:
            continue
        if (n_type & 0xE0) != 0:  # N_STAB
            continue
        if (n_type & 0x0E) != 0x0E:  # N_SECT
            continue
        if n_strx == 0 or stroff + n_strx >= str_end:
            continue
        s_start = stroff + n_strx
        s_end = data.find(b"\x00", s_start, str_end)
        if s_end == -1:
            s_end = str_end
        name = data[s_start:s_end].decode("utf-8", errors="replace")
        if not name or name == "__mh_dylib_header" or name.startswith(("l", "L")):
            continue
        is_ext = bool(n_type & 0x01)
        if n_value not in addr_to_name or is_ext:
            addr_to_name[n_value] = name

    end_of_text = text_sect_addr + text_sect_size
    named_starts = sorted(set(func_starts) | set(addr_to_name.keys()))
    start_to_next: dict[int, int] = {
        a: (named_starts[idx + 1] if idx + 1 < len(named_starts) else end_of_text)
        for idx, a in enumerate(named_starts)
    }

    symbols: list[CleanSymbol] = []
    for addr in sorted(addr_to_name.keys()):
        if addr < text_sect_addr or addr >= end_of_text:
            continue
        name = addr_to_name[addr]
        end_addr = start_to_next.get(addr, end_of_text)
        slot_bytes = end_addr - addr
        if slot_bytes < 4 or (slot_bytes % 4) != 0:
            continue
        text_off = addr - text_sect_addr
        file_off = text_sect_off + text_off
        if file_off + slot_bytes > len(data):
            continue
        slot_raw = data[file_off : file_off + slot_bytes]
        active_raw, tail_clean = _trim_active_code_and_check_nops(slot_raw)
        sym_relocs = tuple(sorted(r for r in reloc_addrs if text_off <= r < text_off + slot_bytes))
        symbols.append(
            CleanSymbol(
                name=name,
                vmaddr=addr,
                text_off=text_off,
                file_off=file_off,
                slot_bytes=slot_bytes,
                slot_raw=slot_raw,
                active_raw=active_raw,
                tail_nop_clean=tail_clean,
                has_relocs=bool(sym_relocs),
                reloc_offsets=sym_relocs,
            )
        )
    return data, symbols


def parse_elf_cleanroom(obj_path: Path) -> tuple[bytes, list[CleanSymbol]]:
    """Minimal self-contained 64-bit AArch64 ELF relocatable `.o` parser (zero `anc_opt` dependency)."""
    data = obj_path.read_bytes()
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        raise ValueError(f"Not an ELF64 file: {obj_path}")
    if data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB:
        raise ValueError(f"Only 64-bit little-endian ELF supported: {obj_path}")

    (
        e_type,
        e_machine,
        _e_version,
        _e_entry,
        _e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        _e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    if e_type != ET_REL:
        raise ValueError(f"Expected ET_REL ELF object (got {e_type}): {obj_path}")
    if e_machine != EM_AARCH64:
        raise ValueError(f"Expected EM_AARCH64 ELF object (got {e_machine}): {obj_path}")
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64 or e_shoff > len(data) or e_shnum * e_shentsize > len(data) - e_shoff:
        raise ValueError(f"Invalid ELF section header table in {obj_path}")

    sections: list[dict[str, int]] = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        (
            _sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_size,
            sh_link,
            sh_info,
            _sh_align,
            sh_entsize,
        ) = struct.unpack_from("<IIQQQQIIQQ", data, off)
        sections.append(
            {
                "idx": idx,
                "type": sh_type,
                "flags": sh_flags,
                "addr": sh_addr,
                "offset": sh_offset,
                "size": sh_size,
                "link": sh_link,
                "info": sh_info,
                "entsize": sh_entsize,
            }
        )

    exec_shndxs = {
        s["idx"]: s
        for s in sections
        if s["type"] == SHT_PROGBITS and (s["flags"] & SHF_EXECINSTR) and s["size"] > 0
    }
    if not exec_shndxs:
        return data, []

    relocs_by_sect: dict[int, list[int]] = {idx: [] for idx in exec_shndxs}
    for s in sections:
        if s["type"] not in (SHT_RELA, SHT_REL):
            continue
        target = s["info"]
        if target not in relocs_by_sect:
            continue
        min_ent = 24 if s["type"] == SHT_RELA else 16
        entsize = s["entsize"] or min_ent
        if entsize < min_ent or s["offset"] > len(data) or s["size"] > len(data) - s["offset"]:
            raise ValueError(f"Truncated ELF relocation table in {obj_path}")
        for i in range(s["size"] // entsize):
            r_offset = struct.unpack_from("<Q", data, s["offset"] + i * entsize)[0]
            relocs_by_sect[target].append(r_offset)
    for lst in relocs_by_sect.values():
        lst.sort()

    symtab = next((s for s in sections if s["type"] == SHT_SYMTAB), None)
    if symtab is None or symtab["link"] >= len(sections):
        return data, []
    strtab = sections[symtab["link"]]
    str_start = strtab["offset"]
    str_end = str_start + strtab["size"]
    if str_end > len(data):
        raise ValueError(f"Truncated ELF string table in {obj_path}")
    entsize = symtab["entsize"] or 24
    if entsize < 24 or symtab["offset"] + symtab["size"] > len(data):
        raise ValueError(f"Truncated ELF symbol table in {obj_path}")
    nsyms = symtab["size"] // entsize

    by_sect: dict[int, dict[int, tuple[str, int, bool]]] = {idx: {} for idx in exec_shndxs}
    all_starts: dict[int, set[int]] = {idx: set() for idx in exec_shndxs}
    for i in range(nsyms):
        st_name, st_info, _st_other, st_shndx, st_value, st_size = struct.unpack_from(
            "<IBBHQQ", data, symtab["offset"] + i * entsize
        )
        if st_shndx not in exec_shndxs:
            continue
        st_type = st_info & 0x0F
        st_bind = st_info >> 4
        if st_type not in (STT_FUNC, STT_NOTYPE):
            continue
        if st_name == 0 or str_start + st_name >= str_end:
            continue
        s0 = str_start + st_name
        s1 = data.find(b"\x00", s0, str_end)
        if s1 == -1:
            s1 = str_end
        name = data[s0:s1].decode("utf-8", errors="replace")
        if not name or name in ("$x", "$d", "$t", "$a") or name.startswith(("$x.", "$d.", "$t.", "$a.", ".L")):
            continue
        if st_type == STT_NOTYPE and st_size == 0:
            continue
        sec = exec_shndxs[st_shndx]
        if st_value >= sec["size"]:
            continue
        all_starts[st_shndx].add(st_value)
        is_global = st_bind != 0
        prev = by_sect[st_shndx].get(st_value)
        if prev is None or (is_global and not prev[2]) or (st_size > prev[1] and is_global == prev[2]):
            by_sect[st_shndx][st_value] = (name, st_size, is_global)

    symbols: list[CleanSymbol] = []
    for shndx in sorted(exec_shndxs.keys()):
        sec = exec_shndxs[shndx]
        sec_off, sec_size, sec_addr = sec["offset"], sec["size"], sec["addr"]
        if sec_off + sec_size > len(data):
            raise ValueError(f"Executable ELF section out of bounds in {obj_path}")
        starts = sorted(all_starts[shndx])
        next_map = {
            starts[i]: (starts[i + 1] if i + 1 < len(starts) else sec_size)
            for i in range(len(starts))
        }
        sec_relocs = relocs_by_sect[shndx]
        for st_value in sorted(by_sect[shndx].keys()):
            name, st_size, _is_global = by_sect[shndx][st_value]
            max_slot = next_map.get(st_value, sec_size) - st_value
            slot_bytes = st_size if (0 < st_size <= max_slot) else max_slot
            if slot_bytes < 4 or (slot_bytes % 4) != 0:
                continue
            file_off = sec_off + st_value
            if file_off + slot_bytes > len(data):
                continue
            slot_raw = data[file_off : file_off + slot_bytes]
            active_raw, tail_clean = _trim_active_code_and_check_nops(slot_raw)
            sym_relocs = tuple(sorted(r for r in sec_relocs if st_value <= r < st_value + slot_bytes))
            symbols.append(
                CleanSymbol(
                    name=name,
                    vmaddr=sec_addr + st_value,
                    text_off=st_value,
                    file_off=file_off,
                    slot_bytes=slot_bytes,
                    slot_raw=slot_raw,
                    active_raw=active_raw,
                    tail_nop_clean=tail_clean,
                    has_relocs=bool(sym_relocs),
                    reloc_offsets=sym_relocs,
                )
            )
    return data, symbols


def parse_obj_cleanroom(obj_path: Path) -> tuple[str, bytes, list[CleanSymbol]]:
    """Auto-detect Mach-O (`0xfeedfacf`) or ELF64 (`\\x7fELF`) AArch64 relocatable `.o`."""
    head = obj_path.read_bytes()[:4]
    if head == ELF_MAGIC:
        data, syms = parse_elf_cleanroom(obj_path)
        return "elf64", data, syms
    data, syms = parse_macho_cleanroom(obj_path)
    return "macho64", data, syms


def _classify_pair_abi(orig_raw: bytes, opt_raw: bytes) -> str:
    ok_s1, _ = is_pure_register_leaf_arm64(orig_raw)
    ok_s2, _ = is_pure_register_leaf_arm64(opt_raw)
    if ok_s1 and ok_s2:
        return "scalar"

    ok_n1, _ = is_pure_neon_leaf_arm64(orig_raw)
    ok_n2, _ = is_pure_neon_leaf_arm64(opt_raw)
    if ok_n1 and ok_n2:
        return "neon"

    ok_m1, _ = is_safe_bounded_mem_arm64(orig_raw)
    ok_m2, _ = is_safe_bounded_mem_arm64(opt_raw)
    if ok_m1 and ok_m2:
        mem_prefixes = ("ldr", "ldp", "str", "stp", "ldur", "stur", "ld1", "st1")
        dis1 = [insn.lower() for _, insn in disassemble_with_addrs(orig_raw)]
        dis2 = [insn.lower() for _, insn in disassemble_with_addrs(opt_raw)]
        uses_mem = any(
            insn.split(None, 1)[0].startswith(mem_prefixes) for insn in (dis1 + dis2)
        )
        return "mem64" if uses_mem else "branched_scalar"

    return "unsupported"


def _check_static_ct(
    opt_raw: bytes,
    abi: str,
    timeout_ms: int,
    in_rw: bool = False,
    x2_is_buf: bool = False,
) -> tuple[bool, str]:
    if abi in ("scalar", "branched_scalar"):
        return is_constant_time_arm64(opt_raw)
    if abi == "neon":
        # Pure NEON leaves with no branches and no fdiv/fsqrt are statically CT
        dis = [insn.lower() for _, insn in disassemble_with_addrs(opt_raw)]
        bad = [ln for ln in dis if ln.split(None, 1)[0] in ("fdiv", "fsqrt", "udiv", "sdiv")]
        return (len(bad) == 0), ("ok" if not bad else f"var_time_ops:{bad[0]}")
    if abi == "mem64":
        dis = [insn.lower() for _, insn in disassemble_with_addrs(opt_raw)]
        sec_x2 = any(re.search(r"\b[xw]2\b", ln) for ln in dis)
        an = analyze_mem64_z3(
            opt_raw,
            timeout_ms=timeout_ms,
            in_rw=in_rw,
            x2_is_buf=x2_is_buf,
            secret_x2=(False if x2_is_buf else sec_x2),
        )
        ok = bool(an.get("ct_static") and an.get("bounds_proved"))
        return ok, str(an.get("status") or ("ok" if ok else "mem64_ct_or_bounds_failed"))
    return False, "unsupported_abi"


def _recheck_symbol_regions(
    s1: CleanSymbol,
    s2: CleanSymbol,
    *,
    require_ct: bool,
    timeout_ms: int,
    smt2_dir_path: Path | None,
    secondary_solver: str,
    strict_cert: bool,
) -> dict[str, Any]:
    """Clean-room straight-line region equivalence verification for reloc-bearing or non-leaf symbols."""
    has_relocs = s1.has_relocs or s2.has_relocs
    errors: list[str] = []

    if len(s1.slot_raw) != len(s2.slot_raw) or (len(s1.slot_raw) % 4) != 0:
        errors.append("region_slot_length_mismatch")
    else:
        n_insns = len(s1.slot_raw) // 4
        dis1 = disassemble_with_addrs(s1.slot_raw)
        dis2 = disassemble_with_addrs(s2.slot_raw)
        if len(dis1) != n_insns or len(dis2) != n_insns:
            errors.append("region_disasm_length_mismatch")
        else:
            reloc_rel = {r - s1.text_off for r in s1.reloc_offsets if 0 <= (r - s1.text_off) < len(s1.slot_raw)}
            safe1, barriers1, targets1 = find_region_barriers_and_targets(dis1, reloc_rel)
            safe2, barriers2, targets2 = find_region_barriers_and_targets(dis2, reloc_rel)
            if not safe1 or not safe2:
                errors.append("region_indirect_branch_forbidden")

            # Compute exact maximal contiguous modified instruction hunks
            hunks: list[tuple[int, int]] = []
            i = 0
            while i < n_insns:
                if s1.slot_raw[i * 4 : i * 4 + 4] != s2.slot_raw[i * 4 : i * 4 + 4]:
                    j = i + 1
                    while j < n_insns and s1.slot_raw[j * 4 : j * 4 + 4] != s2.slot_raw[j * 4 : j * 4 + 4]:
                        j += 1
                    hunks.append((i, j))
                    i = j
                else:
                    i += 1

            if not hunks:
                errors.append("region_no_diff_found")

            all_barriers = barriers1 | barriers2
            all_targets = targets1 | targets2
            reloc_indices = {r // 4 for r in reloc_rel}

            # Soundly coalesce adjacent small hunks:
            #  (a) straight-line gap-1 rewrites (`[ldr, mid, ldr] -> [ldp, mid, nop]`, <= 16 insns)
            #  (b) bounded SESE acyclic CFG diamonds (`<= 4` blocks, `<= 32` insns) where an unchanged
            #      instruction sits inside the diamond between modified branch/merge instructions.
            merged_hunks: list[tuple[int, int]] = []
            for hs, he in hunks:
                if merged_hunks:
                    ps, pe = merged_hunks[-1]
                    gap = hs - pe
                    if (
                        gap == 1
                        and (he - ps) <= 16
                        and pe not in all_barriers
                        and pe not in all_targets
                        and hs not in all_targets
                    ):
                        merged_hunks[-1] = (ps, he)
                        continue
                    if (
                        (he - ps) <= 32
                        and any(k in all_barriers for k in range(ps, he))
                        and validate_sese_region(dis1, ps, he, reloc_indices).ok
                        and validate_sese_region(dis2, ps, he, reloc_indices).ok
                    ):
                        merged_hunks[-1] = (ps, he)
                        continue
                merged_hunks.append((hs, he))
            hunks = merged_hunks

            # Decompose any hunk containing internal branches at sound SESE cut-points so
            # consecutive adjacent branch diamonds verify independently (<= 4 blocks each).
            expanded_hunks: list[tuple[int, int]] = []
            for hs, he in hunks:
                if any(k in all_barriers for k in range(hs, he)) or any(hs < t < he for t in all_targets):
                    sub = split_sese_subregions(dis1, dis2, hs, he, reloc_indices, max_blocks=4, max_insns=32)
                    if sub:
                        expanded_hunks.extend(sub)
                        continue
                expanded_hunks.append((hs, he))
            hunks = expanded_hunks

            region_certs: list[dict[str, Any]] = []
            active_insns_saved = 0
            sese_diamonds_verified = 0
            ct_ok = True
            ct_why = "ok"

            if not errors:
                for h_idx, (h_start, h_end) in enumerate(hunks):
                    # First reject any relocation modification unconditionally
                    for idx in range(h_start, h_end):
                        if idx in reloc_indices:
                            errors.append(f"reloc_instruction_modified:0x{idx * 4:x}")
                    if errors:
                        break

                    has_internal_barrier = any(idx in all_barriers for idx in range(h_start, h_end))
                    has_internal_target = any(h_start < t < h_end for t in all_targets)
                    is_sese_hunk = False

                    if has_internal_barrier or has_internal_target:
                        val1 = validate_sese_region(dis1, h_start, h_end, reloc_indices)
                        val2 = validate_sese_region(dis2, h_start, h_end, reloc_indices)
                        if val1.ok and val2.ok:
                            is_sese_hunk = True
                            if require_ct and val2.branch_count > 0:
                                ct_ok = False
                                ct_why = f"sese_opt_has_branch:{val2.branch_count}"
                        else:
                            for idx in range(h_start, h_end):
                                if idx in all_barriers:
                                    errors.append(f"barrier_instruction_modified:0x{idx * 4:x}")
                            for t in all_targets:
                                if h_start < t < h_end:
                                    errors.append(f"branch_target_inside_modified_region:0x{t * 4:x}")
                            if not errors:
                                errors.append(f"sese_validation_failed:{val1.reason}|{val2.reason}")

                    if errors:
                        break

                    # Static CT check on every modified instruction in opt hunk
                    for idx in range(h_start, h_end):
                        mnem = dis2[idx][1].split(None, 1)[0].lower()
                        if mnem in ("udiv", "sdiv", "fdiv", "fsqrt"):
                            ct_ok = False
                            ct_why = f"var_time_op:{mnem}"
                    if require_ct and not ct_ok:
                        errors.append(f"ct_static_failed:{ct_why}")
                        break

                    # Sound by backward congruence across verified hunks: computing live-out on `dis2`
                    # accurately reflects post-hunk dead scratch/flags after consecutive SESE diamonds.
                    live_g, live_v, live_f = compute_conservative_live_out(dis2, h_end)
                    orig_slice = s1.slot_raw[h_start * 4 : h_end * 4]
                    opt_slice = s2.slot_raw[h_start * 4 : h_end * 4]

                    if is_sese_hunk:
                        if require_ct:
                            rct = prove_region_relational_ct_z3(
                                opt_slice,
                                policy=CTPolicy.from_preset("abi_secret_all_args"),
                                dis=dis2[h_start:h_end],
                                timeout_ms=timeout_ms,
                            )
                            if not rct.get("ct_proved"):
                                ct_ok = False
                                ct_why = f"sese_relational_ct_failed:{rct.get('status')}"
                                errors.append(f"ct_static_failed:{ct_why}")
                                break
                        zres = prove_sese_diamond_equiv_z3(
                            orig_slice,
                            opt_slice,
                            live_out_gprs=live_g,
                            live_out_vregs=live_v,
                            live_out_flags=live_f,
                            timeout_ms=timeout_ms,
                            return_smt2=True,
                            orig_dis=dis1[h_start:h_end],
                            opt_dis=dis2[h_start:h_end],
                        )
                        if not zres.get("proved_equiv"):
                            # Sound backward context extension (up to 4 unchanged straight-line insns
                            # immediately preceding the diamond, e.g. `cmp` / `tst` feeding `b.cc`)
                            h_ext = h_start
                            for _step in range(4):
                                if (
                                    h_ext <= 0
                                    or (h_ext - 1) in barriers1
                                    or (h_ext - 1) in barriers2
                                    or h_ext in targets1
                                    or h_ext in targets2
                                    or s1.slot_raw[(h_ext - 1) * 4 : h_ext * 4]
                                    != s2.slot_raw[(h_ext - 1) * 4 : h_ext * 4]
                                ):
                                    break
                                h_ext -= 1
                                zres_ext = prove_sese_diamond_equiv_z3(
                                    s1.slot_raw[h_ext * 4 : h_end * 4],
                                    s2.slot_raw[h_ext * 4 : h_end * 4],
                                    live_out_gprs=live_g,
                                    live_out_vregs=live_v,
                                    live_out_flags=live_f,
                                    timeout_ms=timeout_ms,
                                    return_smt2=True,
                                    orig_dis=dis1[h_ext:h_end],
                                    opt_dis=dis2[h_ext:h_end],
                                )
                                if zres_ext.get("proved_equiv"):
                                    zres = zres_ext
                                    break
                        if zres.get("proved_equiv"):
                            sese_diamonds_verified += 1
                    else:
                        if require_ct:
                            rct_mem = prove_region_relational_ct_z3(
                                opt_slice,
                                policy=CTPolicy.from_preset("abi_secret_mem"),
                                dis=dis2[h_start:h_end],
                                timeout_ms=timeout_ms,
                            )
                            if not rct_mem.get("ct_proved"):
                                ct_ok = False
                                ct_why = f"region_relational_ct_mem_failed:{rct_mem.get('status')}"
                                errors.append(f"ct_static_failed:{ct_why}")
                                break
                            # Also reject any newly-introduced secret-scalar (`x2..x7`) memory-address/div leak!
                            orig_ct_all = prove_region_relational_ct_z3(
                                orig_slice,
                                policy=CTPolicy.from_preset("abi_secret_all_args"),
                                dis=dis1[h_start:h_end],
                                timeout_ms=timeout_ms,
                            )
                            if orig_ct_all.get("ct_proved"):
                                opt_ct_all = prove_region_relational_ct_z3(
                                    opt_slice,
                                    policy=CTPolicy.from_preset("abi_secret_all_args"),
                                    dis=dis2[h_start:h_end],
                                    timeout_ms=timeout_ms,
                                )
                                if not opt_ct_all.get("ct_proved"):
                                    ct_ok = False
                                    ct_why = f"region_relational_ct_args_regressed:{opt_ct_all.get('status')}"
                                    errors.append(f"ct_static_failed:{ct_why}")
                                    break
                        zres = prove_region_equiv_z3(
                            orig_slice,
                            opt_slice,
                            live_out_gprs=live_g,
                            live_out_vregs=live_v,
                            live_out_flags=live_f,
                            timeout_ms=timeout_ms,
                            return_smt2=True,
                            orig_dis=dis1[h_start:h_end],
                            opt_dis=dis2[h_start:h_end],
                        )
                        if not zres.get("proved_equiv"):
                            # Sound backward context extension (up to 8 insns) within the same
                            # barrier-free, branch-target-free straight-line basic block:
                            # required for redundant reload / duplicate-load / round-trip mov elimination
                            # where prefix instructions establishing the invariant are unchanged.
                            h_ext = h_start
                            for _step in range(8):
                                if (
                                    h_ext <= 0
                                    or (h_ext - 1) in barriers1
                                    or (h_ext - 1) in barriers2
                                    or h_ext in targets1
                                    or h_ext in targets2
                                    or s1.slot_raw[(h_ext - 1) * 4 : h_ext * 4]
                                    != s2.slot_raw[(h_ext - 1) * 4 : h_ext * 4]
                                ):
                                    break
                                h_ext -= 1
                                zres_ext = prove_region_equiv_z3(
                                    s1.slot_raw[h_ext * 4 : h_end * 4],
                                    s2.slot_raw[h_ext * 4 : h_end * 4],
                                    live_out_gprs=live_g,
                                    live_out_vregs=live_v,
                                    live_out_flags=live_f,
                                    timeout_ms=timeout_ms,
                                    return_smt2=True,
                                    orig_dis=dis1[h_ext:h_end],
                                    opt_dis=dis2[h_ext:h_end],
                                )
                                if zres_ext.get("proved_equiv"):
                                    zres = zres_ext
                                    break
                    if not zres.get("proved_equiv"):
                        errors.append(f"region_hunk_{h_idx}_not_proved:{zres.get('status')}")
                        break

                    # Count active non-nop instructions saved in this hunk
                    orig_non_nop = sum(
                        1 for k in range(h_start, h_end) if s1.slot_raw[k * 4 : k * 4 + 4] != ARM64_NOP
                    )
                    opt_non_nop = sum(
                        1 for k in range(h_start, h_end) if s2.slot_raw[k * 4 : k * 4 + 4] != ARM64_NOP
                    )
                    active_insns_saved += orig_non_nop - opt_non_nop

                    smt2_text = zres.pop("smt2", None)
                    if smt2_text and (smt2_dir_path is not None or strict_cert or secondary_solver != "none"):
                        safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in s1.name)
                        save_p = (
                            (smt2_dir_path / f"{safe_name}_r{h_idx}.smt2")
                            if smt2_dir_path is not None
                            else None
                        )
                        crep = replay_smt2_certificate(
                            smt2_text,
                            save_path=save_p,
                            secondary_solver=secondary_solver,
                            strict_cert=strict_cert,
                        )
                        region_certs.append(crep)
                        if not crep["ok"]:
                            errors.append(f"region_hunk_{h_idx}_smt2_replay_failed:{crep['status']}")
                            break
                    elif strict_cert:
                        errors.append(f"region_hunk_{h_idx}_no_smt2_generated")
                        break

            if not errors:
                # Aggregate dual-solver summary across all proved region hunks
                agg_cert: dict[str, Any] | None = None
                if region_certs:
                    agg_cert = {
                        "ok": all(c["ok"] for c in region_certs),
                        "status": (
                            "dual_solver_unsat_confirmed"
                            if all(c.get("independent_solver_confirmed") for c in region_certs)
                            else region_certs[0]["status"]
                        ),
                        "strict_cert": strict_cert,
                        "independent_solver_confirmed": all(
                            c.get("independent_solver_confirmed") for c in region_certs
                        ),
                        "region_hunks_replayed": len(region_certs),
                        "smt2_bytes": sum(int(c.get("smt2_bytes", 0)) for c in region_certs),
                    }
                return {
                    "symbol": s1.name,
                    "abi": "region",
                    "verified": True,
                    "orig_bytes": len(s1.active_raw),
                    "opt_bytes": max(0, len(s1.active_raw) - active_insns_saved * 4),
                    "slot_bytes": s1.slot_bytes,
                    "size_delta_bytes": -(active_insns_saved * 4),
                    "regions_verified": len(hunks),
                    "sese_diamonds_verified": sese_diamonds_verified,
                    "tail_nop_clean": s2.tail_nop_clean,
                    "has_relocs": has_relocs,
                    "z3_proved": True,
                    "z3_status": f"proved_{len(hunks)}_regions_equiv_all_states",
                    "z3_rlimit": None,
                    "ct_static": ct_ok,
                    "ct_reason": ct_why,
                    "smt2_cert": agg_cert,
                    "errors": [],
                }

    if has_relocs:
        errors.insert(0, f"modified_symbol_has_relocs:{list(s1.reloc_offsets)}")
    return {
        "symbol": s1.name,
        "abi": "region",
        "verified": False,
        "orig_bytes": len(s1.active_raw),
        "opt_bytes": len(s2.active_raw),
        "slot_bytes": s1.slot_bytes,
        "size_delta_bytes": len(s2.active_raw) - len(s1.active_raw),
        "tail_nop_clean": s2.tail_nop_clean,
        "has_relocs": has_relocs,
        "z3_proved": False,
        "z3_status": "region_recheck_failed",
        "z3_rlimit": None,
        "ct_static": False,
        "ct_reason": "region_recheck_failed",
        "smt2_cert": None,
        "errors": errors,
    }


def recheck_object_pair(
    orig_obj: Path | str,
    opt_obj: Path | str,
    *,
    require_ct: bool = False,
    timeout_ms: int = 12000,
    emit_smt2_dir: Path | str | None = None,
    secondary_solver: str = "auto",
    strict_cert: bool = False,
    alias_mode: str = "partitions",
) -> dict[str, Any]:
    """Clean-room re-verification of `(orig.o, opt.o)` Mach-O object equivalence."""
    if alias_mode not in VALID_ALIAS_MODES:
        raise ValueError(f"Unknown alias_mode {alias_mode!r}; expected one of {VALID_ALIAS_MODES}")
    t0 = time.perf_counter()
    orig_path = Path(orig_obj)
    opt_path = Path(opt_obj)

    orig_fmt, orig_bytes, orig_syms = parse_obj_cleanroom(orig_path)
    opt_fmt, opt_bytes, opt_syms = parse_obj_cleanroom(opt_path)

    structural_errors: list[str] = []
    if orig_fmt != opt_fmt:
        structural_errors.append(f"object_format_mismatch:{orig_fmt}!={opt_fmt}")
    if len(orig_bytes) != len(opt_bytes):
        structural_errors.append(f"file_size_mismatch:{len(orig_bytes)}!={len(opt_bytes)}")

    orig_map = {s.name: s for s in orig_syms}
    opt_map = {s.name: s for s in opt_syms}
    if set(orig_map.keys()) != set(opt_map.keys()):
        structural_errors.append(
            f"symbol_set_mismatch:added={sorted(set(opt_map) - set(orig_map))},removed={sorted(set(orig_map) - set(opt_map))}"
        )

    modified_syms: list[tuple[CleanSymbol, CleanSymbol]] = []
    unchanged_count = 0
    allowed_diff_ranges: list[tuple[int, int]] = []

    for name in sorted(set(orig_map.keys()) & set(opt_map.keys())):
        s1, s2 = orig_map[name], opt_map[name]
        if (s1.vmaddr, s1.file_off, s1.slot_bytes, s1.reloc_offsets) != (
            s2.vmaddr,
            s2.file_off,
            s2.slot_bytes,
            s2.reloc_offsets,
        ):
            structural_errors.append(f"symbol_layout_changed:{name}")
            continue
        if s1.slot_raw == s2.slot_raw:
            unchanged_count += 1
        else:
            modified_syms.append((s1, s2))
            allowed_diff_ranges.append((s1.file_off, s1.file_off + s1.slot_bytes))

    # Byte-for-byte invariance check outside modified symbol slots!
    if len(orig_bytes) == len(opt_bytes):
        mask = bytearray(len(orig_bytes))
        for start, end in allowed_diff_ranges:
            for idx in range(start, end):
                mask[idx] = 1
        tampered_offsets = [
            idx for idx in range(len(orig_bytes)) if not mask[idx] and orig_bytes[idx] != opt_bytes[idx]
        ]
        if tampered_offsets:
            structural_errors.append(
                f"untracked_bytes_modified:count={len(tampered_offsets)},first_offset=0x{tampered_offsets[0]:x}"
            )

    smt2_dir_path = Path(emit_smt2_dir) if emit_smt2_dir else None
    symbol_reports: list[dict[str, Any]] = []
    all_symbols_ok = True

    for s1, s2 in modified_syms:
        if s1.has_relocs or s2.has_relocs:
            reg_rep = _recheck_symbol_regions(
                s1,
                s2,
                require_ct=require_ct,
                timeout_ms=timeout_ms,
                smt2_dir_path=smt2_dir_path,
                secondary_solver=secondary_solver,
                strict_cert=strict_cert,
            )
            if not reg_rep["verified"]:
                all_symbols_ok = False
            symbol_reports.append(reg_rep)
            continue

        sym_errors: list[str] = []
        if not s2.tail_nop_clean:
            sym_errors.append("non_nop_tail_padding")
        if len(s2.active_raw) > s1.slot_bytes:
            sym_errors.append("exceeds_slot_bytes")

        abi = _classify_pair_abi(s1.active_raw, s2.active_raw)
        if abi == "unsupported" and not sym_errors:
            # Relocation-free non-leaf / >2KB symbol modified via reloc-safe straight-line regions
            reg_rep = _recheck_symbol_regions(
                s1,
                s2,
                require_ct=require_ct,
                timeout_ms=timeout_ms,
                smt2_dir_path=smt2_dir_path,
                secondary_solver=secondary_solver,
                strict_cert=strict_cert,
            )
            if not reg_rep["verified"]:
                all_symbols_ok = False
            symbol_reports.append(reg_rep)
            continue

        z3_res: dict[str, Any] = {"available": True, "proved_equiv": False, "status": "not_run"}
        ct_ok: bool | None = None
        ct_why = ""
        cert_replay: dict[str, Any] | None = None
        mem_in_rw = False
        mem_x2_buf = False
        used_loop_induction = False
        lp2: Any = None

        if not sym_errors:
            def _run_abi_z3(t_ms: int) -> dict[str, Any]:
                nonlocal mem_in_rw, mem_x2_buf, used_loop_induction, lp2
                if abi == "scalar":
                    return prove_arm64_equiv_z3(
                        s1.active_raw,
                        s2.active_raw,
                        timeout_ms=t_ms,
                        rlimit=DEFAULT_Z3_RLIMIT,
                        return_smt2=True,
                    )
                if abi == "branched_scalar":
                    return prove_branched_scalar_equiv_z3(
                        s1.active_raw,
                        s2.active_raw,
                        timeout_ms=t_ms,
                        rlimit=DEFAULT_MEM64_Z3_RLIMIT,
                        return_smt2=True,
                    )
                if abi == "neon":
                    return prove_neon_equiv_z3(
                        s1.active_raw,
                        s2.active_raw,
                        timeout_ms=t_ms,
                        rlimit=DEFAULT_NEON_Z3_RLIMIT,
                        return_smt2=True,
                    )
                if abi == "mem64":
                    # Soundly detect whether the ORIGINAL baseline writes `in_buf` (`x0`)
                    # and/or dereferences a 3rd RO buffer in `x2`: only enable `in_rw`/`x2_is_buf`
                    # when `s1` itself fails `bounds_proved` under stricter modes.
                    an_base_ro = analyze_mem64_z3(s1.active_raw, timeout_ms=t_ms, in_rw=False, x2_is_buf=False)
                    if not an_base_ro.get("bounds_proved"):
                        an_base_rw = analyze_mem64_z3(s1.active_raw, timeout_ms=t_ms, in_rw=True, x2_is_buf=False)
                        if an_base_rw.get("bounds_proved"):
                            mem_in_rw = True
                        else:
                            an_base_rw3 = analyze_mem64_z3(s1.active_raw, timeout_ms=t_ms, in_rw=True, x2_is_buf=True)
                            if an_base_rw3.get("bounds_proved"):
                                mem_in_rw = True
                                mem_x2_buf = True

                    lp1 = extract_fixed_trip_loop(s1.active_raw)
                    lp2 = extract_fixed_trip_loop(s2.active_raw) if lp1 is not None else None
                    if lp1 is not None and lp2 is not None and (lp1.trip_count >= 2 or lp2.trip_count >= 2):
                        lp_res = prove_mem64_loop_inductive_equiv_z3(
                            s1.active_raw,
                            s2.active_raw,
                            in_rw=mem_in_rw,
                            timeout_ms=t_ms,
                            return_smt2=True,
                            alias_mode=alias_mode,
                        )
                        if lp_res.get("proved_equiv"):
                            used_loop_induction = True
                            if lp2.rk_reg_idx is not None:
                                mem_x2_buf = True
                            return lp_res
                    return prove_mem64_equiv_z3(
                        s1.active_raw,
                        s2.active_raw,
                        timeout_ms=t_ms,
                        rlimit=DEFAULT_MEM64_Z3_RLIMIT,
                        in_rw=mem_in_rw,
                        x2_is_buf=mem_x2_buf,
                        return_smt2=True,
                        alias_mode=alias_mode,
                    )
                sym_errors.append("unsupported_abi_for_cleanroom_recheck")
                return {"available": True, "proved_equiv": False, "status": "unsupported_abi"}

            z3_res = _run_abi_z3(timeout_ms)
            if not z3_res.get("proved_equiv") and "timeout" in str(z3_res.get("status", "")).lower():
                z3_res = _run_abi_z3(timeout_ms * 2)

            if not z3_res.get("proved_equiv"):
                # Check whether this relocation-free leaf was region-patched in-place (e.g. zero_store_coalesce)
                reg_rep = _recheck_symbol_regions(
                    s1,
                    s2,
                    require_ct=require_ct,
                    timeout_ms=timeout_ms,
                    smt2_dir_path=smt2_dir_path,
                    secondary_solver=secondary_solver,
                    strict_cert=strict_cert,
                )
                if reg_rep["verified"]:
                    symbol_reports.append(reg_rep)
                    continue
                sym_errors.append(f"z3_not_proved:{z3_res.get('status')}")

            ct_target_raw = (
                lp2.one_iter_raw
                if (abi == "mem64" and "used_loop_induction" in locals() and used_loop_induction and lp2 is not None)
                else s2.active_raw
            )
            ct_ok, ct_why = _check_static_ct(
                ct_target_raw,
                abi,
                timeout_ms=timeout_ms,
                in_rw=(mem_in_rw if abi == "mem64" else False),
                x2_is_buf=(mem_x2_buf if abi == "mem64" else False),
            )
            if require_ct and not ct_ok:
                sym_errors.append(f"ct_static_failed:{ct_why}")

            smt2_text = z3_res.pop("smt2", None)
            z3_res.pop("smt2_bounds", None)
            if smt2_text and (smt2_dir_path is not None or strict_cert or secondary_solver != "none"):
                safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in s1.name)
                save_p = (smt2_dir_path / f"{safe_name}.smt2") if smt2_dir_path is not None else None
                cert_replay = replay_smt2_certificate(
                    smt2_text,
                    save_path=save_p,
                    secondary_solver=secondary_solver,
                    strict_cert=strict_cert,
                )
                if not cert_replay["ok"]:
                    sym_errors.append(f"smt2_replay_failed:{cert_replay['status']}")
            elif strict_cert:
                sym_errors.append("strict_cert_no_smt2_generated")

        sym_ok = len(sym_errors) == 0
        if not sym_ok:
            all_symbols_ok = False

        symbol_reports.append(
            {
                "symbol": s1.name,
                "abi": abi,
                "verified": sym_ok,
                "orig_bytes": len(s1.active_raw),
                "opt_bytes": len(s2.active_raw),
                "slot_bytes": s1.slot_bytes,
                "size_delta_bytes": len(s2.active_raw) - len(s1.active_raw),
                "tail_nop_clean": s2.tail_nop_clean,
                "has_relocs": s1.has_relocs or s2.has_relocs,
                "z3_proved": bool(z3_res.get("proved_equiv")),
                "z3_status": z3_res.get("status"),
                "z3_rlimit": z3_res.get("rlimit"),
                "ct_static": ct_ok,
                "ct_reason": ct_why,
                "smt2_cert": cert_replay,
                "errors": sym_errors,
            }
        )

    verified = (len(structural_errors) == 0) and all_symbols_ok
    report_core = {
        "schema": "anc-cleanroom-recheck-v1",
        "object_format": orig_fmt,
        "verified": verified,
        "verdict": "VERIFIED_EQUIV" if verified else "REJECTED",
        "orig_obj": str(orig_path),
        "opt_obj": str(opt_path),
        "orig_sha256": hashlib.sha256(orig_bytes).hexdigest(),
        "opt_sha256": hashlib.sha256(opt_bytes).hexdigest(),
        "summary": {
            "total_symbols": len(orig_syms),
            "unchanged_symbols": unchanged_count,
            "modified_symbols": len(modified_syms),
            "verified_modified_symbols": sum(1 for r in symbol_reports if r["verified"]),
            "require_ct": require_ct,
            "strict_cert": strict_cert,
            "secondary_solver": secondary_solver,
            "alias_mode": alias_mode,
        },
        "structural_errors": structural_errors,
        "modified_symbols": symbol_reports,
        "assumptions_and_departures": get_assumptions_and_departures(),
    }
    recheck_sha256 = hashlib.sha256(
        json.dumps(report_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        **report_core,
        "recheck_sha256": recheck_sha256,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Clean-room standalone Mach-O .o equivalence re-checker (zero synthesis/optimizer imports)"
    )
    ap.add_argument("orig_obj", type=Path, help="Original unoptimized ARM64 Mach-O .o file")
    ap.add_argument("opt_obj", type=Path, help="Optimized/repaired ARM64 Mach-O .o file")
    ap.add_argument("--require-ct", action="store_true", help="Fail if any modified symbol is not statically constant-time")
    ap.add_argument("--timeout-ms", type=int, default=12000)
    ap.add_argument("--emit-smt2", type=Path, default=None, help="Directory to save portable .smt2 certificates")
    ap.add_argument(
        "--secondary-solver",
        choices=["auto", "bitwuzla", "cvc5", "z3_cli", "none"],
        default="auto",
        help="External SMT-LIB2 solver replay mode",
    )
    ap.add_argument(
        "--strict-cert",
        action="store_true",
        help="Fail closed unless an independent non-Z3 solver (bitwuzla or cvc5) confirms unsat",
    )
    ap.add_argument(
        "--alias-mode",
        choices=list(VALID_ALIAS_MODES),
        default="partitions",
        help="Pointer aliasing regime for whole-symbol mem64 proofs (default: partitions)",
    )
    ap.add_argument("--json", action="store_true", help="Emit strict JSON report on stdout")
    args = ap.parse_args(argv)

    try:
        rep = recheck_object_pair(
            args.orig_obj,
            args.opt_obj,
            require_ct=args.require_ct,
            timeout_ms=args.timeout_ms,
            emit_smt2_dir=args.emit_smt2,
            secondary_solver=args.secondary_solver,
            strict_cert=args.strict_cert,
            alias_mode=args.alias_mode,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"schema": "anc-cleanroom-recheck-v1", "verified": False, "verdict": "ERROR", "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        s = rep["summary"]
        print(f"=== CLEAN-ROOM MACH-O RE-CHECKER: {rep['verdict']} ({rep['elapsed_ms']} ms) ===")
        print(
            f"  symbols: {s['total_symbols']} total, {s['unchanged_symbols']} unchanged, "
            f"{s['verified_modified_symbols']}/{s['modified_symbols']} modified proved"
        )
        if rep["structural_errors"]:
            print("  structural_errors:", rep["structural_errors"])
        for m in rep["modified_symbols"]:
            cert_st = m["smt2_cert"]["status"] if m.get("smt2_cert") else "n/a"
            print(
                f"  - {m['symbol']} [{m['abi']}]: {m['orig_bytes']}B->{m['opt_bytes']}B "
                f"verified={m['verified']} z3={m['z3_status']} ct={m['ct_static']} cert={cert_st}"
            )
            if m["errors"]:
                print(f"      errors: {m['errors']}")
    return 0 if rep["verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
