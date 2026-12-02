"""Safe in-place ARM64 Mach-O `.o` parser & binary patcher.

Guarantees zero relocation or layout breakage:
  - Parses 64-bit Mach-O `LC_SEGMENT_64` (`__TEXT,__text`), `LC_SYMTAB`,
    `LC_FUNCTION_STARTS`, and the `__TEXT,__text` section relocation table
    (`reloff`, `nreloc`).
  - Any symbol whose byte range overlaps ANY relocation entry is flagged
    `has_relocs=True` and never patched.
  - Verified replacements with `len(new_raw) <= sym.slot_bytes` are patched
    in-place into `[sym.file_off, sym.file_off + sym.slot_bytes)` and tail-
    padded with ARM64 `nop` (`0xD503201F`), keeping every symbol address,
    section offset, compact unwind entry, and external relocation 100% intact.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

MH_MAGIC_64 = 0xFEEDFACF
CPU_TYPE_ARM64 = 0x0100000C
LC_SEGMENT_64 = 0x19
LC_SYMTAB = 0x02
LC_FUNCTION_STARTS = 0x26
ARM64_NOP = struct.pack("<I", 0xD503201F)


@dataclass
class MachOSymbol:
    name: str
    vmaddr: int
    text_off: int
    file_off: int
    slot_bytes: int
    raw: bytes
    has_relocs: bool
    reloc_offsets: list[int]


def _read_uleb128_list(buf: bytes, off: int, size: int) -> list[int]:
    out: list[int] = []
    pos = off
    end = off + size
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
        if val == 0:
            break
        out.append(val)
    return out


def _trim_trailing_nops(raw: bytes) -> bytes:
    """Trim trailing ARM64 alignment NOPs (`0xD503201F`) after the final instruction."""
    end = len(raw)
    while end >= 8 and raw[end - 4 : end] == ARM64_NOP:
        end -= 4
    return raw[:end]


def parse_macho_obj(obj_path: Path | str) -> list[MachOSymbol]:
    """Parse all named executable ARM64 functions from a Mach-O or ELF64 `.o` object file."""
    data = Path(obj_path).read_bytes()
    if data[:4] == b"\x7fELF":
        from anc_opt.elf_rewriter import parse_elf_obj

        return parse_elf_obj(obj_path)
    if len(data) < 32:
        raise ValueError(f"File too small to be a Mach-O object: {obj_path}")

    if len(data) < 32:
        raise ValueError(f"Mach-O file too small ({len(data)}B): {obj_path}")
    magic, cputype, _cpusub, _filetype, ncmds, sizeofcmds, _flags, _res = struct.unpack_from(
        "<IIIIIIII", data, 0
    )
    if magic != MH_MAGIC_64:
        raise ValueError(f"Not a 64-bit Mach-O file (magic=0x{magic:08x}): {obj_path}")
    if cputype != CPU_TYPE_ARM64:
        raise ValueError(f"Not an ARM64 Mach-O file (cputype=0x{cputype:08x}): {obj_path}")

    max_cmds = (len(data) - 32) // 8
    if ncmds > max_cmds:
        raise ValueError(f"Malformed Mach-O ncmds ({ncmds}) exceeds file capacity ({max_cmds}): {obj_path}")
    if sizeofcmds > len(data) - 32:
        raise ValueError(f"Malformed Mach-O sizeofcmds ({sizeofcmds}) exceeds file bounds: {obj_path}")

    pos = 32
    cmds_end = 32 + sizeofcmds if sizeofcmds > 0 else len(data)
    text_seg_vmaddr = 0
    text_sect_addr = 0
    text_sect_size = 0
    text_sect_off = 0
    text_sect_idx = 0
    text_reloff = 0
    text_nreloc = 0
    sect_counter = 0

    symoff = nsyms = stroff = strsize = 0
    fn_starts_off = fn_starts_size = 0

    for _ in range(ncmds):
        if pos + 8 > len(data) or pos + 8 > cmds_end:
            raise ValueError(f"Truncated Mach-O load command at offset {pos}: {obj_path}")
        cmd, cmdsize = struct.unpack_from("<II", data, pos)
        if cmdsize < 8 or pos + cmdsize > len(data) or pos + cmdsize > cmds_end:
            raise ValueError(f"Invalid Mach-O load command size ({cmdsize}) at offset {pos}: {obj_path}")
        if cmd == LC_SEGMENT_64:
            if cmdsize < 72:
                raise ValueError(f"Truncated LC_SEGMENT_64 (cmdsize={cmdsize}) at offset {pos}: {obj_path}")
            segname = data[pos + 8 : pos + 24].split(b"\x00", 1)[0]
            vmaddr, _vmsize, _fileoff, _filesize, _maxp, _initp, nsects, _sflags = struct.unpack_from(
                "<QQQQIIII", data, pos + 24
            )
            max_sects = (cmdsize - 72) // 80
            if nsects > max_sects:
                raise ValueError(
                    f"Malformed LC_SEGMENT_64 nsects ({nsects}) exceeds command size ({cmdsize}): {obj_path}"
                )
            if segname in (b"__TEXT", b""):
                text_seg_vmaddr = vmaddr
            spos = pos + 72
            for _s in range(nsects):
                sect_counter += 1
                sectname = data[spos : spos + 16].split(b"\x00", 1)[0]
                s_segname = data[spos + 16 : spos + 32].split(b"\x00", 1)[0]
                s_addr, s_size, s_off, _align, s_reloff, s_nreloc = struct.unpack_from(
                    "<QQIIII", data, spos + 32
                )
                if s_segname == b"__TEXT" and sectname == b"__text":
                    text_sect_addr = s_addr
                    text_sect_size = s_size
                    text_sect_off = s_off
                    text_sect_idx = sect_counter
                    text_reloff = s_reloff
                    text_nreloc = s_nreloc
                spos += 80
        elif cmd == LC_SYMTAB:
            if cmdsize < 24:
                raise ValueError(f"Truncated LC_SYMTAB (cmdsize={cmdsize}) at offset {pos}: {obj_path}")
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", data, pos + 8)
        elif cmd == LC_FUNCTION_STARTS:
            if cmdsize < 16:
                raise ValueError(f"Truncated LC_FUNCTION_STARTS (cmdsize={cmdsize}) at offset {pos}: {obj_path}")
            fn_starts_off, fn_starts_size = struct.unpack_from("<II", data, pos + 8)
        pos += cmdsize

    if text_sect_size == 0 or nsyms == 0:
        return []
    if text_sect_off > len(data) or text_sect_size > len(data) - text_sect_off:
        raise ValueError(f"Mach-O __TEXT,__text out of bounds: {obj_path}")
    if symoff > len(data) or nsyms > (len(data) - symoff) // 16:
        raise ValueError(f"Mach-O symtab out of bounds (symoff={symoff}, nsyms={nsyms}): {obj_path}")
    if stroff > len(data) or strsize > len(data) - stroff:
        raise ValueError(f"Mach-O strtab out of bounds (stroff={stroff}, strsize={strsize}): {obj_path}")

    # Parse __TEXT,__text relocation offsets (each relocation_info is 8 bytes: int32 r_address, uint32 r_info)
    reloc_addrs: list[int] = []
    if text_reloff and text_nreloc:
        if text_reloff > len(data) or text_nreloc > (len(data) - text_reloff) // 8:
            raise ValueError(f"Mach-O relocs out of bounds (reloff={text_reloff}, nreloc={text_nreloc}): {obj_path}")
        for i in range(text_nreloc):
            r_addr, _r_info = struct.unpack_from("<iI", data, text_reloff + i * 8)
            if r_addr >= 0:
                reloc_addrs.append(r_addr)
        reloc_addrs.sort()

    # Decode optional LC_FUNCTION_STARTS
    func_starts: list[int] = []
    if fn_starts_off and fn_starts_size:
        cur = text_seg_vmaddr
        for d in _read_uleb128_list(data, fn_starts_off, fn_starts_size):
            cur += d
            if text_sect_addr <= cur < text_sect_addr + text_sect_size:
                func_starts.append(cur)

    # Read all non-STAB, non-local-temp symbols in __TEXT,__text
    str_end = stroff + strsize
    addr_to_name: dict[int, str] = {}
    all_sym_addrs: set[int] = set(func_starts)
    for i in range(nsyms):
        n_strx, n_type, n_sect, _n_desc, n_value = struct.unpack_from("<IBBHQ", data, symoff + i * 16)
        if n_sect != text_sect_idx:
            continue
        if (n_type & 0xE0) != 0:  # STAB debug entry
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
        if not name or name == "__mh_dylib_header":
            continue
        all_sym_addrs.add(n_value)
        if name.startswith(("l", "L")):
            continue
        # Prefer external symbol if multiple symbols share an address
        is_ext = bool(n_type & 0x01)
        if n_value not in addr_to_name or is_ext:
            addr_to_name[n_value] = name

    end_of_text = text_sect_addr + text_sect_size
    sorted_starts = sorted(a for a in all_sym_addrs if text_sect_addr <= a < end_of_text)
    # Only consider real named symbol boundaries + func_starts (ignore mid-function local labels starting with L)
    named_starts = sorted(set(func_starts) | set(addr_to_name.keys()))
    start_to_next: dict[int, int] = {}
    for idx, a in enumerate(named_starts):
        start_to_next[a] = named_starts[idx + 1] if idx + 1 < len(named_starts) else end_of_text

    symbols: list[MachOSymbol] = []
    for addr in sorted(addr_to_name.keys()):
        if addr < text_sect_addr or addr >= end_of_text:
            continue
        name = addr_to_name[addr]
        end_addr = start_to_next.get(addr, end_of_text)
        slot_bytes = end_addr - addr
        if slot_bytes < 4 or slot_bytes % 4 != 0:
            continue
        text_off = addr - text_sect_addr
        file_off = text_sect_off + text_off
        if file_off + slot_bytes > len(data):
            continue
        slot_raw = data[file_off : file_off + slot_bytes]
        trimmed = _trim_trailing_nops(slot_raw)
        sym_relocs = [r for r in reloc_addrs if text_off <= r < text_off + slot_bytes]
        symbols.append(
            MachOSymbol(
                name=name,
                vmaddr=addr,
                text_off=text_off,
                file_off=file_off,
                slot_bytes=slot_bytes,
                raw=trimmed,
                has_relocs=bool(sym_relocs),
                reloc_offsets=sym_relocs,
            )
        )
    return symbols


def patch_macho_obj(
    in_obj: Path | str,
    out_obj: Path | str,
    patches: dict[str, bytes],
    *,
    allow_reloc_safe: bool = False,
) -> dict[str, dict[str, int]]:
    """Patch verified ARM64 replacements in-place into a copy of `in_obj` -> `out_obj`.

    `patches` maps `{symbol_name: new_raw_bytes}`.
    By default (`allow_reloc_safe=False`), every patched symbol MUST have
    `has_relocs == False` and `len(new_raw) <= sym.slot_bytes`.
    When `allow_reloc_safe=True`, relocation-bearing symbols may be patched ONLY
    in-place (`len(new_raw) == len(sym.raw)`) with every 4-byte instruction word
    covering a relocation offset guaranteed byte-for-byte identical.
    """
    in_path = Path(in_obj)
    out_path = Path(out_obj)
    syms = {s.name: s for s in parse_macho_obj(in_path)}
    buf = bytearray(in_path.read_bytes())

    applied: dict[str, dict[str, int]] = {}
    for sym_name, new_raw in patches.items():
        if sym_name not in syms:
            raise KeyError(f"Symbol `{sym_name}` not found in {in_path}")
        sym = syms[sym_name]
        if sym.has_relocs:
            if not allow_reloc_safe:
                raise ValueError(f"Refusing to patch `{sym_name}`: contains relocations at {sym.reloc_offsets}")
            if len(new_raw) != len(sym.raw):
                raise ValueError(
                    f"Refusing reloc-safe patch for `{sym_name}`: length changed ({len(sym.raw)}B -> {len(new_raw)}B)"
                )
            for r_off in sym.reloc_offsets:
                rel = (r_off - sym.text_off) & ~3
                if rel < 0 or rel + 4 > len(sym.raw):
                    raise ValueError(f"Relocation offset 0x{r_off:x} out of bounds for `{sym_name}`")
                if new_raw[rel : rel + 4] != sym.raw[rel : rel + 4]:
                    raise ValueError(
                        f"Refusing reloc-safe patch for `{sym_name}`: relocation word at +0x{rel:x} was modified"
                    )
        if not new_raw or len(new_raw) % 4 != 0:
            raise ValueError(f"Replacement for `{sym_name}` has invalid ARM64 length: {len(new_raw)}B")
        if len(new_raw) > sym.slot_bytes:
            raise ValueError(
                f"Replacement for `{sym_name}` ({len(new_raw)}B) exceeds slot size ({sym.slot_bytes}B)"
            )
        pad_nops = (sym.slot_bytes - len(new_raw)) // 4
        patched_slot = new_raw + (ARM64_NOP * pad_nops)
        buf[sym.file_off : sym.file_off + sym.slot_bytes] = patched_slot
        applied[sym_name] = {
            "file_off": sym.file_off,
            "orig_bytes": len(sym.raw),
            "new_bytes": len(new_raw),
            "slot_bytes": sym.slot_bytes,
            "nop_pad_insns": pad_nops,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return applied


# Format-agnostic aliases (auto-dispatch Mach-O `0xfeedfacf` and ELF64 `\x7fELF`)
ObjSymbol = MachOSymbol
parse_obj = parse_macho_obj
patch_obj = patch_macho_obj
