"""Safe in-place ARM64 ELF64 (`.o`, `ET_REL`, `EM_AARCH64`) parser & binary patcher.

Exact structural parity with `anc_opt/macho_rewriter.py`:
  - Parses 64-bit little-endian ELF relocatable object files (`ET_REL`, `EM_AARCH64`).
  - Handles both monolithic `.text` and `-ffunction-sections` (`.text.<fn>`) layouts.
  - Parses every `SHT_RELA` / `SHT_REL` section targeting an executable `SHT_PROGBITS`
    section (`sh_info`) and marks any symbol overlapping a relocation `has_relocs=True`.
  - Skips AArch64 mapping symbols (`$x`, `$d`, `$x.*`, `$d.*`) and local `.L*` labels.
  - Patches verified replacements with `len(new_raw) <= sym.slot_bytes` strictly
    in-place into `[sym.file_off, sym.file_off + sym.slot_bytes)` and tail-pads
    with ARM64 `nop` (`0xD503201F`), preserving every ELF header, section offset,
    symbol `st_value`/`st_size`, `.eh_frame`, and relocation entry byte-for-byte.
"""

from __future__ import annotations

import struct
from pathlib import Path

from anc_opt.macho_rewriter import ARM64_NOP, MachOSymbol, _trim_trailing_nops

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ET_REL = 1
EM_AARCH64 = 183

SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_REL = 9

SHF_EXECINSTR = 0x4

STT_NOTYPE = 0
STT_FUNC = 2

ObjSymbol = MachOSymbol


def _is_aarch64_mapping_or_temp_symbol(name: str) -> bool:
    if not name:
        return True
    if name in ("$x", "$d", "$t", "$a") or name.startswith(("$x.", "$d.", "$t.", "$a.", ".L")):
        return True
    return False


def parse_elf_obj(obj_path: Path | str) -> list[ObjSymbol]:
    """Parse all named executable functions from an ARM64 ELF64 relocatable `.o` file."""
    data = Path(obj_path).read_bytes()
    if len(data) < 64:
        raise ValueError(f"File too small to be an ELF64 object ({len(data)}B): {obj_path}")
    if data[:4] != ELF_MAGIC:
        raise ValueError(f"Not an ELF file (magic={data[:4]!r}): {obj_path}")
    if data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB:
        raise ValueError(f"Only 64-bit little-endian ELF is supported (class={data[4]}, data={data[5]}): {obj_path}")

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
        raise ValueError(f"Expected relocatable ELF object (ET_REL=1, got {e_type}): {obj_path}")
    if e_machine != EM_AARCH64:
        raise ValueError(f"Expected AArch64 ELF object (EM_AARCH64=183, got {e_machine}): {obj_path}")
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        return []
    if e_shoff > len(data) or e_shnum * e_shentsize > len(data) - e_shoff:
        raise ValueError(f"Truncated ELF section header table in {obj_path}")

    sections: list[dict[str, int]] = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        (
            sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_size,
            sh_link,
            sh_info,
            _sh_addralign,
            sh_entsize,
        ) = struct.unpack_from("<IIQQQQIIQQ", data, off)
        sections.append(
            {
                "idx": idx,
                "name": sh_name,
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

    # Identify executable PROGBITS sections
    exec_shndxs = {
        s["idx"]: s
        for s in sections
        if s["type"] == SHT_PROGBITS and (s["flags"] & SHF_EXECINSTR) and s["size"] > 0
    }
    if not exec_shndxs:
        return []

    # Collect relocation offsets per target executable section (`sh_info`)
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
            raise ValueError(f"Malformed or truncated ELF relocation table in {obj_path}")
        count = s["size"] // entsize
        for i in range(count):
            r_offset = struct.unpack_from("<Q", data, s["offset"] + i * entsize)[0]
            relocs_by_sect[target].append(r_offset)
    for lst in relocs_by_sect.values():
        lst.sort()

    # Locate SHT_SYMTAB and its linked SHT_STRTAB
    symtab = next((s for s in sections if s["type"] == SHT_SYMTAB), None)
    if symtab is None or symtab["link"] >= len(sections):
        return []
    strtab = sections[symtab["link"]]
    str_start = strtab["offset"]
    str_end = str_start + strtab["size"]
    if str_end > len(data):
        raise ValueError(f"Truncated ELF string table in {obj_path}")

    entsize = symtab["entsize"] or 24
    if entsize < 24 or symtab["offset"] + symtab["size"] > len(data):
        raise ValueError(f"Truncated ELF symbol table in {obj_path}")
    nsyms = symtab["size"] // entsize

    # Group symbols by executable section index
    by_sect: dict[int, dict[int, tuple[str, int, bool]]] = {idx: {} for idx in exec_shndxs}
    all_starts_by_sect: dict[int, set[int]] = {idx: set() for idx in exec_shndxs}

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
        if _is_aarch64_mapping_or_temp_symbol(name):
            continue
        if st_type == STT_NOTYPE and st_size == 0:
            continue

        sec = exec_shndxs[st_shndx]
        if st_value >= sec["size"]:
            continue
        all_starts_by_sect[st_shndx].add(st_value)
        is_global = st_bind != 0
        prev = by_sect[st_shndx].get(st_value)
        if prev is None or (is_global and not prev[2]) or (st_size > prev[1] and is_global == prev[2]):
            by_sect[st_shndx][st_value] = (name, st_size, is_global)

    symbols: list[ObjSymbol] = []
    for shndx in sorted(exec_shndxs.keys()):
        sec = exec_shndxs[shndx]
        sec_off = sec["offset"]
        sec_size = sec["size"]
        sec_addr = sec["addr"]
        if sec_off + sec_size > len(data):
            continue
        starts = sorted(all_starts_by_sect[shndx])
        next_map = {
            starts[i]: (starts[i + 1] if i + 1 < len(starts) else sec_size)
            for i in range(len(starts))
        }
        sec_relocs = relocs_by_sect[shndx]

        for st_value in sorted(by_sect[shndx].keys()):
            name, st_size, _is_global = by_sect[shndx][st_value]
            max_slot = next_map.get(st_value, sec_size) - st_value
            slot_bytes = st_size if (0 < st_size <= max_slot) else max_slot
            if slot_bytes < 4 or slot_bytes % 4 != 0:
                continue
            file_off = sec_off + st_value
            if file_off + slot_bytes > len(data):
                continue
            slot_raw = data[file_off : file_off + slot_bytes]
            trimmed = _trim_trailing_nops(slot_raw)
            sym_relocs = [r for r in sec_relocs if st_value <= r < st_value + slot_bytes]
            symbols.append(
                ObjSymbol(
                    name=name,
                    vmaddr=sec_addr + st_value,
                    text_off=st_value,
                    file_off=file_off,
                    slot_bytes=slot_bytes,
                    raw=trimmed,
                    has_relocs=bool(sym_relocs),
                    reloc_offsets=sym_relocs,
                )
            )
    return symbols


def patch_elf_obj(
    in_obj: Path | str,
    out_obj: Path | str,
    patches: dict[str, bytes],
    *,
    allow_reloc_safe: bool = False,
) -> dict[str, dict[str, int]]:
    """Patch verified ARM64 replacements in-place into a copy of ELF `in_obj` -> `out_obj`."""
    in_path = Path(in_obj)
    out_path = Path(out_obj)
    syms = {s.name: s for s in parse_elf_obj(in_path)}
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
