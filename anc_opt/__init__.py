"""Drop-in ARM64 Mach-O & ELF64 object-file superoptimizer & CryptoGate CT hardener (`./anc-opt`)."""

from anc_opt.elf_rewriter import parse_elf_obj, patch_elf_obj
from anc_opt.macho_rewriter import MachOSymbol, ObjSymbol, parse_macho_obj, parse_obj, patch_macho_obj, patch_obj
from anc_opt.optimizer import optimize_object_file

__all__ = [
    "MachOSymbol",
    "ObjSymbol",
    "parse_macho_obj",
    "patch_macho_obj",
    "parse_elf_obj",
    "patch_elf_obj",
    "parse_obj",
    "patch_obj",
    "optimize_object_file",
]
