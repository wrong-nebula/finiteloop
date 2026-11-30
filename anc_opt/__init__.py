"""Drop-in ARM64 Mach-O object-file superoptimizer & CryptoGate CT hardener (`./anc-opt`)."""

from anc_opt.macho_rewriter import MachOSymbol, parse_macho_obj, patch_macho_obj
from anc_opt.optimizer import optimize_object_file

__all__ = [
    "MachOSymbol",
    "parse_macho_obj",
    "patch_macho_obj",
    "optimize_object_file",
]
