"""CryptoGate — Apple Silicon Constant-Time Cryptographic Certification & CI Gate.

Defense-in-depth 3-layer certification for ARM64 cryptographic kernels:
  1. Static ISA + Z3 Secret-Taint & Memory-Bounds Analysis (catches secret branches,
     secret-indexed S-box/table memory addresses, OOB accesses, and variable-time `udiv`/`sdiv`).
  2. Live Apple Silicon `MAP_JIT` + `dudect` Welch's `t`-test (`|t| <= 4.5`) side-channel audit.
  3. Formal Z3 SMT Equivalence Proof across all `2^384` (scalar) / `2^512` (NEON & 64B memory)
     inputs, producing a deterministic SHA-256 JSON CT Certificate.
"""

from cryptogate.engine import (
    audit_kernel,
    audit_macho_object,
    compile_c_to_arm64_bytes,
    extract_obj_symbols,
)

__all__ = [
    "audit_kernel",
    "audit_macho_object",
    "compile_c_to_arm64_bytes",
    "extract_obj_symbols",
]
