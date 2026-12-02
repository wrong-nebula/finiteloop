"""Centralized external toolchain path resolver (TCB-isolated, stdlib-only).

Supports environment variable overrides for portable macOS/Linux/CI execution:
  - `CLANG`        (fallback: `/usr/bin/clang`, `clang`, `cc`)
  - `OBJDUMP`      (fallback: `/usr/bin/objdump`, `llvm-objdump`, `objdump`)
  - `SYSCTL`       (fallback: `/usr/sbin/sysctl`, `sysctl`)
  - `SANDBOX_EXEC` (fallback: `/usr/bin/sandbox-exec`, `sandbox-exec`)
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def _resolve_tool(env_var: str, candidates: tuple[str, ...]) -> str | None:
    override = os.environ.get(env_var, "").strip()
    if override:
        return override
    for cand in candidates:
        if os.path.sep in cand:
            if Path(cand).exists():
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


def find_clang() -> str:
    """Resolve the `clang` binary, honoring `CLANG`."""
    return _resolve_tool("CLANG", ("/usr/bin/clang", "clang", "cc")) or "clang"


def find_clang_optional() -> str | None:
    """Resolve `clang` if present on disk or PATH, else None."""
    return _resolve_tool("CLANG", ("/usr/bin/clang", "clang", "cc"))


def find_objdump() -> str:
    """Resolve `objdump` / `llvm-objdump`, honoring `OBJDUMP`."""
    return _resolve_tool("OBJDUMP", ("/usr/bin/objdump", "llvm-objdump", "objdump")) or "objdump"


def find_objdump_optional() -> str | None:
    """Resolve `objdump` / `llvm-objdump` if present on disk or PATH, else None."""
    return _resolve_tool("OBJDUMP", ("/usr/bin/objdump", "llvm-objdump", "objdump"))


def find_sysctl() -> str:
    """Resolve `sysctl`, honoring `SYSCTL`."""
    return _resolve_tool("SYSCTL", ("/usr/sbin/sysctl", "sysctl")) or "sysctl"


def find_sandbox_exec() -> Path | None:
    """Resolve macOS `sandbox-exec`, honoring `SANDBOX_EXEC`. Returns None if unavailable."""
    found = _resolve_tool("SANDBOX_EXEC", ("/usr/bin/sandbox-exec", "sandbox-exec"))
    if not found:
        return None
    p = Path(found)
    return p if p.exists() else None


def toolchain_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return subprocess environment with safe CommandLineTools and TMPDIR defaults."""
    env = dict(os.environ if base_env is None else base_env)
    if Path("/Library/Developer/CommandLineTools").exists():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    env.setdefault("TMPDIR", "/tmp")
    return env
