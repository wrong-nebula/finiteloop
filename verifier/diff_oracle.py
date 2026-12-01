"""Python client for the Native Apple Silicon Full-State Differential Oracle (`verifier/diff_oracle_jit`).

Provides microsecond-latency native M1 `MAP_JIT` execution capturing:
  - GPRs `x0..x15`
  - 128-bit NEON vectors `v0..v7`
  - Direct hardware PSTATE `NZCV` flags (`msr nzcv` before, `mrs nzcv` after)
  - Stack pointer delta (`sp_delta`)
  - Scratch memory window (`0..512` bytes, supporting disjoint, overlapping, and aliased pointers)
  - Signal capture (`SIGILL`, `SIGSEGV`, `SIGBUS`, `SIGFPE`, `SIGTRAP`, `SIGALRM`)
"""

from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

VERIFIER_DIR = Path(__file__).resolve().parent
ORACLE_SRC = VERIFIER_DIR / "diff_oracle_jit.c"
ORACLE_BIN = VERIFIER_DIR / "diff_oracle_jit"


def is_apple_silicon_oracle_supported() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def ensure_diff_oracle_binary() -> Path:
    """Build `verifier/diff_oracle_jit` if missing or older than `diff_oracle_jit.c`."""
    if not is_apple_silicon_oracle_supported():
        raise RuntimeError("M1 differential oracle requires macOS arm64 (Apple Silicon).")
    if ORACLE_BIN.exists() and ORACLE_BIN.stat().st_mtime >= ORACLE_SRC.stat().st_mtime:
        return ORACLE_BIN
    env = dict(os.environ)
    if "DEVELOPER_DIR" not in env and Path("/Library/Developer/CommandLineTools").exists():
        env["DEVELOPER_DIR"] = "/Library/Developer/CommandLineTools"
    subprocess.run(
        ["/usr/bin/clang", "-O2", "-Wall", "-Wextra", "-arch", "arm64", str(ORACLE_SRC), "-o", str(ORACLE_BIN)],
        check=True,
        env=env,
    )
    return ORACLE_BIN


@dataclass
class OracleResult:
    ok: bool
    crashed: bool
    sig: int
    buf_addr: int
    nzcv: int
    sp_delta: int
    x: list[int]
    v: list[int]  # 8 x 128-bit unsigned integers (v0..v7)
    mem: bytes
    error: str = ""


class M1DiffOracle:
    """Persistent stdio worker for `verifier/diff_oracle_jit`."""

    def __init__(self, binary: Path | None = None) -> None:
        self._bin = binary or ensure_diff_oracle_binary()
        self._proc: subprocess.Popen[str] | None = None
        self._start()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            [str(self._bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _ensure_alive(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin and not self._proc.stdin.closed:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=1.0)
            except Exception:
                self._proc.kill()
            self._proc = None

    def __enter__(self) -> "M1DiffOracle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def execute(
        self,
        code: bytes,
        *,
        x: Sequence[int] | None = None,
        v: Sequence[int] | None = None,
        nzcv_in: int = 0,
        mem: bytes = b"",
        ptr_regs: dict[int, int] | None = None,
        has_ret: bool = False,
    ) -> OracleResult:
        """Execute ARM64 machine code on M1 silicon and return the exact post-execution snapshot.

        Parameters:
          code: Raw little-endian ARM64 machine code bytes.
          x: Initial values for `x0..x15` (short sequences are zero-padded).
          v: Initial 128-bit integer values for `v0..v7` (short sequences are zero-padded).
          nzcv_in: 4-bit initial PSTATE flags (`N<<3 | Z<<2 | C<<1 | V`, `0..15`).
          mem: Initial scratch memory bytes (`0..512` bytes) placed at `buf_addr`.
          ptr_regs: Optional map `{reg_idx: signed_byte_offset}` for registers `0..15` that
                    should be initialized to `buf_addr + signed_byte_offset`.
          has_ret: Set True if `code` already returns via `ret`; False appends `ret`.
        """
        self._ensure_alive()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        xs = [0] * 16
        if x is not None:
            for i, val in enumerate(x[:16]):
                xs[i] = int(val) & 0xFFFFFFFFFFFFFFFF
        ptr_mask = 0
        if ptr_regs:
            for reg_idx, off in ptr_regs.items():
                if not (0 <= reg_idx < 16):
                    raise ValueError(f"ptr_regs index out of range 0..15: {reg_idx}")
                ptr_mask |= 1 << reg_idx
                xs[reg_idx] = int(off) & 0xFFFFFFFFFFFFFFFF

        vs_lo_hi = [0] * 16
        if v is not None:
            for i, v128 in enumerate(v[:8]):
                iv = int(v128) & ((1 << 128) - 1)
                vs_lo_hi[2 * i] = iv & 0xFFFFFFFFFFFFFFFF
                vs_lo_hi[2 * i + 1] = (iv >> 64) & 0xFFFFFFFFFFFFFFFF

        mem_len = len(mem)
        if mem_len > 512:
            raise ValueError(f"mem length exceeds 512B limit: {mem_len}")
        mem_hex = mem.hex() if mem_len > 0 else "-"

        req = (
            f"EXEC {code.hex()} {1 if has_ret else 0} {mem_len} {mem_hex} "
            f"{nzcv_in & 0xF} {ptr_mask:x} "
            + " ".join(f"{val:x}" for val in xs)
            + " "
            + " ".join(f"{val:x}" for val in vs_lo_hi)
            + "\n"
        )
        self._proc.stdin.write(req)
        self._proc.stdin.flush()

        line = self._proc.stdout.readline()
        if not line:
            # Worker died unexpectedly (e.g. stack corruption); restart cleanly and report crash
            rc = self._proc.poll()
            self._start()
            return OracleResult(
                ok=True,
                crashed=True,
                sig=-(rc or 0),
                buf_addr=0,
                nzcv=0,
                sp_delta=0,
                x=[0] * 16,
                v=[0] * 8,
                mem=b"",
                error="worker_restarted_after_crash",
            )

        data = json.loads(line)
        if not data.get("ok"):
            return OracleResult(
                ok=False,
                crashed=False,
                sig=0,
                buf_addr=0,
                nzcv=0,
                sp_delta=0,
                x=[0] * 16,
                v=[0] * 8,
                mem=b"",
                error=str(data.get("error", "unknown_error")),
            )
        if data.get("crashed"):
            return OracleResult(
                ok=True,
                crashed=True,
                sig=int(data.get("sig", 0)),
                buf_addr=int(data.get("buf_addr", 0)),
                nzcv=0,
                sp_delta=0,
                x=[0] * 16,
                v=[0] * 8,
                mem=b"",
            )

        x_out = [int(h, 16) for h in data["x"]]
        v_raw = [int(h, 16) for h in data["v"]]
        v_out = [(v_raw[2 * i + 1] << 64) | v_raw[2 * i] for i in range(8)]
        mem_out = bytes.fromhex(data["mem"]) if data.get("mem") else b""
        return OracleResult(
            ok=True,
            crashed=False,
            sig=0,
            buf_addr=int(data["buf_addr"]),
            nzcv=int(data["nzcv"]) & 0xF,
            sp_delta=int(data["sp_delta"]),
            x=x_out,
            v=v_out,
            mem=mem_out,
        )


def words_to_bytes(words: Sequence[int]) -> bytes:
    return b"".join(struct.pack("<I", w & 0xFFFFFFFF) for w in words)
