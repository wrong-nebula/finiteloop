"""Native Apple Silicon 128-bit NEON SIMD Verifier Client & Static Leaf Screener (`verifier/neon_client.py`).

ABI (`arm64-neon-v128`):
    uint8x16_t fn(uint8x16_t v0, uint8x16_t v1, uint8x16_t v2, uint8x16_t v3)
"""

from __future__ import annotations

import json
import struct
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
NEON_VERIFIER_BIN = ROOT / "verifier" / "neon_jit_verifier"

ARM64_RET = 0xD65F03C0
ARM64_NOP = 0xD503201F


def is_pure_neon_leaf_arm64(raw: bytes, max_bytes: int = 256) -> tuple[bool, str]:
    """Static gate for pure register-only 128-bit NEON (+ scalar helper) leaf functions ending in `ret`."""
    if not raw:
        return False, "empty"
    if len(raw) % 4 != 0:
        return False, "unaligned_len"
    if len(raw) > max_bytes:
        return False, "too_long"
    words = [struct.unpack_from("<I", raw, i)[0] for i in range(0, len(raw), 4)]
    if words[-1] != ARM64_RET:
        return False, "missing_ret"

    has_neon = False
    for idx, w in enumerate(words):
        if w == ARM64_RET:
            if idx != len(words) - 1:
                return False, "early_ret"
            continue
        if w == ARM64_NOP or (w & 0xFFFFFF3F) == 0xD503241F:  # nop / bti
            continue
        op0 = (w >> 25) & 0xF
        # Unallocated / SVE / SME
        if op0 <= 0x3:
            return False, "unallocated_or_sve"
        # Loads and stores (x1x0): strictly forbidden
        if (op0 & 0x5) == 0x4:
            return False, "has_load_store"
        # Branches / exception / system (101x): forbidden (pure straight-line constant-time SIMD)
        if (op0 & 0xE) == 0xA:
            return False, "has_branch_or_sys"
        if (op0 & 0x7) == 0x7:
            has_neon = True
            # Disallow writing callee-saved SIMD registers v8..v15 (Rd = bits 0..4)
            rd = w & 0x1F
            if 8 <= rd <= 15:
                return False, "clobbers_callee_saved_v8_v15"
            # Disallow crypto AES/SHA/PMULL optional extensions only if needed? Apple M1 supports them all!
        elif op0 in (0x8, 0x9, 0x5, 0xD):
            # Allow scalar helpers (e.g. `mov w8, #imm; dup v0.4s, w8`) if not clobbering x19..x30/sp
            rd = w & 0x1F
            if 19 <= rd <= 30:
                return False, "clobbers_callee_saved_gpr"
        else:
            return False, f"unsupported_op0_{op0:#x}"
    if not has_neon:
        return False, "no_neon_instructions"
    return True, "pure_neon_leaf"


def default_neon_test_vectors(n: int = 32) -> list[list[int]]:
    """Return `n` deterministic 128-bit test vectors: each is 8 uint64s `[v0_lo, v0_hi, ..., v3_hi]`."""
    M = 0xFFFFFFFFFFFFFFFF
    edge: list[list[int]] = [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [M, M, M, M, M, M, M, M],
        [M, M, 0, 0, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0],
        [0x0706050403020100, 0x0F0E0D0C0B0A0908, 0x1716151413121110, 0x1F1E1D1C1B1A1918,
         0x0101010101010101, 0x0202020202020202, 0x8080808080808080, 0x7F7F7F7F7F7F7F7F],
        [0x8000800080008000, 0x7FFF7FFF7FFF7FFF, 0xFFFF0000FFFF0000, 0x0001000100010001,
         0x8000000080000000, 0x7FFFFFFF7FFFFFFF, 0x0000000100000001, 0xFFFFFFFFFFFFFFFF],
        [0x8000000000000000, 0x7FFFFFFFFFFFFFFF, 0x0000000000000001, 0xFFFFFFFFFFFFFFFE,
         0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xDEADBEEFCAFEBABE, 0x1122334455667788],
        [0x4142434445464748, 0x6162636465666768, 0x2020202020202020, 0x3031323334353637,
         0x7A79787776757473, 0x5A59585756555453, 0x00090A0D202F3A40, 0x5B607B7E7F80C0FF],
        [0xFF00FF00FF00FF00, 0x00FF00FF00FF00FF, 0x0000FFFF0000FFFF, 0xFFFF0000FFFF0000,
         0x00000000FFFFFFFF, 0xFFFFFFFF00000000, 0x0102040810204080, 0x8040201008040201],
    ]
    # SplitMix64 deterministic pseudo-random vectors
    s = 0x517CC1B727220A95
    def nxt() -> int:
        nonlocal s
        s = (s + 0x9E3779B97F4A7C15) & M
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        return (z ^ (z >> 31)) & M

    while len(edge) < n:
        edge.append([nxt() for _ in range(8)])
    return edge[:n]


@dataclass
class NeonVerifyResult:
    ok: bool
    crashed: bool
    signal: int
    passed: int
    total: int
    ns_per_call: float
    outputs: list[list[int]] | None = None
    reason: str = "ok"


class _NeonWorker:
    def __init__(self, bin_path: Path):
        self.bin_path = bin_path
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self._start()

    def _start(self) -> None:
        self.proc = subprocess.Popen(
            [str(self.bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def _send(self, line: str) -> dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(line + "\n")
                self.proc.stdin.flush()
                raw = self.proc.stdout.readline()
                if not raw:
                    raise RuntimeError("EOF from neon_jit_verifier")
                return json.loads(raw)
            except Exception:
                self.close()
                self._start()
                return {"ok": False, "crashed": True, "signal": -1, "passed": 0, "total": 0, "ns_per_call": 0.0}

    def eval_one(
        self,
        code_hex: str,
        inputs: list[list[int]],
        expected: list[list[int]] | None = None,
        bench_iters: int = 0,
        return_outputs: bool = False,
    ) -> NeonVerifyResult:
        has_exp = 1 if expected is not None else 0
        parts = ["EVAL", code_hex, str(bench_iters), "1" if return_outputs else "0", str(has_exp), str(len(inputs))]
        for i, vec in enumerate(inputs):
            parts.extend(str(int(x) & 0xFFFFFFFFFFFFFFFF) for x in vec[:8])
            if expected is not None:
                parts.append(str(int(expected[i][0]) & 0xFFFFFFFFFFFFFFFF))
                parts.append(str(int(expected[i][1]) & 0xFFFFFFFFFFFFFFFF))
        resp = self._send(" ".join(parts))
        return NeonVerifyResult(
            ok=bool(resp.get("ok")),
            crashed=bool(resp.get("crashed")),
            signal=int(resp.get("signal", 0)),
            passed=int(resp.get("passed", 0)),
            total=int(resp.get("total", len(inputs))),
            ns_per_call=float(resp.get("ns_per_call", 0.0)),
            outputs=resp.get("outputs"),
            reason="crash" if resp.get("crashed") else ("ok" if resp.get("ok") else str(resp.get("error", "err"))),
        )

    def dudect_one(self, code_hex: str, rounds: int = 250, batch_iters: int = 128) -> dict[str, Any]:
        return self._send(f"DUDECT {code_hex} {rounds} {batch_iters}")

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=1.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def ensure_neon_verifier_built(bin_path: Path = NEON_VERIFIER_BIN) -> Path:
    import os

    src_path = bin_path.with_suffix(".c")
    if (not bin_path.exists() or (src_path.exists() and bin_path.stat().st_mtime < src_path.stat().st_mtime)) and src_path.exists():
        from verifier.toolchain import find_clang, toolchain_env

        tmp_bin = bin_path.parent / f".{bin_path.name}.{os.getpid()}.tmp"
        subprocess.check_call(
            [find_clang(), "-O2", "-arch", "arm64", "-lm", str(src_path), "-o", str(tmp_bin)],
            env=toolchain_env(),
        )
        os.replace(tmp_bin, bin_path)
    return bin_path


class NeonVerifierPool:
    def __init__(self, num_workers: int = 1, bin_path: Path = NEON_VERIFIER_BIN):
        bin_path = ensure_neon_verifier_built(bin_path)
        self.workers = [_NeonWorker(bin_path) for _ in range(max(1, num_workers))]
        self._rr = 0
        self._lock = threading.Lock()

    def _next(self) -> _NeonWorker:
        with self._lock:
            w = self.workers[self._rr % len(self.workers)]
            self._rr += 1
            return w

    def verify_one(
        self,
        code_hex: str,
        inputs: list[list[int]],
        expected: list[list[int]] | None = None,
        bench_iters: int = 0,
        return_outputs: bool = False,
    ) -> NeonVerifyResult:
        return self._next().eval_one(code_hex, inputs, expected, bench_iters=bench_iters, return_outputs=return_outputs)

    def dudect_audit(self, code_hex: str, rounds: int = 250, batch_iters: int = 128) -> dict[str, Any]:
        raw = bytes.fromhex(code_hex)
        ok_leaf, why = is_pure_neon_leaf_arm64(raw)
        resp = self._next().dudect_one(code_hex, rounds=rounds, batch_iters=batch_iters)
        t_val = float(resp.get("welch_t", 0.0))
        sil_pass = bool(resp.get("ok")) and (not resp.get("crashed")) and (abs(t_val) < 4.5)
        resp["ct_static"] = ok_leaf
        resp["ct_static_reason"] = why
        resp["t_threshold"] = 4.5
        resp["ct_silicon_pass"] = sil_pass
        resp["ct_certified"] = ok_leaf and sil_pass
        return resp

    def close(self) -> None:
        for w in self.workers:
            w.close()
