"""Python client & static screener for Apple Silicon Extended-ABI MAP_JIT verifier (`extended_jit_verifier`).

Supports:
  1. `arm64-u128-pair`:  struct { uint64_t r0, r1; } fn(x0..x5)        (__uint128_t, NSRange, divmod)
  2. `arm64-hfa4`:       uint64x2x4_t fn(v0..v5)                       (256-bit NEON pairs, CGRect d0..d3)
  3. `arm64-mem64-leaf`: uint64_t fn(const uint8_t *in64, uint8_t *out64, uint64_t x2, uint64_t x3)
                         with guard-paged RO in_buf / RW out_buf + bounded loops
  4. `dudect_mem64`:     live Apple Silicon Welch's t-test on 64-byte secret buffers (`in_buf`)
"""

from __future__ import annotations

import json
import queue
import random
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = Path(__file__).resolve().parent / "extended_jit_verifier"
SRC_PATH = Path(__file__).resolve().parent / "extended_jit_verifier.c"


def ensure_extended_verifier_built() -> Path:
    if not BIN_PATH.exists() or BIN_PATH.stat().st_mtime < SRC_PATH.stat().st_mtime:
        from verifier.toolchain import find_clang, toolchain_env

        subprocess.check_call(
            [find_clang(), "-O2", "-arch", "arm64", "-lm", str(SRC_PATH), "-o", str(BIN_PATH)],
            env=toolchain_env(),
        )
    return BIN_PATH


def is_safe_bounded_mem_arm64(raw: bytes) -> tuple[bool, str]:
    """Static pre-screen for bounded-memory + bounded-loop ARM64 functions (no calls, no syscalls, no stack)."""
    if not raw or len(raw) % 4 != 0 or len(raw) > 2048:
        return False, "bad_len"
    n_insns = len(raw) // 4
    has_ret = False
    for idx in range(n_insns):
        w = struct.unpack_from("<I", raw, idx * 4)[0]
        if w == 0xD65F03C0:  # ret
            has_ret = True
            continue
        # Reject system / exception / SVC / BRK / HLT / MSR / MRS (top bits 1101_0100 or 1101_0101)
        if (w & 0xFF000000) in (0xD4000000, 0xD5000000):
            # Allow nop, bti, and EL0 FEAT_DIT (msr dit, #1 = 0xd503415f, msr dit, #0 = 0xd503405f)
            if w in (0xD503201F, 0xD503415F, 0xD503405F) or (w & 0xFFFFFF1F) == 0xD503241F:
                continue
            return False, f"sys_insn@{idx}"
        # Reject BL / BLR / BR / indirect jump (allow RET only)
        if (w & 0xFC000000) == 0x94000000:  # bl
            return False, f"bl@{idx}"
        if (w & 0xFE000000) == 0xD6000000:  # br/blr/ret/eret/drps
            return False, f"indirect_br@{idx}"
        # Check relative branches stay strictly inside [0, n_insns)
        if (w & 0xFC000000) == 0x14000000:  # b imm26
            imm26 = w & 0x03FFFFFF
            if imm26 & (1 << 25):
                imm26 -= 1 << 26
            tgt = idx + imm26
            if tgt < 0 or tgt >= n_insns:
                return False, f"oob_b@{idx}->{tgt}"
        elif (w & 0xFF000010) == 0x54000000:  # b.cond imm19
            imm19 = (w >> 5) & 0x7FFFF
            if imm19 & (1 << 18):
                imm19 -= 1 << 19
            tgt = idx + imm19
            if tgt < 0 or tgt >= n_insns:
                return False, f"oob_bcond@{idx}->{tgt}"
        elif (w & 0x7E000000) == 0x34000000:  # cbz / cbnz imm19
            imm19 = (w >> 5) & 0x7FFFF
            if imm19 & (1 << 18):
                imm19 -= 1 << 19
            tgt = idx + imm19
            if tgt < 0 or tgt >= n_insns:
                return False, f"oob_cbz@{idx}->{tgt}"
        elif (w & 0x7E000000) == 0x36000000:  # tbz / tbnz imm14
            imm14 = (w >> 5) & 0x3FFF
            if imm14 & (1 << 13):
                imm14 -= 1 << 14
            tgt = idx + imm14
            if tgt < 0 or tgt >= n_insns:
                return False, f"oob_tbz@{idx}->{tgt}"
    if not has_ret:
        return False, "no_ret"
    return True, "ok"


def default_u128_vectors(n: int = 16, seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    edge = [
        [0, 0, 0, 0, 0, 0],
        [0xFFFFFFFFFFFFFFFF, 0, 1, 0, 0, 0],
        [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 1, 0, 0, 0],
        [0x8000000000000000, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0, 0, 0],
        [10, 50, 20, 60, 0, 0],
        [100, 20, 50, 30, 0, 0],
    ]
    while len(edge) < n:
        edge.append([rng.getrandbits(64) for _ in range(6)])
    return edge[:n]


def default_hfa4_vectors(n: int = 12, as_doubles: bool = False, seed: int = 43) -> list[list[int]]:
    rng = random.Random(seed)
    vecs: list[list[int]] = []
    if as_doubles:
        sample_f = [
            (0.0, 0.0, 10.0, 20.0, 5.0, -3.0),
            (10.0, 20.0, -5.0, -8.0, 1.5, 2.5),
            (-100.25, 50.5, 25.0, -40.0, 0.0, 0.0),
            (1.0, 2.0, 3.0, 4.0, -1.0, -2.0),
        ]
        for tup in sample_f:
            row: list[int] = []
            for f in tup:
                bits = struct.unpack("<Q", struct.pack("<d", f))[0]
                row.extend([bits, 0])
            vecs.append(row)
        while len(vecs) < n:
            row = []
            for _ in range(6):
                f = rng.uniform(-500.0, 500.0)
                bits = struct.unpack("<Q", struct.pack("<d", f))[0]
                row.extend([bits, 0])
            vecs.append(row)
        return vecs[:n]

    vecs.append([0] * 12)
    vecs.append([0xFFFFFFFFFFFFFFFF] * 12)
    while len(vecs) < n:
        vecs.append([rng.getrandbits(64) for _ in range(12)])
    return vecs[:n]


def default_mem64_vectors(
    n: int = 12,
    x2_val: int | None = None,
    x3_val: int | None = None,
    seed: int = 44,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    vecs: list[dict[str, Any]] = []
    # Vector 0: identical 32-byte halves (triggers full equality in memcmp)
    half = bytes(range(32))
    vecs.append({
        "in_hex": (half + half).hex(),
        "init_out_hex": (bytes([0xAA] * 64)).hex(),
        "x2": 32 if x2_val is None else x2_val,
        "x3": 0 if x3_val is None else x3_val,
    })
    # Vector 1: differs at last byte (byte 31 vs 63)
    half2 = bytearray(half)
    half2[31] ^= 0x01
    vecs.append({
        "in_hex": (half + bytes(half2)).hex(),
        "init_out_hex": (bytes([0x55] * 64)).hex(),
        "x2": 32 if x2_val is None else x2_val,
        "x3": 0 if x3_val is None else x3_val,
    })
    # Vector 2: all zeros
    vecs.append({
        "in_hex": (bytes(64)).hex(),
        "init_out_hex": (bytes(64)).hex(),
        "x2": 64 if x2_val is None else x2_val,
        "x3": 0 if x3_val is None else x3_val,
    })
    # Vector 3: all 0xFF
    vecs.append({
        "in_hex": (bytes([0xFF] * 64)).hex(),
        "init_out_hex": (bytes([0x11] * 64)).hex(),
        "x2": 16 if x2_val is None else x2_val,
        "x3": 0 if x3_val is None else x3_val,
    })
    while len(vecs) < n:
        in_b = bytes(rng.getrandbits(8) for _ in range(64))
        out_b = bytes(rng.getrandbits(8) for _ in range(64))
        vecs.append({
            "in_hex": in_b.hex(),
            "init_out_hex": out_b.hex(),
            "x2": rng.choice([0, 1, 4, 8, 16, 32, 64]) if x2_val is None else x2_val,
            "x3": rng.getrandbits(32) if x3_val is None else x3_val,
        })
    return vecs[:n]


@dataclass
class ExtendedResult:
    ok: bool
    crashed: bool
    sig: int
    passed: int
    total: int
    ns_per_call: float
    outputs: Any = None


class _ExtWorker:
    def __init__(self, bin_path: Path):
        self.bin_path = bin_path
        self.proc = self._spawn()

    def _spawn(self) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [str(self.bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def send(self, line: str) -> dict[str, Any]:
        if self.proc.poll() is not None:
            self.proc = self._spawn()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            self.proc = self._spawn()
            return {"ok": False, "crashed": True, "sig": 0, "passed": 0, "total": 0, "ns_per_call": 0.0}
        return json.loads(resp)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=1.0)
            except Exception:
                self.proc.kill()


class ExtendedVerifierPool:
    def __init__(self, num_workers: int = 2):
        self.bin_path = ensure_extended_verifier_built()
        self._workers: list[_ExtWorker] = [_ExtWorker(self.bin_path) for _ in range(max(1, num_workers))]
        self._q: queue.Queue[_ExtWorker] = queue.Queue()
        for w in self._workers:
            self._q.put(w)

    def _call(self, cmd: str) -> dict[str, Any]:
        w = self._q.get()
        try:
            return w.send(cmd)
        finally:
            self._q.put(w)

    def verify_u128(
        self,
        code_hex: str,
        inputs: list[list[int]],
        expected: list[tuple[int, int]] | None = None,
        bench_iters: int = 0,
        return_outputs: bool = False,
    ) -> ExtendedResult:
        parts = ["EVAL_U128", code_hex, str(bench_iters), "1" if return_outputs else "0", "1" if expected is not None else "0", str(len(inputs))]
        for i, row in enumerate(inputs):
            for x in row[:6]:
                parts.append(f"{int(x) & 0xFFFFFFFFFFFFFFFF:x}")
            if expected is not None:
                parts.append(f"{int(expected[i][0]) & 0xFFFFFFFFFFFFFFFF:x}")
                parts.append(f"{int(expected[i][1]) & 0xFFFFFFFFFFFFFFFF:x}")
        d = self._call(" ".join(parts))
        outs = None
        if return_outputs and d.get("outputs"):
            outs = [(int(p[0], 16), int(p[1], 16)) for p in d["outputs"]]
        return ExtendedResult(
            ok=bool(d.get("ok")),
            crashed=bool(d.get("crashed")),
            sig=int(d.get("sig", 0)),
            passed=int(d.get("passed", 0)),
            total=int(d.get("total", len(inputs))),
            ns_per_call=float(d.get("ns_per_call", 0.0)),
            outputs=outs,
        )

    def verify_hfa4(
        self,
        code_hex: str,
        inputs: list[list[int]],
        expected: list[list[int]] | None = None,
        compare_mask_u64: int = 0xFF,
        bench_iters: int = 0,
        return_outputs: bool = False,
    ) -> ExtendedResult:
        parts = [
            "EVAL_HFA4", code_hex, str(bench_iters), "1" if return_outputs else "0",
            "1" if expected is not None else "0", f"{compare_mask_u64:x}", str(len(inputs)),
        ]
        for i, row in enumerate(inputs):
            for x in row[:12]:
                parts.append(f"{int(x) & 0xFFFFFFFFFFFFFFFF:x}")
            if expected is not None:
                for x in expected[i][:8]:
                    parts.append(f"{int(x) & 0xFFFFFFFFFFFFFFFF:x}")
        d = self._call(" ".join(parts))
        outs = None
        if return_outputs and d.get("outputs"):
            outs = [[int(v, 16) for v in row] for row in d["outputs"]]
        return ExtendedResult(
            ok=bool(d.get("ok")),
            crashed=bool(d.get("crashed")),
            sig=int(d.get("sig", 0)),
            passed=int(d.get("passed", 0)),
            total=int(d.get("total", len(inputs))),
            ns_per_call=float(d.get("ns_per_call", 0.0)),
            outputs=outs,
        )

    def verify_mem64(
        self,
        code_hex: str,
        vectors: list[dict[str, Any]],
        expected: list[dict[str, Any]] | None = None,
        bench_iters: int = 0,
        return_outputs: bool = False,
        in_rw: bool = False,
        x2_is_buf: bool = False,
    ) -> ExtendedResult:
        eff_rw = in_rw or x2_is_buf
        cmd = "EVAL_MEM64_RW3" if x2_is_buf else ("EVAL_MEM64_RW" if in_rw else "EVAL_MEM64")
        parts = [
            cmd, code_hex, str(bench_iters), "1" if return_outputs else "0",
            "1" if expected is not None else "0", str(len(vectors)),
        ]
        for i, v in enumerate(vectors):
            parts.extend([v["in_hex"], v["init_out_hex"], f"{int(v['x2']) & 0xFFFFFFFFFFFFFFFF:x}", f"{int(v['x3']) & 0xFFFFFFFFFFFFFFFF:x}"])
            if expected is not None:
                parts.extend([f"{int(expected[i]['ret']) & 0xFFFFFFFFFFFFFFFF:x}", expected[i]["out_hex"]])
                if eff_rw:
                    parts.append(expected[i]["in_hex"])
        d = self._call(" ".join(parts))
        outs = None
        if return_outputs and d.get("outputs"):
            outs = [
                {
                    "ret": int(o["ret"], 16),
                    "out_hex": o["out_hex"],
                    **({"in_hex": o["in_hex"]} if "in_hex" in o else {}),
                }
                for o in d["outputs"]
            ]
        return ExtendedResult(
            ok=bool(d.get("ok")),
            crashed=bool(d.get("crashed")),
            sig=int(d.get("sig", 0)),
            passed=int(d.get("passed", 0)),
            total=int(d.get("total", len(vectors))),
            ns_per_call=float(d.get("ns_per_call", 0.0)),
            outputs=outs,
        )

    def dudect_mem64(
        self,
        code_hex: str,
        rounds: int = 200,
        batch_iters: int = 512,
        x2: int = 32,
        x3: int = 0,
        in_rw: bool = False,
        x2_is_buf: bool = False,
    ) -> dict[str, Any]:
        cmd = "DUDECT_MEM64_RW3" if x2_is_buf else ("DUDECT_MEM64_RW" if in_rw else "DUDECT_MEM64")
        d = self._call(f"{cmd} {code_hex} {rounds} {batch_iters} {x2:x} {x3:x}")
        t = float(d.get("welch_t", 0.0))
        return {
            "ok": bool(d.get("ok")),
            "crashed": bool(d.get("crashed")),
            "rounds": int(d.get("rounds", 0)),
            "mean_a_ns": round(float(d.get("mean_a_ns", 0.0)), 3),
            "mean_b_ns": round(float(d.get("mean_b_ns", 0.0)), 3),
            "welch_t": round(t, 3),
            "leaks_timing": abs(t) > 4.5,
            "ct_silicon_pass": bool(d.get("ok")) and abs(t) <= 4.5,
        }

    def close(self) -> None:
        for w in self._workers:
            w.close()
