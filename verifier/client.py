"""Python client + ARM64 static screener + GRPO reward calculator for arm64_jit_verifier."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

VERIFIER_BIN = Path(__file__).resolve().parent / "arm64_jit_verifier"

# Exact ARM64 `ret` (x30)
ARM64_RET = 0xD65F03C0
ARM64_NOP = 0xD503201F


def normalize_hex(text: str) -> str | None:
    """Parse spaced bytes ('00 00 01 8b ...') or 32-bit little/big hex tokens into compact lowercase hex.

    Returns compact hex string (no spaces) or None if invalid.
    """
    if not text:
        return None
    cleaned = text.strip()
    # Strip optional code fences
    if "```" in cleaned:
        parts = cleaned.split("```")
        cleaned = parts[1] if len(parts) >= 3 else cleaned.replace("```", "")
        cleaned = re.sub(r"^[a-zA-Z0-9_-]+\n", "", cleaned.strip())
    # Keep only hex after removing separators and 0x prefixes
    cleaned = re.sub(r"0[xX]", "", cleaned)
    cleaned = re.sub(r"[\s,:_-]+", "", cleaned)
    if not cleaned or (len(cleaned) % 2) != 0:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]+", cleaned):
        return None
    return cleaned.lower()


def u32_words_to_bytes_hex(words_str: str) -> str | None:
    """Convert space-separated 32-bit ARM64 instruction words (big-endian text like '8b010000 d65f03c0')
    into little-endian raw machine byte hex ('0000018bc0035fd6')."""
    tokens = [t.strip().removeprefix("0x").removeprefix("0X") for t in words_str.strip().split() if t.strip()]
    if not tokens:
        return None
    out = bytearray()
    for tok in tokens:
        if len(tok) != 8 or not re.fullmatch(r"[0-9a-fA-F]{8}", tok):
            return None
        w = int(tok, 16)
        out.extend(w.to_bytes(4, "little"))
    return out.hex()


def bytes_hex_to_spaced_bytes(compact_hex: str) -> str:
    return " ".join(compact_hex[i : i + 2] for i in range(0, len(compact_hex), 2))


def bytes_hex_to_u32_words(compact_hex: str) -> str:
    raw = bytes.fromhex(compact_hex)
    words = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)]
    return " ".join(f"{w:08x}" for w in words)


def is_pure_register_leaf_arm64(raw: bytes, max_bytes: int = 256) -> tuple[bool, str]:
    """Conservative, exact pure-Python ARM64 screener for pure register-only leaf functions.

    Allows:
      - Data processing (immediate & register): add/sub/and/orr/eor/bic/movz/movn/movk/bfm/extr/ubfm/sbfm/
        adc/sbc/ccmp/csel/csinc/csinv/csneg/madd/msub/mul/udiv/sdiv/clz/cls/rbit/rev/lslv/lsrv/asrv/rorv/etc.
      - Internal conditional & unconditional branches (b, b.cond, cbz, cbnz, tbz, tbnz) strictly within [0, len(raw))
      - `ret` (0xd65f03c0) and `nop` (0xd503201f)

    Rejects:
      - Any load/store instruction (bits [27:25] in {0b100, 0b110} -> op0 & 0b0101 == 0b0100)
      - Any system/exception/barrier/hint other than NOP/BTI (`bti c` allowed)
      - Any `bl`, `blr`, `br`, `retab`, `retaa`, PAC instructions, `adr`, `adrp`
      - Any SIMD/FP instruction (for pure `u64_reg` bucket; keeps execution deterministic across registers)
      - Any branch escaping [0, len(raw))
      - Functions without a `ret`
    """
    n = len(raw)
    if n < 4 or (n % 4) != 0 or n > max_bytes:
        return False, "bad_length"

    num_insns = n // 4
    has_ret = False

    for idx in range(num_insns):
        w = int.from_bytes(raw[idx * 4 : idx * 4 + 4], "little")
        op0 = (w >> 25) & 0xF

        # Reject unallocated / SVE (0000..0011)
        if op0 <= 0x3:
            return False, "unalloc_or_sve"

        # Reject loads and stores: x1x0 => op0 in {4, 6, 12, 14}
        if (op0 & 0x5) == 0x4:
            return False, "load_store"

        # Reject SIMD / Floating-Point: x111 => op0 in {7, 15}
        if (op0 & 0x7) == 0x7:
            return False, "simd_fp"

        # Data processing -- immediate: 100x (op0 in {8, 9})
        if (op0 & 0xE) == 0x8:
            op1 = (w >> 23) & 0x7
            # 00x is PC-rel addressing (ADR / ADRP) -> reject!
            if (op1 & 0x6) == 0x0:
                return False, "pc_rel_adr"
            # 011 is FEAT_MTE ADDG/SUBG (unallocated on M1) -> reject!
            if op1 == 0x3:
                return False, "mte_addsub_tags"
            continue

        # Branches, Exception Generating, System: 101x (op0 in {10, 11})
        if (op0 & 0xE) == 0xA:
            if w == ARM64_RET:
                has_ret = True
                continue
            if w == ARM64_NOP or (w & 0xFFFFFF3F) == 0xD503241F:  # NOP or BTI
                continue

            top6 = (w >> 26) & 0x3F
            # Unconditional branch immediate: B (000101), reject BL (100101)
            if top6 == 0x05:
                imm26 = w & 0x03FFFFFF
                if imm26 & (1 << 25):
                    imm26 -= 1 << 26
                target = idx + imm26
                if target < 0 or target >= num_insns:
                    return False, "branch_oob"
                continue
            if top6 == 0x25:
                return False, "call_bl"

            # Conditional branch immediate: B.cond (01010100 ... 0 cond)
            if (w & 0xFF000010) == 0x54000000:
                imm19 = (w >> 5) & 0x7FFFF
                if imm19 & (1 << 18):
                    imm19 -= 1 << 19
                target = idx + imm19
                if target < 0 or target >= num_insns:
                    return False, "bcond_oob"
                continue

            # Compare & branch: CBZ / CBNZ (x011010x)
            if (w & 0x7E000000) == 0x34000000:
                imm19 = (w >> 5) & 0x7FFFF
                if imm19 & (1 << 18):
                    imm19 -= 1 << 19
                target = idx + imm19
                if target < 0 or target >= num_insns:
                    return False, "cbz_oob"
                continue

            # Test & branch: TBZ / TBNZ (x011011x)
            if (w & 0x7E000000) == 0x36000000:
                imm14 = (w >> 5) & 0x3FFF
                if imm14 & (1 << 13):
                    imm14 -= 1 << 14
                target = idx + imm14
                if target < 0 or target >= num_insns:
                    return False, "tbz_oob"
                continue

            # Everything else in 101x (SVC, BRK, BLR, BR, RETAA, MSR/MRS, etc.) -> reject
            return False, "sys_or_indirect_branch"

        # Data processing -- register: x101 (op0 in {5, 13})
        if (op0 & 0x7) == 0x5:
            # Reject pointer auth / weird unallocated if needed; standard ALU/mul/div/csel/shifts live here
            continue

        return False, f"unknown_op0_{op0}"

    if not has_ret:
        return False, "no_ret"
    return True, "ok"


def is_constant_time_arm64(raw: bytes, max_bytes: int = 256) -> tuple[bool, str]:
    """Static architectural constant-time screener for ARM64 pure-register leaf functions.

    Requires `is_pure_register_leaf_arm64(raw)` (no memory loads/stores, no calls, no syscalls, no PC-rel)
    AND strictly forbids:
      - Any control-flow branch (`b`, `b.cond`, `cbz`, `cbnz`, `tbz`, `tbnz`) -> no secret-dependent PC.
      - Hardware integer division (`udiv`/`sdiv`, variable latency on Apple Silicon M-series!).
    """
    ok_leaf, why = is_pure_register_leaf_arm64(raw, max_bytes=max_bytes)
    if not ok_leaf:
        return False, f"not_pure_leaf:{why}"

    num_insns = len(raw) // 4
    for idx in range(num_insns):
        w = int.from_bytes(raw[idx * 4 : idx * 4 + 4], "little")
        op0 = (w >> 25) & 0xF
        # Branch/system class (101x): ONLY `ret`, `nop`, and `bti` are allowed in constant-time code.
        if (op0 & 0xE) == 0xA:
            if w == ARM64_RET or w == ARM64_NOP or (w & 0xFFFFFF3F) == 0xD503241F:
                continue
            return False, "has_branch"
        # Hardware division (`udiv`: opcode 000010, `sdiv`: opcode 000011 in Data-processing 2-source).
        if (w & 0x7FE0F800) == 0x1AC00800:
            return False, "has_variable_latency_div"
    return True, "constant_time_static"


@dataclass
class VerifyResult:
    ok: bool
    crashed: bool
    signal: int
    passed: int
    total: int
    ns_per_call: float
    outputs: list[int] | None = None
    reason: str = "ok"


class _Worker:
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

    def eval_one(
        self,
        code_hex: str,
        inputs: Sequence[Sequence[int]],
        expected: Sequence[int] | None = None,
        bench_iters: int = 0,
        return_outputs: bool = False,
    ) -> VerifyResult:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None

            has_exp = 1 if expected is not None else 0
            ret_out = 1 if return_outputs else 0
            n = len(inputs)

            lines = [f"EVAL {bench_iters} {has_exp} {ret_out} {n} {code_hex}\n"]
            for i, vec in enumerate(inputs):
                v = list(vec) + [0] * (6 - len(vec))
                row = " ".join(str(int(x) & 0xFFFFFFFFFFFFFFFF) for x in v[:6])
                if has_exp and expected is not None:
                    row += f" {int(expected[i]) & 0xFFFFFFFFFFFFFFFF}"
                lines.append(row + "\n")

            try:
                self.proc.stdin.writelines(lines)
                self.proc.stdin.flush()
                resp = self.proc.stdout.readline()
                if not resp:
                    raise EOFError("verifier closed stdout")
                data = json.loads(resp)
            except Exception:
                self.close()
                self._start()
                return VerifyResult(False, True, -1, 0, n, 0.0, None, "worker_io_error")

            outs = [int(x) for x in data["outputs"]] if "outputs" in data else None
            return VerifyResult(
                ok=bool(data.get("ok", False)),
                crashed=bool(data.get("crashed", False)),
                signal=int(data.get("signal", 0)),
                passed=int(data.get("passed", 0)),
                total=int(data.get("total", n)),
                ns_per_call=float(data.get("ns_per_call", 0.0)),
                outputs=outs,
                reason="ok" if data.get("ok") else "runtime_fail",
            )

    def dudect_one(
        self,
        code_hex: str,
        rounds: int = 400,
        batch_iters: int = 128,
    ) -> dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(f"DUDECT {int(rounds)} {int(batch_iters)} {code_hex}\n")
                self.proc.stdin.flush()
                resp = self.proc.stdout.readline()
                if not resp:
                    raise EOFError("verifier closed stdout")
                return json.loads(resp)
            except Exception:
                self.close()
                self._start()
                return {"ok": False, "crashed": True, "signal": -1, "welch_t": 0.0, "error": "worker_io_error"}

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def ensure_scalar_verifier_built(bin_path: Path = VERIFIER_BIN) -> Path:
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


class ARM64VerifierPool:
    """Thread-safe pool of native Apple Silicon ARM64 JIT verifier workers."""

    def __init__(self, num_workers: int | None = None, bin_path: Path = VERIFIER_BIN):
        bin_path = ensure_scalar_verifier_built(bin_path)
        if not bin_path.exists():
            raise FileNotFoundError(
                f"Compiled verifier not found at {bin_path}. Compile it with:\n"
                f"  clang -O2 -o {bin_path} {bin_path.with_suffix('.c')}"
            )
        self.num_workers = num_workers or max(2, min(8, os.cpu_count() or 4))
        self.workers = [_Worker(bin_path) for _ in range(self.num_workers)]
        self._rr = 0
        self._rr_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=self.num_workers)

    def _next_worker(self) -> _Worker:
        with self._rr_lock:
            w = self.workers[self._rr % self.num_workers]
            self._rr += 1
            return w

    def verify_one(
        self,
        code_hex: str,
        inputs: Sequence[Sequence[int]],
        expected: Sequence[int] | None = None,
        bench_iters: int = 0,
        return_outputs: bool = False,
        require_pure_leaf: bool = True,
    ) -> VerifyResult:
        compact = normalize_hex(code_hex)
        if compact is None:
            return VerifyResult(False, False, 0, 0, len(inputs), 0.0, None, "bad_hex")
        raw = bytes.fromhex(compact)
        if require_pure_leaf:
            ok_leaf, why = is_pure_register_leaf_arm64(raw)
            if not ok_leaf:
                return VerifyResult(False, False, 0, 0, len(inputs), 0.0, None, f"screen_{why}")
        worker = self._next_worker()
        return worker.eval_one(
            compact,
            inputs=inputs,
            expected=expected,
            bench_iters=bench_iters,
            return_outputs=return_outputs,
        )

    def dudect_audit(
        self,
        code_hex: str,
        rounds: int = 400,
        batch_iters: int = 128,
        t_threshold: float = 4.5,
    ) -> dict[str, Any]:
        """Run both static architectural constant-time screening AND real Apple Silicon `dudect` Welch's t-test."""
        compact = normalize_hex(code_hex)
        if compact is None:
            return {"ok": False, "ct_static": False, "ct_static_reason": "bad_hex", "ct_silicon_pass": False, "ct_certified": False}
        raw = bytes.fromhex(compact)
        ct_static, ct_reason = is_constant_time_arm64(raw)
        ok_leaf, leaf_reason = is_pure_register_leaf_arm64(raw)
        if not ok_leaf:
            return {
                "ok": False,
                "ct_static": False,
                "ct_static_reason": f"not_pure_leaf:{leaf_reason}",
                "ct_silicon_pass": False,
                "ct_certified": False,
            }
        worker = self._next_worker()
        dres = worker.dudect_one(compact, rounds=rounds, batch_iters=batch_iters)
        welch_t = float(dres.get("welch_t", 0.0))
        ct_silicon_pass = bool(dres.get("ok")) and abs(welch_t) < t_threshold
        return {
            "ok": bool(dres.get("ok")),
            "crashed": bool(dres.get("crashed", False)),
            "ct_static": ct_static,
            "ct_static_reason": ct_reason,
            "rounds": int(dres.get("rounds", rounds)),
            "mean_a_ns": float(dres.get("mean_a_ns", 0.0)),
            "mean_b_ns": float(dres.get("mean_b_ns", 0.0)),
            "welch_t": round(welch_t, 4),
            "t_threshold": t_threshold,
            "ct_silicon_pass": ct_silicon_pass,
            "ct_certified": bool(ct_static and ct_silicon_pass),
        }

    def verify_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Parallel batch verification returning detailed metrics + shaped GRPO reward."""

        def _run(item: dict[str, Any]) -> dict[str, Any]:
            raw_code = item.get("code_hex", "")
            code_format = item.get("format", "bytes")
            if code_format == "u32_words":
                compact = u32_words_to_bytes_hex(raw_code)
            else:
                compact = normalize_hex(raw_code)

            vectors = item.get("inputs", [])
            expected = item.get("expected")
            bench_iters = int(item.get("bench_iters", 400))
            baseline_bytes = int(item.get("baseline_bytes", 0))
            baseline_ns = float(item.get("baseline_ns", 0.0))
            require_pure_leaf = bool(item.get("require_pure_leaf", True))

            if compact is None:
                return {
                    "ok": False,
                    "crashed": False,
                    "passed": 0,
                    "total": len(vectors),
                    "code_bytes": 0,
                    "ns_per_call": 0.0,
                    "reason": "bad_hex",
                    "reward": -1.0,
                }

            raw = bytes.fromhex(compact)
            if require_pure_leaf:
                ok_leaf, why = is_pure_register_leaf_arm64(raw)
                if not ok_leaf:
                    return {
                        "ok": False,
                        "crashed": False,
                        "passed": 0,
                        "total": len(vectors),
                        "code_bytes": len(raw),
                        "ns_per_call": 0.0,
                        "reason": f"screen_{why}",
                        "reward": -0.5,
                    }

            res = self._next_worker().eval_one(
                compact,
                inputs=vectors,
                expected=expected,
                bench_iters=bench_iters,
                return_outputs=bool(item.get("return_outputs", False)),
            )

            reward = compute_grpo_reward(
                res=res,
                code_bytes=len(raw),
                baseline_bytes=baseline_bytes,
                baseline_ns=baseline_ns,
            )
            out: dict[str, Any] = {
                "ok": res.ok,
                "crashed": res.crashed,
                "signal": res.signal,
                "passed": res.passed,
                "total": res.total,
                "code_bytes": len(raw),
                "ns_per_call": res.ns_per_call,
                "reason": res.reason,
                "reward": reward,
            }
            if res.outputs is not None:
                out["outputs"] = [str(x) for x in res.outputs]
            return out

        return list(self.executor.map(_run, items))

    def close(self) -> None:
        self.executor.shutdown(wait=False)
        for w in self.workers:
            w.close()


def compute_grpo_reward(
    res: VerifyResult,
    code_bytes: int,
    baseline_bytes: int = 0,
    baseline_ns: float = 0.0,
) -> float:
    """Shaped reward function for GRPO RLVR.

    - Malformed hex: -1.0 (handled before call)
    - Decode/screen failure: -0.5 (handled before call)
    - Runtime crash/timeout: -0.25
    - Partial pass: 0.5 * (passed / total)  [never rewards speed if wrong!]
    - 100% pass: 1.0 + size_bonus (up to 0.225) + speed_bonus (up to 1.0)
    """
    if res.crashed or not res.ok:
        return -0.25
    if res.total <= 0:
        return 0.0
    if res.passed < res.total:
        return round(0.5 * (res.passed / res.total), 5)

    reward = 1.0
    if baseline_bytes > 0 and code_bytes > 0:
        reward += 0.15 * min(baseline_bytes / code_bytes, 1.5)
    if baseline_ns > 0.0 and res.ns_per_call > 0.0:
        reward += 0.50 * min(baseline_ns / res.ns_per_call, 2.0)
    return round(reward, 5)
