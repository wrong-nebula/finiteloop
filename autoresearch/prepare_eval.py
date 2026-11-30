"""IMMUTABLE evaluation & verification harness (Karpathy autoresearch `prepare.py` equivalent).

DO NOT MODIFY during autoresearch experiments — all experiments are judged by this exact harness.

Supports two execution backends:
  1. `unicorn`    — 100% self-contained on Google Colab CPU via Unicorn ARM64 + exact executed insn count.
  2. `remote_mac` — Real Apple Silicon native JIT execution via your Mac's `verifier/server.py` (M1/M2/M3/M4/M5!).
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests

CODE_ADDR = 0x0010_0000
STACK_ADDR = 0x0020_0000
STACK_SIZE = 0x0001_0000
SENTINEL_LR = 0x000F_0000
MAX_INSNS_PER_CALL = 2000

SYSTEM_MSG_X86 = (
    "You are an Apple Silicon ARM64 machine-code compiler. "
    "Translate the given x86_64 leaf function (ABI: uint64_t fn(x0..x5)) into valid, "
    "fast, compact ARM64 machine code ending in `ret`. Output ONLY raw hex, no explanation."
)

SYSTEM_MSG_SPEC = (
    "You are an Apple Silicon ARM64 machine-code compiler. "
    "Compile the given specification (ABI: uint64_t fn(x0..x5)) directly into valid, "
    "fast, compact ARM64 machine code ending in `ret`. Output ONLY raw hex, no explanation."
)


def format_prompt(
    row: dict[str, Any],
    task: str = "x86_to_arm64",
    target_format: str = "spaced_bytes",
    use_paraphrase: bool = False,
) -> list[dict[str, str]]:
    if target_format == "spaced_bytes":
        fmt_hint = "Format: space-separated lowercase hex bytes (little-endian)."
    elif target_format == "asm_then_u32":
        fmt_hint = (
            "Format: emit ARM64 assembly inside <asm>...</asm>, then the exact "
            "space-separated 8-hex-digit 32-bit ARM64 instruction words inside <hex>...</hex>."
        )
    else:
        fmt_hint = "Format: space-separated 8-hex-digit 32-bit ARM64 instruction words."
    if task == "spec_to_arm64" or (task == "both" and row.get("seen_prompt")):
        spec = row.get("seen_prompt", "")
        if use_paraphrase:
            paras = json.loads(row.get("paraphrase_prompts_json", "[]") or "[]")
            if paras:
                spec = paras[0]
        user = f"ABI: arm64-u64-reg (x0..x5 -> x0)\n{fmt_hint}\nSpec: {spec}"
        return [{"role": "system", "content": SYSTEM_MSG_SPEC}, {"role": "user", "content": user}]

    user = (
        f"ABI: arm64-u64-reg (x0..x5 -> x0)\n{fmt_hint}\n"
        f"x86_64 bytes: {row['x86_64_spaced']}\n"
        f"x86_64 asm:\n{row.get('x86_64_asm', '')}"
    )
    return [{"role": "system", "content": SYSTEM_MSG_X86}, {"role": "user", "content": user}]


def get_target_text(row: dict[str, Any], target_format: str = "spaced_bytes") -> str:
    if target_format == "asm_then_u32":
        asm = row.get("arm64_asm", "").strip()
        return f"<asm>\n{asm}\n</asm>\n<hex>\n{row['arm64_u32_words']}\n</hex>"
    return row["arm64_u32_words"] if target_format == "u32_words" else row["arm64_spaced"]


def decode_candidate_bytes(text: str, target_format: str = "spaced_bytes") -> bytes | None:
    if not text:
        return None
    cleaned = text.strip()
    if target_format == "asm_then_u32":
        m = re.search(r"<hex>\s*(.*?)\s*</hex>", cleaned, re.S | re.I)
        if m:
            cleaned = m.group(1).strip()
        elif "<hex>" in cleaned.lower():
            cleaned = re.split(r"<hex>", cleaned, flags=re.I)[-1].strip()
        else:
            # Fallback: try last non-empty line if it looks like u32 words
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            cleaned = lines[-1] if lines else ""
        target_format = "u32_words"

    if "```" in cleaned:
        parts = cleaned.split("```")
        cleaned = parts[1] if len(parts) >= 3 else cleaned.replace("```", "")
        cleaned = re.sub(r"^[a-zA-Z0-9_-]+\n", "", cleaned.strip())
    # Strip any trailing commentary after first newline if model rambles
    first_line = cleaned.splitlines()[0].strip() if cleaned.splitlines() else ""
    if not first_line:
        return None

    if target_format == "u32_words":
        toks = [t.removeprefix("0x").removeprefix("0X") for t in first_line.split() if t]
        if not toks or len(toks) > 128:
            return None
        out = bytearray()
        for t in toks:
            if len(t) != 8 or not re.fullmatch(r"[0-9a-fA-F]{8}", t):
                return None
            out.extend(int(t, 16).to_bytes(4, "little"))
        return bytes(out)

    compact = re.sub(r"0[xX]", "", first_line)
    compact = re.sub(r"[\s,:_-]+", "", compact)
    if not compact or (len(compact) % 8) != 0 or len(compact) > 1024:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]+", compact):
        return None
    return bytes.fromhex(compact)


def _unicorn_eval_one(args: tuple[str, str, list[list[int]], list[int], int, int]) -> dict[str, Any]:
    """Run one candidate ARM64 function inside Unicorn ARM64 on CPU."""
    raw_text, target_format, inputs, expected, baseline_bytes, baseline_insns = args
    code = decode_candidate_bytes(raw_text, target_format)
    if code is None:
        return {"ok": False, "reason": "malformed_hex", "passed": 0, "total": len(inputs), "reward": -1.0,
                "code_bytes": 0, "metric": 0.0}

    # Quick check: must contain at least one `ret` (0xd65f03c0)
    words = [int.from_bytes(code[i : i + 4], "little") for i in range(0, len(code), 4)]
    if 0xD65F03C0 not in words:
        return {"ok": False, "reason": "no_ret", "passed": 0, "total": len(inputs), "reward": -0.5,
                "code_bytes": len(code), "metric": 0.0}

    try:
        from unicorn import UC_ARCH_ARM64, UC_MODE_ARM, Uc, UcError
        from unicorn.arm64_const import (
            UC_ARM64_REG_LR,
            UC_ARM64_REG_SP,
            UC_ARM64_REG_X0,
            UC_ARM64_REG_X1,
            UC_ARM64_REG_X2,
            UC_ARM64_REG_X3,
            UC_ARM64_REG_X4,
            UC_ARM64_REG_X5,
        )
    except ImportError as exc:
        raise RuntimeError("Install unicorn on Colab: pip install unicorn") from exc

    mu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
    mu.mem_map(CODE_ADDR, 0x10000)
    mu.mem_map(STACK_ADDR, STACK_SIZE)
    mu.mem_write(CODE_ADDR, code)

    passed = 0
    total_insns = 0
    counted_vecs = 0
    reg_ids = [UC_ARM64_REG_X0, UC_ARM64_REG_X1, UC_ARM64_REG_X2, UC_ARM64_REG_X3, UC_ARM64_REG_X4, UC_ARM64_REG_X5]
    from unicorn import UC_HOOK_CODE
    from unicorn.arm64_const import UC_ARM64_REG_PC

    for idx, (vec, exp) in enumerate(zip(inputs, expected)):
        mu.reg_write(UC_ARM64_REG_SP, STACK_ADDR + STACK_SIZE - 0x100)
        mu.reg_write(UC_ARM64_REG_LR, SENTINEL_LR)
        for rid, val in zip(reg_ids, vec):
            mu.reg_write(rid, int(val) & 0xFFFFFFFFFFFFFFFF)
        step_counter = [0]

        def _hook_code(_uc, _addr, _sz, _user):
            step_counter[0] += 1

        # Count dynamic instructions on the first 8 vectors; run remaining 56 at pure C speed
        hook = mu.hook_add(UC_HOOK_CODE, _hook_code) if idx < 8 else None
        try:
            mu.emu_start(CODE_ADDR, SENTINEL_LR, count=MAX_INSNS_PER_CALL)
        except UcError:
            if hook is not None:
                mu.hook_del(hook)
            return {"ok": False, "reason": "crashed", "passed": 0, "total": len(inputs), "reward": -0.25,
                    "code_bytes": len(code), "metric": 0.0}
        if hook is not None:
            mu.hook_del(hook)
            total_insns += step_counter[0]
            counted_vecs += 1

        if mu.reg_read(UC_ARM64_REG_PC) != SENTINEL_LR:
            return {"ok": False, "reason": "timeout", "passed": 0, "total": len(inputs), "reward": -0.25,
                    "code_bytes": len(code), "metric": 0.0}
        out = mu.reg_read(UC_ARM64_REG_X0) & 0xFFFFFFFFFFFFFFFF
        if out == (int(exp) & 0xFFFFFFFFFFFFFFFF):
            passed += 1

    total = len(inputs)
    avg_insns = total_insns / max(1, counted_vecs)
    if passed < total:
        reward = round(0.5 * (passed / max(total, 1)), 5)
        return {"ok": True, "reason": "wrong_output", "passed": passed, "total": total, "reward": reward,
                "code_bytes": len(code), "metric": avg_insns}

    size_bonus = 0.15 * min(baseline_bytes / max(len(code), 1), 1.5) if baseline_bytes > 0 else 0.0
    speed_bonus = 0.50 * min(baseline_insns / max(avg_insns, 1.0), 2.0) if baseline_insns > 0 else 0.0
    return {
        "ok": True,
        "reason": "exact_pass",
        "passed": passed,
        "total": total,
        "reward": round(1.0 + size_bonus + speed_bonus, 5),
        "code_bytes": len(code),
        "metric": avg_insns,
    }


def is_constant_time_arm64_bytes(code: bytes) -> bool:
    """Fast static constant-time check for ARM64 leaf bytes: no branches, no udiv/sdiv, no loads/stores."""
    if not code or (len(code) % 4) != 0:
        return False
    has_ret = False
    for i in range(0, len(code), 4):
        w = int.from_bytes(code[i : i + 4], "little")
        if w == 0xD65F03C0:
            has_ret = True
            continue
        if w == 0xD503201F or (w & 0xFFFFFF3F) == 0xD503241F:
            continue
        op0 = (w >> 25) & 0xF
        if op0 in (0x4, 0x6, 0xC, 0xE):  # Loads/stores
            return False
        if op0 in (0xA, 0xB):  # Any branch / system instruction
            return False
        if (w & 0x7FE0FC00) == 0x1AC00800:  # UDIV / SDIV
            return False
    return has_ret


def verify_candidates(
    candidates: list[str],
    rows: list[dict[str, Any]],
    target_format: str = "spaced_bytes",
    verifier_mode: str = "unicorn",
    remote_url: str = "",
    remote_token: str = "",
    size_weight: float = 0.15,
    speed_weight: float = 0.50,
    ct_weight: float = 0.0,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Batch-verify candidate ARM64 completions via Unicorn (Colab) or Remote Mac M1 JIT."""
    if verifier_mode == "remote_mac" and remote_url:
        payload_items = []
        for cand, row in zip(candidates, rows):
            raw_bytes = decode_candidate_bytes(cand, target_format)
            payload_items.append(
                {
                    "code_hex": raw_bytes.hex() if raw_bytes else "INVALID",
                    "format": "bytes",
                    "inputs": json.loads(row["test_inputs_json"]),
                    "expected": [int(x) for x in json.loads(row["test_outputs_json"])],
                    "bench_iters": 300,
                    "baseline_bytes": int(row["arm64_bytes"]),
                    "baseline_ns": float(row["baseline_ns"]),
                }
            )
        headers = {"Content-Type": "application/json"}
        if remote_token:
            headers["Authorization"] = f"Bearer {remote_token}"
        resp = requests.post(
            remote_url.rstrip("/") + "/verify_batch",
            headers=headers,
            json={"items": payload_items},
            timeout=60,
        )
        resp.raise_for_status()
        out = []
        for r, row in zip(resp.json()["results"], rows):
            r_copy = dict(r)
            # Re-apply configurable reward weights cleanly
            if r_copy["ok"] and r_copy["passed"] == r_copy["total"] and r_copy["total"] > 0:
                sb = size_weight * min(int(row["arm64_bytes"]) / max(r_copy["code_bytes"], 1), 1.5)
                sp = (
                    speed_weight * min(float(row["baseline_ns"]) / max(r_copy["ns_per_call"], 1e-6), 2.0)
                    if r_copy["ns_per_call"] > 0 and float(row["baseline_ns"]) > 0
                    else 0.0
                )
                r_copy["reward"] = round(1.0 + sb + sp, 5)
                r_copy["reason"] = "exact_pass"
                r_copy["metric"] = r_copy["ns_per_call"]
            elif r_copy["ok"] and r_copy["passed"] < r_copy["total"]:
                r_copy["reason"] = "wrong_output"
                r_copy["metric"] = 0.0
            else:
                r_copy["metric"] = 0.0
            out.append(r_copy)
        return out

    # Local Unicorn ARM64 execution (in-process to avoid CUDA fork deadlocks; ~0.8 ms/candidate!)
    jobs = []
    for cand, row in zip(candidates, rows):
        inputs = json.loads(row["test_inputs_json"])
        expected = [int(x) for x in json.loads(row["test_outputs_json"])]
        jobs.append(
            (cand, target_format, inputs, expected, int(row["arm64_bytes"]), int(row["arm64_insns"]))
        )
    results = [_unicorn_eval_one(j) for j in jobs]

    # Re-apply reward weights if non-default (+ optional branchless constant-time superopt bonus)
    for cand, r, row in zip(candidates, results, rows):
        if r["reason"] == "exact_pass":
            sb = size_weight * min(int(row["arm64_bytes"]) / max(r["code_bytes"], 1), 1.5)
            sp = speed_weight * min(int(row["arm64_insns"]) / max(r["metric"], 1.0), 2.0) if r["metric"] > 0 else 0.0
            ct_bonus = 0.0
            if ct_weight > 0.0:
                cand_raw = decode_candidate_bytes(cand, target_format)
                base_raw = bytes.fromhex(row["arm64_hex"]) if row.get("arm64_hex") else b""
                if cand_raw and is_constant_time_arm64_bytes(cand_raw) and base_raw and not is_constant_time_arm64_bytes(base_raw):
                    ct_bonus = ct_weight
            r["reward"] = round(1.0 + sb + sp + ct_bonus, 5)
    return results


def load_split(data_dir: Path, split: str, task: str) -> list[dict[str, Any]]:
    rows = pq.read_table(data_dir / f"{split}.parquet").to_pylist()
    if task == "spec_to_arm64":
        rows = [r for r in rows if r.get("seen_prompt")]
    return rows


def evaluate_predictions(
    predictions: list[str],
    rows: list[dict[str, Any]],
    target_format: str = "spaced_bytes",
    verifier_mode: str = "unicorn",
    remote_url: str = "",
    remote_token: str = "",
) -> dict[str, Any]:
    """Compute immutable autoresearch benchmark metrics."""
    res = verify_candidates(
        predictions,
        rows,
        target_format=target_format,
        verifier_mode=verifier_mode,
        remote_url=remote_url,
        remote_token=remote_token,
    )
    n = max(len(res), 1)
    exact = sum(1 for r in res if r["reason"] == "exact_pass")
    valid_hex = sum(1 for r in res if r["reason"] not in ("malformed_hex", "bad_hex"))
    beat_bytes = sum(
        1 for r, row in zip(res, rows)
        if r["reason"] == "exact_pass" and r["code_bytes"] <= int(row["arm64_bytes"])
    )
    beat_speed = sum(
        1 for r, row in zip(res, rows)
        if r["reason"] == "exact_pass"
        and r["metric"] > 0
        and (
            (verifier_mode == "remote_mac" and r["metric"] <= float(row["baseline_ns"]))
            or (verifier_mode != "remote_mac" and r["metric"] <= float(row["arm64_insns"]))
        )
    )
    taxonomy: dict[str, int] = {}
    for r in res:
        k = r["reason"]
        taxonomy[k] = taxonomy.get(k, 0) + 1

    pass_at_1 = exact / n
    beat_b_rate = beat_bytes / n
    beat_s_rate = beat_speed / n
    # Primary scalar objective for Karpathy autoresearch (higher is better)
    val_score = pass_at_1 + 0.15 * beat_b_rate + 0.25 * beat_s_rate

    return {
        "val_score": round(val_score, 6),
        "val_pass_at_1": round(pass_at_1, 6),
        "val_valid_hex": round(valid_hex / n, 6),
        "val_beat_bytes": round(beat_b_rate, 6),
        "val_beat_speed": round(beat_s_rate, 6),
        "n_eval": len(res),
        "taxonomy": taxonomy,
    }
