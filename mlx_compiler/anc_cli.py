"""Offline, Agent-Friendly Apple Silicon MLX Neural Compiler CLI (`anc_cli.py`).

Designed for both humans and LLM/coding agents:
  - `--json` emits a single strict JSON object on stdout (all progress/noise suppressed).
  - Semantic exit codes: `0` = verified pass, `2` = no candidate passed (retryable; inspect
    `diagnostics.top_candidates` including disassembly + `first_failure` counterexample), `1` = error.
  - `capabilities --json` self-describes the ABI contract, available offline adapters, and CLI schema.
  - Full agentic generate -> diagnose -> repair -> verify loop:
      1. `compile-spec` / `compile-x86` / `compile-test-id`: Best-of-N MLX GPU generation + M1 JIT verification.
      2. `verify`: directly verify, disassemble, benchmark vs Clang, and emit `.o` for any raw ARM64 `u32_words`.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Suppress noisy HF/tokenizer output so `--json` stdout stays strictly valid JSON
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from autoresearch.prepare_eval import decode_candidate_bytes, format_prompt
except ImportError:
    def decode_candidate_bytes(text: str, target_format: str = "u32_words") -> bytes | None:
        cleaned = re.sub(r"[^0-9a-fA-F\s,]", " ", text or "")
        toks = [t for t in re.split(r"[\s,]+", cleaned) if t]
        if not toks:
            return None
        if target_format == "u32_words":
            out = bytearray()
            for t in toks:
                if len(t) != 8:
                    return None
                out.extend(int(t, 16).to_bytes(4, "little"))
            return bytes(out)
        hex_str = "".join(toks)
        if len(hex_str) % 2 != 0:
            return None
        return bytes.fromhex(hex_str)

    def format_prompt(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
        raise ImportError("format_prompt requires optional `pyarrow` / training extras (`pip install -e '.[train]'`)")
from eval.m1_interleaved_qd import interleaved_benchmark
from pipeline.extract_universal_leaves import (
    parse_macho_functions,
    trim_arm64_trailing_nops,
    trim_x86_trailing_padding,
)
from verifier.client import ARM64VerifierPool, is_constant_time_arm64, is_pure_register_leaf_arm64

BASE_MLX_REPO = "mlx-community/Qwen2.5-Coder-0.5B-Instruct-8bit"
ADAPTERS = {
    "x86_to_arm64": ROOT / "mlx_adapters" / "exp52_r6_x86_to_arm64",
    "spec_to_arm64": ROOT / "mlx_adapters" / "exp51_r6_spec_to_arm64",
    "spec_para_to_arm64": ROOT / "mlx_adapters" / "exp51_r6_spec_to_arm64",
    "sse_to_neon": ROOT / "mlx_adapters" / "exp60_r7_sse_to_neon",
    "cegis_repair": ROOT / "mlx_adapters" / "exp61_r7_cegis_repair",
    "surgical_patch": ROOT / "mlx_adapters" / "exp70_r8_surgical_patch_sft",
    "neon_cegis": ROOT / "mlx_adapters" / "exp80_r9_neon_cegis",
}
OBJDUMP_INSN_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s*\t(.*)$")
_HW_INFO_CACHE: dict[str, Any] | None = None


def detect_apple_silicon() -> dict[str, Any]:
    """Dynamically probe Apple Silicon generation (M1–M5), core topology, RAM, and ARM64 ISA extensions."""
    global _HW_INFO_CACHE
    if _HW_INFO_CACHE is not None:
        return _HW_INFO_CACHE

    def _sysctl(key: str) -> str | None:
        try:
            from verifier.toolchain import find_sysctl

            out = subprocess.check_output([find_sysctl(), "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
            return out if out else None
        except Exception:
            return None

    brand = _sysctl("machdep.cpu.brand_string") or "Apple Silicon ARM64"
    phys_cores = int(_sysctl("hw.physicalcpu") or 0)
    p_cores = int(_sysctl("hw.perflevel0.physicalcpu") or 0)
    e_cores = int(_sysctl("hw.perflevel1.physicalcpu") or 0)
    mem_bytes = int(_sysctl("hw.memsize") or 0)

    isa_flags = {
        "NEON": _sysctl("hw.optional.neon") == "1",
        "FEAT_SHA3": _sysctl("hw.optional.arm.FEAT_SHA3") == "1",
        "FEAT_DotProd": _sysctl("hw.optional.arm.FEAT_DotProd") == "1",
        "FEAT_FP16": _sysctl("hw.optional.arm.FEAT_FP16") == "1",
        "FEAT_BF16": _sysctl("hw.optional.arm.FEAT_BF16") == "1",
        "FEAT_I8MM": _sysctl("hw.optional.arm.FEAT_I8MM") == "1",
        "FEAT_SME": _sysctl("hw.optional.arm.FEAT_SME") == "1",
        "FEAT_SME2": _sysctl("hw.optional.arm.FEAT_SME2") == "1",
    }
    _HW_INFO_CACHE = {
        "chip": brand,
        "physical_cores": phys_cores,
        "p_cores": p_cores,
        "e_cores": e_cores,
        "unified_memory_gib": round(mem_bytes / (1024**3), 1) if mem_bytes else None,
        "isa_extensions": [k for k, v in isa_flags.items() if v],
        "isa_map": isa_flags,
    }
    return _HW_INFO_CACHE


def load_fused_mlx_compiler(task: str, adapter_override: Path | None = None, quiet: bool = False):
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_unflatten

    # Cap Metal buffer cache so local runs stay gentle on macOS unified memory & CoreAudio
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(256 * 1024 * 1024)
    elif hasattr(mx.metal, "set_cache_limit"):
        mx.metal.set_cache_limit(256 * 1024 * 1024)

    adapter_path = adapter_override or ADAPTERS[task]
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"MLX adapter not found at {adapter_path}. Run `python3 mlx_compiler/convert_peft_to_mlx.py` first."
        )
    sink = io.StringIO()
    ctx = contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()
    with ctx:
        model, tokenizer = mlx_lm.load(BASE_MLX_REPO, adapter_path=str(adapter_path))
        fused = [(k, m.fuse(dequantize=False)) for k, m in model.named_modules() if hasattr(m, "fuse")]
        if fused:
            model.update_modules(tree_unflatten(fused))
            mx.eval(model.parameters())
    return model, tokenizer


def _parse_objdump_insns(objdump_text: str) -> list[str]:
    insns: list[str] = []
    for ln in objdump_text.splitlines():
        m = OBJDUMP_INSN_RE.match(ln)
        if m:
            insns.append(m.group(1).strip())
    return insns


def disassemble_arm64(raw: bytes) -> list[str]:
    from verifier.toolchain import find_clang, find_objdump, toolchain_env

    with tempfile.TemporaryDirectory() as td:
        s_path = Path(td) / "fn.s"
        o_path = Path(td) / "fn.o"
        words = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)]
        s_path.write_text(".text\n.globl _anc_fn\n_anc_fn:\n" + "\n".join(f"  .long 0x{w:08x}" for w in words) + "\n")
        env = toolchain_env()
        subprocess.run([find_clang(), "-arch", "arm64", "-c", str(s_path), "-o", str(o_path)], check=True, env=env)
        out = subprocess.check_output([find_objdump(), "-d", "--no-show-raw-insn", str(o_path)], text=True, env=env)
        return _parse_objdump_insns(out)


def emit_macho_object(raw: bytes, out_path: Path, symbol: str = "_anc_fn") -> None:
    from verifier.toolchain import find_clang, toolchain_env

    with tempfile.TemporaryDirectory() as td:
        s_path = Path(td) / "fn.s"
        words = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)]
        s_path.write_text(
            f".text\n.p2align 2\n.globl {symbol}\n{symbol}:\n"
            + "\n".join(f"  .long 0x{w:08x}" for w in words)
            + "\n"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([find_clang(), "-arch", "arm64", "-c", str(s_path), "-o", str(out_path)], check=True, env=toolchain_env())


def generate_candidates(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    n_samples: int = 8,
    max_tokens: int = 72,
    temperature: float = 0.85,
    *,
    prefix_cache: Any = None,
    use_prefix_cache: bool = True,
) -> tuple[list[str], float]:
    if prefix_cache is not None or use_prefix_cache:
        from mlx_compiler.kv_prefix_cache import MLXPrefixKVCache

        kv = prefix_cache if prefix_cache is not None else MLXPrefixKVCache(model, tokenizer)
        candidates, stats = kv.generate_best_of_n(
            messages,
            n_samples=n_samples,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
        )
        return candidates, stats.total_ms

    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_str)

    t0 = time.perf_counter()
    greedy = mlx_lm.generate(
        model, tokenizer, prompt=prompt_ids, max_tokens=max_tokens, sampler=make_sampler(temp=0.0), verbose=False
    ).strip()
    candidates = [greedy]

    if n_samples > 1:
        resp = mlx_lm.batch_generate(
            model,
            tokenizer,
            [prompt_ids] * (n_samples - 1),
            max_tokens=max_tokens,
            sampler=make_sampler(temp=temperature, top_p=0.95),
        )
        candidates.extend(t.strip() for t in resp.texts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return candidates, elapsed_ms


def compile_c_to_both_arches(c_code: str) -> tuple[str, str, bytes]:
    """Compile a C leaf function `uint64_t fn(...)` with Apple Clang -O2 for x86_64 and arm64."""
    from verifier.toolchain import find_clang, find_objdump, toolchain_env

    full_c = "#include <stdint.h>\n#include <stdbool.h>\n" + c_code + "\n"
    env = toolchain_env()
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "fn.c"
        src.write_text(full_c)
        x86_o = Path(td) / "x86.o"
        arm_o = Path(td) / "arm.o"
        subprocess.run([find_clang(), "-O2", "-arch", "x86_64", "-c", str(src), "-o", str(x86_o)], check=True, env=env)
        subprocess.run([find_clang(), "-O2", "-arch", "arm64", "-c", str(src), "-o", str(arm_o)], check=True, env=env)

        x86_buf = x86_o.read_bytes()
        arm_buf = arm_o.read_bytes()
        x86_fns = parse_macho_functions(memoryview(x86_buf), 0, len(x86_buf))
        arm_fns = parse_macho_functions(memoryview(arm_buf), 0, len(arm_buf))
        x86_fn = next(f for f in x86_fns.values() if f.raw)
        arm_fn = next(f for f in arm_fns.values() if f.raw)

        x86_raw = trim_x86_trailing_padding(x86_fn.raw)
        arm_raw = trim_arm64_trailing_nops(arm_fn.raw)
        x86_obj_out = subprocess.check_output([find_objdump(), "-d", "--no-show-raw-insn", str(x86_o)], text=True, env=env)
        x86_asm = "\n".join(_parse_objdump_insns(x86_obj_out))
        x86_spaced = " ".join(f"{b:02x}" for b in x86_raw)
        return x86_spaced, x86_asm, arm_raw


def assemble_x86_snippet(x86_asm: str) -> tuple[str, str]:
    """Assemble raw x86_64 assembly instructions (AT&T or Intel syntax) into bytes + canonical objdump text."""
    from verifier.toolchain import find_clang, find_objdump, toolchain_env

    env = toolchain_env()
    with tempfile.TemporaryDirectory() as td:
        s_path = Path(td) / "x86.s"
        o_path = Path(td) / "x86.o"
        body = x86_asm.strip().replace(";", "\n")
        # Auto-detect Intel syntax when no `%` register sigils appear
        intel_hdr = ".intel_syntax noprefix\n" if ("%" not in body and re.search(r"\b(xmm\d+|ymm\d+|r[a-d]x|r[sd]i|r[89]|r1[0-5]|e[a-d]x|e[sd]i)\b", body)) else ""
        s_path.write_text(f".text\n{intel_hdr}.globl _fn\n_fn:\n{body}\n")
        subprocess.run(
            [find_clang(), "-arch", "x86_64", "-msse4.2", "-mavx2", "-c", str(s_path), "-o", str(o_path)],
            check=True,
            env=env,
        )
        buf = o_path.read_bytes()
        fns = parse_macho_functions(memoryview(buf), 0, len(buf))
        fn = next(f for f in fns.values() if f.raw)
        raw = trim_x86_trailing_padding(fn.raw)
        obj_out = subprocess.check_output([find_objdump(), "-d", "--no-show-raw-insn", str(o_path)], text=True, env=env)
        return " ".join(f"{b:02x}" for b in raw), "\n".join(_parse_objdump_insns(obj_out))


def default_test_vectors(seed: int = 1234) -> list[list[int]]:
    rng = random.Random(seed)
    vecs = [[i, 0, 0, 0, 0, 0] for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 31, 32, 63, 64, 255, (1 << 64) - 1)]
    vecs += [[0, i, i, 0, 0, 0] for i in (0, 1, 2, 3, 5, 7, 16, 255)]
    vecs += [[rng.getrandbits(64) for _ in range(6)] for _ in range(48)]
    return vecs


def parse_tests_json(raw_json: str) -> tuple[list[list[int]], list[int]]:
    items = json.loads(raw_json)
    inputs: list[list[int]] = []
    expected: list[int] = []
    for it in items:
        vec = [int(v) & 0xFFFFFFFFFFFFFFFF for v in it["inputs"]]
        while len(vec) < 6:
            vec.append(0)
        inputs.append(vec[:6])
        expected.append(int(it["expected"]) & 0xFFFFFFFFFFFFFFFF)
    return inputs, expected


def select_best_verified(
    candidates: list[str],
    inputs: list[list[int]] | None = None,
    expected: list[int] | None = None,
    baseline_arm64: bytes | None = None,
    interleave_rounds: int = 7,
    require_constant_time: bool = False,
    pool: ARM64VerifierPool | None = None,
) -> dict[str, Any]:
    owns_pool = pool is None
    if pool is None:
        pool = ARM64VerifierPool(num_workers=1)
    try:
        valid_parsed: list[tuple[int, bytes, str]] = []
        seen_hex: set[str] = set()
        reject_reasons: dict[str, int] = {}
        for idx, text in enumerate(candidates):
            raw = decode_candidate_bytes(text, "u32_words")
            if not raw:
                reject_reasons["malformed_hex"] = reject_reasons.get("malformed_hex", 0) + 1
                continue
            hx = raw.hex()
            if hx in seen_hex:
                continue
            seen_hex.add(hx)
            if require_constant_time:
                ok_leaf, reason = is_constant_time_arm64(raw)
            else:
                ok_leaf, reason = is_pure_register_leaf_arm64(raw)
            if ok_leaf:
                valid_parsed.append((idx, raw, text))
            else:
                reject_reasons[reason] = reject_reasons.get(reason, 0) + 1

        if inputs is not None and expected is not None:
            passing: list[tuple[int, bytes, str, float, int, int]] = []
            near_misses: list[dict[str, Any]] = []
            for idx, raw, text in valid_parsed:
                r = pool.verify_one(raw.hex(), inputs, expected, bench_iters=300, return_outputs=True)
                if r.ok and r.passed == r.total:
                    passing.append((idx, raw, text, r.ns_per_call, r.passed, r.total))
                else:
                    key = r.reason if (r.reason and r.reason != "ok") else "wrong_output"
                    reject_reasons[key] = reject_reasons.get(key, 0) + 1
                    first_fail = None
                    if r.outputs and len(r.outputs) == len(expected):
                        for inp, exp_v, act_v in zip(inputs, expected, r.outputs):
                            if int(act_v) != int(exp_v):
                                first_fail = {"inputs": inp, "expected": int(exp_v), "actual": int(act_v)}
                                break
                    near_misses.append(
                        {
                            "sample_idx": idx,
                            "u32_words": text,
                            "bytes": len(raw),
                            "passed": r.passed,
                            "total": r.total,
                            "reason": key,
                            "disassembly": disassemble_arm64(raw),
                            "first_failure": first_fail,
                        }
                    )

            if not passing:
                near_misses.sort(key=lambda d: (-d["passed"], d["bytes"]))
                best_p = f"{near_misses[0]['passed']}/{near_misses[0]['total']}" if near_misses else f"0/{len(inputs)}"
                return {
                    "verified": False,
                    "diagnostics": {
                        "total_samples": len(candidates),
                        "unique_valid_leaf": len(valid_parsed),
                        "best_partial_pass": best_p,
                        "reject_reasons": reject_reasons,
                        "top_candidates": near_misses[:3],
                        "retry_hint": (
                            "Inspect `top_candidates[0].disassembly` and `first_failure`; "
                            "retry with higher `--n` / `--temperature 0.95`, refine the spec, or patch the u32 words and run `anc_cli.py verify`."
                        ),
                    },
                }

            passing.sort(key=lambda t: (len(t[1]), t[3]))
            win_idx, win_raw, win_text, win_ns, passed, total = passing[0]
            bench = None
            if baseline_arm64 is not None:
                bench = interleaved_benchmark(
                    pool, baseline_arm64.hex(), win_raw.hex(), inputs, expected, rounds=interleave_rounds, bench_iters=1200
                )
            return {
                "verified": True,
                "winner_sample_idx": win_idx,
                "winner_bytes": win_raw,
                "winner_text": win_text,
                "winner_ns": round(win_ns, 3),
                "passed": passed,
                "total": total,
                "interleaved_bench": bench,
                "diagnostics": {
                    "total_samples": len(candidates),
                    "unique_valid_leaf": len(valid_parsed),
                    "unique_passing": len(passing),
                    "reject_reasons": reject_reasons,
                },
            }

        if not valid_parsed:
            return {
                "verified": False,
                "diagnostics": {
                    "total_samples": len(candidates),
                    "unique_valid_leaf": 0,
                    "reject_reasons": reject_reasons,
                    "greedy_raw": candidates[0] if candidates else "",
                },
            }
        win_idx, win_raw, win_text = valid_parsed[0]
        smoke_vecs = [[i, i + 1, 0, 0, 0, 0] for i in range(8)]
        r = pool.verify_one(win_raw.hex(), smoke_vecs, expected=None, bench_iters=300, return_outputs=True)
        return {
            "verified": bool(r.ok),
            "smoke_only": True,
            "winner_sample_idx": win_idx,
            "winner_bytes": win_raw,
            "winner_text": win_text,
            "winner_ns": round(r.ns_per_call, 3),
            "smoke_io": [{"x0": v[0], "x1": v[1], "out": int(o)} for v, o in zip(smoke_vecs, r.outputs or [])],
            "diagnostics": {
                "total_samples": len(candidates),
                "unique_valid_leaf": len(valid_parsed),
                "reject_reasons": reject_reasons,
            },
        }
    finally:
        if owns_pool:
            pool.close()


def run_surgical_patch_repair(
    *,
    draft_words: list[str],
    x86_asm: str,
    observation: str,
    draft_disasm: list[str] | None = None,
    inputs: list[list[int]] | None = None,
    expected: list[int] | None = None,
    baseline_arm64: bytes | None = None,
    n_samples: int = 8,
    temperature: float = 0.80,
    max_rounds: int = 2,
    use_prefix_cache: bool = True,
    prefix_cache: Any = None,
    model_and_tokenizer: tuple[Any, Any] | None = None,
    quiet: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the Round 8/8.5 `surgical_patch` MLX adapter with append-only KV-prefix caching."""
    from mlx_compiler.kv_prefix_cache import MLXPrefixKVCache
    from mlx_compiler.surgical_patch import (
        SYSTEM_MSG_SURGICAL_PATCH,
        apply_surgical_patch,
        format_surgical_patch_prompt,
        parse_surgical_patch,
    )

    if model_and_tokenizer is not None:
        model, tok = model_and_tokenizer
    else:
        model, tok = load_fused_mlx_compiler("surgical_patch", quiet=quiet)

    kv: MLXPrefixKVCache | None = None
    if prefix_cache is not None:
        kv = prefix_cache
    elif use_prefix_cache:
        kv = MLXPrefixKVCache(model, tok)

    max_rounds = max(1, int(max_rounds))
    prior_attempts: list[dict[str, str]] = []
    seen_words: set[str] = set()
    total_gen_ms = 0.0
    total_valid_syntax = 0
    total_unique_cands = 0
    rounds_used = 0
    winning_patch: str | None = None
    res: dict[str, Any] = {"verified": False, "diagnostics": {}}

    for r_idx in range(1, max_rounds + 1):
        rounds_used = r_idx
        user_prompt = format_surgical_patch_prompt(
            abi="arm64-u64-reg (x0..x5 -> x0)",
            reference_spec=f"x86_64 assembly:\n{x86_asm}",
            draft_words=draft_words,
            draft_disasm=draft_disasm,
            observation=observation,
            prior_attempts=prior_attempts or None,
        )
        msgs = [
            {"role": "system", "content": SYSTEM_MSG_SURGICAL_PATCH},
            {"role": "user", "content": user_prompt},
        ]
        raw_patches, gen_ms = generate_candidates(
            model,
            tok,
            msgs,
            n_samples=n_samples,
            max_tokens=192,
            temperature=temperature,
            prefix_cache=kv,
            use_prefix_cache=use_prefix_cache,
        )
        total_gen_ms += gen_ms

        patched_cands: list[str] = []
        patch_by_words: dict[str, str] = {}
        valid_patch_syntax = 0
        for txt in raw_patches:
            p = parse_surgical_patch(txt)
            if p is None:
                continue
            valid_patch_syntax += 1
            try:
                pw = apply_surgical_patch(draft_words, p)
            except ValueError:
                continue
            if pw and pw != draft_words:
                joined = " ".join(pw)
                if joined not in seen_words and joined not in patch_by_words:
                    seen_words.add(joined)
                    patch_by_words[joined] = p.format()
                    patched_cands.append(joined)

        total_valid_syntax += valid_patch_syntax
        total_unique_cands += len(patched_cands)

        if not patched_cands:
            res = {
                "verified": False,
                "diagnostics": {
                    "total_samples": len(raw_patches),
                    "valid_patch_syntax": valid_patch_syntax,
                    "applied_unique_candidates": 0,
                },
            }
            if r_idx < max_rounds:
                prior_attempts.append(
                    {
                        "patch": raw_patches[0].strip() if raw_patches else "NONE",
                        "observation": "No valid novel PATCH applied cleanly to DRAFT_WORDS; check indices and 8-hex encodings.",
                    }
                )
            continue

        res = select_best_verified(
            patched_cands, inputs=inputs, expected=expected, baseline_arm64=baseline_arm64
        )
        if res.get("verified"):
            winning_patch = patch_by_words.get(res.get("winner_text", ""))
            break

        if r_idx < max_rounds:
            tc = (res.get("diagnostics") or {}).get("top_candidates") or []
            if tc and tc[0].get("u32_words"):
                best_words = tc[0]["u32_words"]
                ff = tc[0].get("first_failure")
                obs_k = (
                    f"Passed {tc[0].get('passed', 0)}/{tc[0].get('total', len(inputs or []))}; "
                    f"first failure: {json.dumps(ff) if ff else 'mismatch'}."
                )
                prior_attempts.append(
                    {
                        "patch": patch_by_words.get(best_words, best_words),
                        "observation": obs_k,
                    }
                )
            else:
                prior_attempts.append(
                    {
                        "patch": patch_by_words.get(patched_cands[0], patched_cands[0]),
                        "observation": "Candidate rejected by ARM64 MAP_JIT verifier (invalid encoding or fault).",
                    }
                )

    meta: dict[str, Any] = {
        "rescued": bool(res.get("verified")),
        "adapter": str(ADAPTERS["surgical_patch"].name),
        "rounds_used": rounds_used,
        "elapsed_ms": round(total_gen_ms, 1),
        "valid_patch_syntax": total_valid_syntax,
        "applied_unique_candidates": total_unique_cands,
        "winning_patch": winning_patch,
        "use_prefix_cache": bool(kv is not None),
    }
    if kv is not None:
        meta["kv_cache"] = kv.summary()
    return res, meta


def capabilities_payload() -> dict[str, Any]:
    hw = detect_apple_silicon()
    return {
        "tool": "apple-neural-compiler",
        "version": "1.5.0",
        "hardware": f"{hw['chip']} ({hw['unified_memory_gib']} GiB unified, native MLX GPU + MAP_JIT CPU verifier)",
        "silicon": hw,
        "abi": {
            "name": "arm64-u64-reg",
            "signature": "uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5)",
            "neon_abi": {
                "name": "arm64-v128-reg",
                "signature": "uint8x16_t fn(uint8x16_t v0, uint8x16_t v1, uint8x16_t v2, uint8x16_t v3)",
                "z3_domain": "2^512",
            },
            "extended_abis": {
                "arm64-u128-pair": "struct { uint64_t r0, r1; } fn(x0..x5) -- __uint128_t, NSRange, wide mul (Z3 2^384)",
                "arm64-hfa4": "uint64x2x4_t fn(v0..v5) -- 256-bit NEON pairs & CoreGraphics CGRect (d0..d3) (Z3 2^512..2^768)",
                "arm64-mem64-leaf": "uint64_t fn(const uint8_t *in64, uint8_t *out64, uint64_t x2, uint64_t x3) -- PROT_NONE guard-paged 64B RO/RW + bounded loops + Z3 bounds & equiv + dudect",
            },
            "constraints": [
                "Pure register-only leaf function ending in `ret` (0xd65f03c0) for base/NEON ABIs",
                "Guard-paged 64-byte RO `in_buf` / RW `out_buf` + intra-function bounded loops for `arm64-mem64-leaf`",
                "Output encoding: little-endian 32-bit ARM64 instruction words (`u32_words`)",
            ],
        },
        "base_model": BASE_MLX_REPO,
        "adapters": {k: {"path": str(v), "ready": v.exists()} for k, v in ADAPTERS.items()},
        "exit_codes": {"0": "verified_pass", "2": "no_verified_candidate_retryable", "1": "error"},
        "commands": {
            "capabilities": "Emit machine-readable Apple Silicon ISA, ABI, adapters, and CLI contract JSON",
            "compile-spec": "Plain-English spec -> raw ARM64 (+ --tests-json / --verify-c / --cegis / --n / --emit-obj / --json)",
            "compile-x86": "C leaf (--c-code) or raw x86_64 asm (--x86-asm) -> raw ARM64 (+ silicon cross-check / --cegis / surgical_patch / --emit-obj / --json)",
            "patch-repair": "Neural surgical `PATCH` repair of a broken ARM64 draft against C or x86_64 asm (+ M1 MAP_JIT & Z3 check / --emit-obj / --json)",
            "compile-neon": "128-bit SSE4.2/AVX asm (--x86-asm) -> raw Apple Silicon NEON (+ Z3 2^512 proof / --emit-obj / --json)",
            "compile-test-id": "Compile & verify a held-out benchmark function by ID (e.g. univ_00133) (+ --json)",
            "verify": "Verify, disassemble, benchmark, and optionally emit `.o` for any raw scalar ARM64 `u32_words` (zero LLM cost)",
            "verify-neon": "Verify, Z3 `2^512` prove, disassemble, and optionally emit `.o` for any raw 128-bit NEON `u32_words` (zero LLM cost)",
            "verify-mac-wins": "Re-prove all 99 shipped macOS & Apple Clang `-O2` scalar + 128-bit NEON superoptimization wins live on this Mac (MAP_JIT + Z3)",
            "verify-mem": "Run Track 3 extended-ABI suite (`arm64-u128-pair`, `arm64-hfa4`, guard-paged `arm64-mem64-leaf` + loops + Z3 + dudect)",
            "cryptogate": "Track 2 CryptoGate 3-layer constant-time cryptographic CI gate (`audit`, `repair`, `suite` + SHA-256 CT certificates)",
            "opt": "Drop-in ARM64 Mach-O `.o` binary-rewriting superoptimizer & CT hardener (`anc-opt` / `CC=./anc-cc` + SHA-256 proof manifest)",
            "verify-obj-equiv": "Clean-room standalone subprocess re-checker (`verifier/recheck_obj.py`) for `(orig.o, opt.o)` + SMT-LIB2 export & dual-solver replay",
            "ane-check": "TCB-isolated Z3 QF_BV Apple Silicon ANE fixed-point MAC & multi-slice Ozaki exactness prover (`verifier/ane_numerics_z3.py`)",
            "sci-audit": "TCB-isolated ARM64 scalar/vector IEEE-754 scientific correctness verifier (`verifier/sci_fp_z3.py`: `diff-c`, `diff-obj`, `check-spec` + Bitwuzla/Z3 + M1 witness confirmation)",
        },
        "assumptions_and_departures": _get_trust_boundary(),
    }


def _get_trust_boundary() -> dict[str, Any]:
    from verifier.trust_boundary import get_assumptions_and_departures

    return get_assumptions_and_departures()


def _emit_response(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        sys.exit(0 if payload["verified"] else 2)

    print(
        f"=== APPLE SILICON OFFLINE MLX NEURAL COMPILER "
        f"({payload['task']}, N={payload['n_samples']}, {payload['elapsed_ms']:.0f} ms) ==="
    )
    if not payload["verified"]:
        print("STATUS: NO VERIFIED CANDIDATE FOUND (exit 2 — retryable)")
        print("Diagnostics:", json.dumps(payload["diagnostics"], indent=2))
        sys.exit(2)

    w = payload["winner"]
    print(f"STATUS: VERIFIED ON NATIVE APPLE SILICON M1 (sample #{w['sample_idx']}/{payload['n_samples']})")
    print(f"RAW ARM64 U32 WORDS ({w['bytes']} bytes): {w['u32_words']}")
    print("DISASSEMBLY:\n  " + "\n  ".join(w["disassembly"]))
    if "baseline_clang" in payload:
        bc = payload["baseline_clang"]
        b = bc["interleaved_bench"]
        print(
            f"VS APPLE CLANG -O2: bytes={w['bytes']}B/{bc['bytes']}B (identical={bc['identical_bytes']}) | "
            f"M1={b['candidate_median_ns']}ns vs {b['baseline_median_ns']}ns "
            f"(gain={b['median_gain_pct']:+.2f}%, spread={b['spread_pct']:.2f}%, cert_faster={b['certified_faster']})"
        )
    elif w.get("smoke_io"):
        print(f"LIVE M1 SMOKE EXEC ({w['ns_per_call']} ns/call):", w["smoke_io"])
    if w.get("emitted_obj"):
        print(f"EMITTED LINKABLE ARM64 MACH-O OBJECT: {w['emitted_obj']} (symbol {w['symbol']})")


def main() -> None:
    from mlx_compiler.rex_status import StatusReporter, sanitize_segment

    subcmd = sys.argv[1] if len(sys.argv) >= 2 and not sys.argv[1].startswith("-") else "cli"
    is_daemon = subcmd == "bridge"
    with StatusReporter(
        app="finiteloop",
        title=f"anc {subcmd}",
        id=sanitize_segment(subcmd, "cli"),
        auto_start=not is_daemon,
    ) as _rex:
        if is_daemon:
            _rex.idle("listening")
        _run_main(_rex)


def _run_main(_rex: Any) -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "verify-obj-equiv":
        # Hard TCB split: run clean-room re-checker in a completely fresh isolated subprocess
        _rex.working(msg="clean-room obj equivalence recheck")
        recheck_script = ROOT / "verifier" / "recheck_obj.py"
        p = subprocess.run([sys.executable, str(recheck_script), *sys.argv[2:]])
        sys.exit(p.returncode)
    if len(sys.argv) >= 2 and sys.argv[1] == "ane-check":
        # Hard TCB split: run standalone ANE numerics QF_BV verifier in an isolated subprocess
        _rex.working(msg="QF_BV ANE Ozaki verification")
        ane_script = ROOT / "verifier" / "ane_numerics_z3.py"
        p = subprocess.run([sys.executable, str(ane_script), *sys.argv[2:]])
        sys.exit(p.returncode)
    if len(sys.argv) >= 2 and sys.argv[1] == "sci-audit":
        # Hard TCB split: run standalone scalar/vector IEEE-754 scientific correctness verifier in an isolated subprocess
        _rex.working(msg="IEEE-754 scientific audit")
        sci_script = ROOT / "verifier" / "sci_fp_z3.py"
        p = subprocess.run([sys.executable, str(sci_script), *sys.argv[2:]])
        sys.exit(p.returncode)
    if len(sys.argv) >= 2 and sys.argv[1] == "cryptogate":
        _rex.working(msg="CryptoGate constant-time audit")
        from cryptogate.cli import main as cg_main

        sys.exit(cg_main(sys.argv[2:], prog="anc cryptogate"))
    if len(sys.argv) >= 2 and sys.argv[1] == "opt":
        _rex.working(msg="Mach-O/ELF superopt + CT hardener")
        from anc_opt.cli import main as opt_main

        sys.exit(opt_main(sys.argv[2:], prog="anc opt"))
    if len(sys.argv) >= 2 and sys.argv[1] == "bridge":
        from anc_opt.bridge_server import main as bridge_main

        sys.exit(bridge_main(sys.argv[2:], prog="anc bridge"))
    if len(sys.argv) >= 2 and sys.argv[1] == "ct-diff":
        _rex.working(msg="CT build-to-build diff (Zword + Z3)")
        from ct_hunter.runner import main as cth_main

        sys.exit(cth_main(["diff-binary", *sys.argv[2:]], prog="anc"))

    parser = argparse.ArgumentParser(description="Offline, Agent-Friendly Apple Silicon MLX Neural Compiler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capabilities", help="Print machine-readable ABI, adapters, and CLI contract")
    p_cap.add_argument("--json", action="store_true")

    p_spec = sub.add_parser("compile-spec", help="Compile a plain-English spec directly into raw ARM64 machine code")
    p_spec.add_argument("spec", type=str)
    p_spec.add_argument("--n", type=int, default=8, help="Best-of-N candidate samples (1=greedy, 8-16 recommended)")
    p_spec.add_argument("--temperature", type=float, default=0.85)
    p_spec.add_argument("--adapter", choices=["spec_to_arm64", "spec_para_to_arm64"], default="spec_to_arm64")
    p_spec.add_argument("--tests-json", type=str, default=None, help='JSON list of {"inputs":[x0..x5],"expected":y}')
    p_spec.add_argument("--verify-c", type=str, default=None, help="Optional C reference code to cross-verify on M1")
    p_spec.add_argument("--emit-obj", type=Path, default=None, help="Emit linkable arm64 Mach-O .o file")
    p_spec.add_argument("--symbol", type=str, default="_anc_fn")
    p_spec.add_argument("--no-cegis", action="store_true", help="Disable automatic Stage-1 zero-GPU CEGIS rescue on near-misses")
    p_spec.add_argument("--json", action="store_true", help="Emit strict JSON result on stdout (agent mode)")

    p_x86 = sub.add_parser("compile-x86", help="Translate an x86_64 leaf function (C or raw asm) directly to raw ARM64")
    g_x86 = p_x86.add_mutually_exclusive_group(required=True)
    g_x86.add_argument("--c-code", type=str, help="C leaf function `uint64_t fn(...)`")
    g_x86.add_argument("--x86-asm", type=str, help="Raw x86_64 AT&T assembly instructions")
    p_x86.add_argument("--tests-json", type=str, default=None)
    p_x86.add_argument("--n", type=int, default=8)
    p_x86.add_argument("--temperature", type=float, default=0.85)
    p_x86.add_argument("--emit-obj", type=Path, default=None)
    p_x86.add_argument("--symbol", type=str, default="_anc_fn")
    p_x86.add_argument("--no-cegis", action="store_true", help="Disable automatic Stage-1 zero-GPU CEGIS rescue on near-misses")
    p_x86.add_argument("--json", action="store_true")

    p_patch = sub.add_parser("patch-repair", help="Surgically PATCH a broken ARM64 draft against C or x86_64 reference")
    p_patch.add_argument("--draft-words", type=str, required=True, help='Broken ARM64 u32_words draft, e.g. "91003000 d65f03c0"')
    g_patch = p_patch.add_mutually_exclusive_group(required=True)
    g_patch.add_argument("--c-code", type=str, help="C leaf reference function `uint64_t fn(...)`")
    g_patch.add_argument("--x86-asm", type=str, help="Raw x86_64 AT&T assembly reference")
    p_patch.add_argument("--tests-json", type=str, default=None)
    p_patch.add_argument("--n", type=int, default=8)
    p_patch.add_argument("--temperature", type=float, default=0.80)
    p_patch.add_argument("--max-rounds", type=int, default=2, help="Append-only KV-cached CEGIS repair rounds")
    p_patch.add_argument("--no-prefix-cache", action="store_true", help="Disable MLX prefix KV-cache reuse")
    p_patch.add_argument("--emit-obj", type=Path, default=None)
    p_patch.add_argument("--symbol", type=str, default="_anc_fn")
    p_patch.add_argument("--json", action="store_true")

    p_id = sub.add_parser("compile-test-id", help="Compile & verify a held-out test set function by ID (e.g. univ_00133)")
    p_id.add_argument("func_id", type=str)
    p_id.add_argument("--task", choices=["x86_to_arm64", "spec_to_arm64"], default="x86_to_arm64")
    p_id.add_argument("--paraphrase", action="store_true")
    p_id.add_argument("--n", type=int, default=8)
    p_id.add_argument("--temperature", type=float, default=0.85)
    p_id.add_argument("--emit-obj", type=Path, default=None)
    p_id.add_argument("--symbol", type=str, default="_anc_fn")
    p_id.add_argument("--no-cegis", action="store_true")
    p_id.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify", help="Directly verify/disassemble/emit-obj raw ARM64 u32_words on Apple Silicon (no LLM)")
    p_ver.add_argument("u32_words", type=str, help='Space-separated 32-bit hex words, e.g. "91004000 d65f03c0"')
    p_ver.add_argument("--tests-json", type=str, default=None)
    p_ver.add_argument("--verify-c", type=str, default=None)
    p_ver.add_argument("--emit-obj", type=Path, default=None)
    p_ver.add_argument("--symbol", type=str, default="_anc_fn")
    p_ver.add_argument("--json", action="store_true")

    p_vneon = sub.add_parser("verify-neon", help="Directly verify/Z3-prove/emit-obj raw 128-bit NEON u32_words on Apple Silicon (no LLM)")
    p_vneon.add_argument("u32_words", type=str, help='Space-separated 32-bit hex words, e.g. "0008a04e c0035fd6" or "4ea00800 d65f03c0"')
    p_vneon.add_argument("--baseline-words", type=str, default=None, help="Optional baseline NEON u32_words for Apple Silicon equivalence + Z3 2^512 proof")
    p_vneon.add_argument("--prove-z3", action="store_true", help="Run formal Z3 2^512 equivalence proof against --baseline-words")
    p_vneon.add_argument("--emit-obj", type=Path, default=None)
    p_vneon.add_argument("--symbol", type=str, default="_anc_neon_fn")
    p_vneon.add_argument("--json", action="store_true")

    p_cneon = sub.add_parser("compile-neon", help="Translate 128-bit x86_64 SSE4.2/AVX asm directly to verified Apple Silicon NEON")
    p_cneon.add_argument("--x86-asm", type=str, required=True, help="Raw x86_64 SSE4.2/AVX assembly instructions")
    p_cneon.add_argument("--baseline-words", type=str, default=None, help="Optional reference NEON u32_words for live silicon + Z3 2^512 verification")
    p_cneon.add_argument("--n", type=int, default=8)
    p_cneon.add_argument("--temperature", type=float, default=0.85)
    p_cneon.add_argument("--emit-obj", type=Path, default=None)
    p_cneon.add_argument("--symbol", type=str, default="_anc_neon_fn")
    p_cneon.add_argument("--json", action="store_true")

    p_vmac = sub.add_parser(
        "verify-mac-wins",
        help="Re-verify all shipped macOS & Apple Clang `-O2` scalar + 128-bit NEON superopt wins live on this Mac (MAP_JIT + Z3)",
    )
    p_vmac.add_argument("--limit", type=int, default=0, help="Optional cap per category (0 = verify ALL 99 wins)")
    p_vmac.add_argument("--dudect", action="store_true", help="Also run live Apple Silicon `dudect` constant-time Welch t-test on every win")
    p_vmac.add_argument("--json", action="store_true")

    p_vmem = sub.add_parser(
        "verify-mem",
        help="Run Track 3 extended-ABI suite (`arm64-u128-pair`, `arm64-hfa4`, guard-paged `arm64-mem64-leaf` + loops + Z3 + dudect)",
    )
    p_vmem.add_argument("--no-dudect", action="store_true", help="Skip live Apple Silicon dudect timing audit (faster CI mode)")
    p_vmem.add_argument("--json", action="store_true")

    sub.add_parser(
        "cryptogate",
        help="Track 2 CryptoGate 3-layer constant-time cryptographic CI gate (`audit`, `repair`, `suite`)",
    )
    sub.add_parser(
        "opt",
        help="Drop-in ARM64 Mach-O `.o` binary-rewriting superoptimizer & CryptoGate CT hardener",
    )
    sub.add_parser(
        "verify-obj-equiv",
        help="Clean-room standalone subprocess re-checker for `(orig.o, opt.o)` equivalence + SMT-LIB2 export",
    )
    sub.add_parser(
        "ct-diff",
        help="Build-to-build ARM64 constant-time regression diff via optional Zword + Z3 2-safety (`--old`, `--new`)",
    )
    p_cegis_neon = sub.add_parser(
        "cegis-neon",
        help="Counterexample-guided Z3 CEGIS synthesizer for 128-bit NEON and `mem64` ARM64 crypto kernels",
    )
    p_cegis_neon.add_argument("--abi", choices=["neon", "mem64"], default="mem64")
    p_cegis_neon.add_argument("--baseline-words", required=True, help="Reference ARM64 u32_words (hex)")
    p_cegis_neon.add_argument("--draft-words", required=True, help="Buggy ARM64 draft u32_words (hex)")
    p_cegis_neon.add_argument("--in-rw", action="store_true", help="Treat x0 buffer as read-write (mem64)")
    p_cegis_neon.add_argument("--x2-is-buf", action="store_true", help="Treat x2 as 3rd RO 64B buffer (mem64)")
    p_cegis_neon.add_argument("--no-require-ct", action="store_true", help="Disable static CT enforcement (mem64)")
    p_cegis_neon.add_argument("--strict-cert", action="store_true", help="Dual-solver Bitwuzla SMT-LIB2 replay")
    p_cegis_neon.add_argument("--max-rounds", type=int, default=3)
    p_cegis_neon.add_argument("--json", action="store_true")

    args = parser.parse_args()

    if args.cmd == "cegis-neon":
        from mlx_compiler.cegis_neon import (
            cegis_synthesize_mem64,
            cegis_synthesize_neon,
            words_to_raw,
        )

        base_raw = words_to_raw(args.baseline_words)
        draft_raw = words_to_raw(args.draft_words)
        if args.abi == "neon":
            res = cegis_synthesize_neon(
                base_raw,
                draft_raw,
                max_rounds=args.max_rounds,
                strict_cert=args.strict_cert,
            )
        else:
            res = cegis_synthesize_mem64(
                base_raw,
                draft_raw,
                in_rw=args.in_rw,
                x2_is_buf=args.x2_is_buf,
                require_ct=not args.no_require_ct,
                max_rounds=args.max_rounds,
                strict_cert=args.strict_cert,
            )
        payload = {"status": "ok" if res.proved else "failed", "verified": res.proved, **res.to_dict()}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"CEGIS [{res.abi}]: proved={res.proved} status={res.status} "
                f"source={res.repair_source} rounds={res.rounds_used} "
                f"z3_queries={res.z3_queries} ({res.elapsed_ms:.1f}ms)"
            )
            if res.patch is not None:
                print(f"  patch: {res.patch.format_compact()}")
            if res.repaired_words_hex:
                print(f"  repaired: {res.repaired_words_hex}")
        sys.exit(0 if res.proved else 2)

    if args.cmd == "capabilities":
        print(json.dumps(capabilities_payload(), indent=2))
        return

    if args.cmd == "verify-mem":
        from eval.track3_mem_multireg_suite import run_track3_suite

        hw = detect_apple_silicon()
        rep = run_track3_suite(run_dudect=not args.no_dudect, dudect_rounds=160, bench_iters=2000)
        ok = bool(rep["summary"]["all_passed"])
        payload = {
            "status": "ok" if ok else "failed",
            "verified": ok,
            "task": "verify_mem_track3",
            "silicon": hw,
            **rep,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
            sys.exit(0 if ok else 2)
        s = rep["summary"]
        print(f"=== TRACK 3 EXTENDED-ABI VERIFIER ({hw['chip']}, {s['elapsed_s']}s) ===")
        print(
            f"  u128-pair: {s['u128_pair_proved']} | hfa4-simd: {s['hfa4_simd_proved']} | "
            f"mem64-loops: {s['mem64_loop_proved']} | adversarial-traps: {s['adversarial_traps_caught']}"
        )
        for m in rep["suite_mem64"]:
            ct_str = ""
            if m.get("dudect_base") and m.get("dudect_cand"):
                ct_str = f" | dudect t={m['dudect_base']['welch_t']:+.1f} -> {m['dudect_cand']['welch_t']:+.2f}"
            print(
                f"  - {m['name']}: {m['base_bytes']}B->{m['cand_bytes']}B ({m['size_delta_pct']:+.1f}%), "
                f"{m['speedup_x']}x faster, Z3={m['z3_status']}{ct_str}"
            )
        sys.exit(0 if ok else 2)

    if args.cmd == "verify-mac-wins":
        from verifier.arm64_lifter import prove_arm64_equiv_z3
        from verifier.neon_client import NeonVerifierPool, default_neon_test_vectors
        from verifier.neon_lifter import prove_neon_equiv_z3

        t0 = time.perf_counter()
        hw = detect_apple_silicon()
        cat_dir = ROOT / "runs" / "superopt_catalog"
        s_data = json.loads((cat_dir / "apple_clang_superopt_wins.json").read_text())
        n_data = json.loads((cat_dir / "apple_neon_superopt_wins.json").read_text())
        s_wins = s_data["wins"][: args.limit] if args.limit > 0 else s_data["wins"]
        n_wins = n_data["wins"][: args.limit] if args.limit > 0 else n_data["wins"]

        # Deterministic 32-vector scalar edge-case suite
        rng_vals = [0, 1, 2, 3, 7, 8, 9, 14, 15, 31, 32, 63, 64, 0xFF, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0xDEADBEEFCAFEBABE]
        s_inputs = [[rng_vals[(i * 7 + j * 3) % len(rng_vals)] for j in range(6)] for i in range(32)]
        n_inputs = default_neon_test_vectors(16)

        s_ok = s_z3 = s_ct = s_bytes_saved = 0
        s_failed: list[str] = []
        total_wins = max(1, len(s_wins) + len(n_wins))
        pool_s = ARM64VerifierPool(num_workers=2)
        try:
            for idx_w, w in enumerate(s_wins, 1):
                if idx_w == 1 or idx_w % 5 == 0 or idx_w == len(s_wins):
                    _rex.working(int(100 * idx_w / total_wins), f"scalar {idx_w}/{len(s_wins)}")
                b_raw = decode_candidate_bytes(w["base_u32_words"], "u32_words")
                c_raw = decode_candidate_bytes(w["cand_u32_words"], "u32_words")
                assert b_raw is not None and c_raw is not None
                rb = pool_s.verify_one(b_raw.hex(), s_inputs, expected=None, bench_iters=0, return_outputs=True)
                rc = pool_s.verify_one(c_raw.hex(), s_inputs, expected=rb.outputs, bench_iters=0)
                zp = prove_arm64_equiv_z3(b_raw, c_raw, timeout_ms=2500)
                ok_jit = bool(rc.ok and not rc.crashed and rc.passed == rc.total)
                ok_z3 = bool(zp.get("proved_equiv"))
                if ok_jit:
                    s_ok += 1
                if ok_z3:
                    s_z3 += 1
                if ok_jit and ok_z3:
                    s_bytes_saved += len(b_raw) - len(c_raw)
                else:
                    s_failed.append(f"{w.get('source_binary')}::{w.get('symbol')}")
                if args.dudect:
                    ct = pool_s.dudect_audit(c_raw.hex(), rounds=120)
                    if ct.get("ok") and not ct.get("leaks_timing", False):
                        s_ct += 1
        finally:
            pool_s.close()

        n_ok = n_z3 = n_ct = n_bytes_saved = 0
        n_failed: list[str] = []
        pool_n = NeonVerifierPool(num_workers=2)
        try:
            for idx_n, w in enumerate(n_wins, 1):
                if idx_n == 1 or idx_n % 5 == 0 or idx_n == len(n_wins):
                    _rex.working(int(100 * (len(s_wins) + idx_n) / total_wins), f"neon {idx_n}/{len(n_wins)}")
                b_raw = bytes.fromhex(w["base_hex"])
                c_raw = bytes.fromhex(w["cand_hex"])
                rb = pool_n.verify_one(b_raw.hex(), n_inputs, expected=None, bench_iters=0, return_outputs=True)
                rc = pool_n.verify_one(c_raw.hex(), n_inputs, expected=rb.outputs, bench_iters=0)
                zp = prove_neon_equiv_z3(b_raw, c_raw, timeout_ms=3000)
                ok_jit = bool(rc.ok and not rc.crashed and rc.passed == rc.total)
                ok_z3 = bool(zp.get("proved_equiv"))
                if ok_jit:
                    n_ok += 1
                if ok_z3:
                    n_z3 += 1
                if ok_jit and ok_z3:
                    n_bytes_saved += len(b_raw) - len(c_raw)
                else:
                    n_failed.append(f"{w.get('source_binary')}::{w.get('symbol')}")
                if args.dudect:
                    ct = pool_n.dudect_audit(c_raw.hex(), rounds=120)
                    if ct.get("ok") and not ct.get("leaks_timing", False):
                        n_ct += 1
        finally:
            pool_n.close()

        elapsed = round(time.perf_counter() - t0, 2)
        all_pass = (s_ok == len(s_wins) == s_z3) and (n_ok == len(n_wins) == n_z3)
        payload = {
            "status": "ok" if all_pass else "partial_fail",
            "verified": all_pass,
            "silicon": hw,
            "elapsed_s": elapsed,
            "scalar": {
                "checked": len(s_wins),
                "shipped_macos": sum(1 for w in s_wins if w.get("is_real_apple_binary", True)),
                "map_jit_passed": s_ok,
                "z3_2_384_proved": s_z3,
                "dudect_ct_passed": s_ct if args.dudect else None,
                "bytes_saved": s_bytes_saved,
                "failed": s_failed,
            },
            "neon": {
                "checked": len(n_wins),
                "shipped_macos": sum(1 for w in n_wins if w.get("source") != "clang_sse42_neon"),
                "map_jit_passed": n_ok,
                "z3_2_512_proved": n_z3,
                "dudect_ct_passed": n_ct if args.dudect else None,
                "bytes_saved": n_bytes_saved,
                "failed": n_failed,
            },
            "total_verified_wins": s_z3 + n_z3,
            "total_bytes_saved": s_bytes_saved + n_bytes_saved,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Apple Silicon Live + Z3 Formal Verification ({hw['chip']}, {', '.join(hw['isa_extensions'])})")
            print(f"  Scalar ARM64 (Z3 2^384): {s_ok}/{len(s_wins)} MAP_JIT | {s_z3}/{len(s_wins)} Z3-proved | -{s_bytes_saved}B ({payload['scalar']['shipped_macos']} shipped macOS)")
            print(f"  128-bit NEON (Z3 2^512): {n_ok}/{len(n_wins)} MAP_JIT | {n_z3}/{len(n_wins)} Z3-proved | -{n_bytes_saved}B ({payload['neon']['shipped_macos']} shipped macOS)")
            print(f"  TOTAL: {s_z3 + n_z3}/{len(s_wins) + len(n_wins)} formally re-proved on-device in {elapsed}s (status={'PASS' if all_pass else 'FAIL'})")
            print("\n  Top Highlights:")
            for w in s_wins[:5]:
                print(f"    [scalar -{w['size_reduction_pct']}%] {w['source_binary']}::{w['symbol']} ({w['base_bytes']}B -> {w['cand_bytes']}B): {'; '.join(w['cand_asm'][:-1])}")
            for w in n_wins[:5]:
                print(f"    [neon   -{w['size_reduction_pct']}%] {w['source_binary']}::{w['symbol']} ({w['base_bytes']}B -> {w['cand_bytes']}B): {'; '.join(w['cand_asm'][:-1])}")
        if not all_pass:
            sys.exit(2)
        return

    inputs = expected = baseline_arm64 = None

    if args.cmd == "verify":
        t0 = time.perf_counter()
        if args.tests_json:
            inputs, expected = parse_tests_json(args.tests_json)
        elif args.verify_c:
            _, _, baseline_arm64 = compile_c_to_both_arches(args.verify_c)
            inputs = default_test_vectors()
            pool = ARM64VerifierPool(num_workers=1)
            ro = pool.verify_one(baseline_arm64.hex(), inputs, expected=None, bench_iters=0, return_outputs=True)
            pool.close()
            expected = [int(x) for x in (ro.outputs or [])]
        res = select_best_verified([args.u32_words], inputs=inputs, expected=expected, baseline_arm64=baseline_arm64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload: dict[str, Any] = {
            "status": "ok" if res.get("verified") else "no_verified_candidate",
            "verified": bool(res.get("verified")),
            "task": "verify_only",
            "model": None,
            "adapter": None,
            "n_samples": 1,
            "elapsed_ms": round(elapsed_ms, 1),
            "diagnostics": res.get("diagnostics", {}),
        }
        if res.get("verified"):
            raw = res["winner_bytes"]
            if args.emit_obj:
                emit_macho_object(raw, args.emit_obj, symbol=args.symbol)
            payload["winner"] = {
                "sample_idx": 0,
                "u32_words": res["winner_text"],
                "hex": raw.hex(),
                "bytes": len(raw),
                "disassembly": disassemble_arm64(raw),
                "ns_per_call": res["winner_ns"],
                "passed": res.get("passed"),
                "total": res.get("total"),
                "smoke_only": bool(res.get("smoke_only", False)),
                "smoke_io": res.get("smoke_io"),
                "emitted_obj": str(args.emit_obj) if args.emit_obj else None,
                "symbol": args.symbol if args.emit_obj else None,
            }
            if baseline_arm64 is not None:
                payload["baseline_clang"] = {
                    "hex": baseline_arm64.hex(),
                    "bytes": len(baseline_arm64),
                    "identical_bytes": raw == baseline_arm64,
                    "interleaved_bench": res.get("interleaved_bench"),
                }
        _emit_response(payload, args.json)
        return

    if args.cmd == "verify-neon":
        from verifier.neon_client import NeonVerifierPool, default_neon_test_vectors, is_pure_neon_leaf_arm64
        from verifier.neon_lifter import prove_neon_equiv_z3

        t0 = time.perf_counter()
        raw = decode_candidate_bytes(args.u32_words, "u32_words")
        if not raw:
            _emit_response({"status": "no_verified_candidate", "verified": False, "task": "verify_neon", "error": "invalid_u32_words"}, args.json)
            return
        ok_leaf, why_leaf = is_pure_neon_leaf_arm64(raw)
        if not ok_leaf:
            _emit_response({"status": "no_verified_candidate", "verified": False, "task": "verify_neon", "error": f"not_pure_neon:{why_leaf}"}, args.json)
            return
        vecs = default_neon_test_vectors(16)
        pool = NeonVerifierPool(num_workers=1)
        try:
            expected_neon = None
            base_raw = None
            if args.baseline_words:
                base_raw = decode_candidate_bytes(args.baseline_words, "u32_words")
                if not base_raw:
                    raise ValueError("Invalid --baseline-words")
                rb = pool.verify_one(base_raw.hex(), vecs, expected=None, bench_iters=0, return_outputs=True)
                expected_neon = rb.outputs
            vr = pool.verify_one(raw.hex(), vecs, expected=expected_neon, bench_iters=600, return_outputs=(expected_neon is None))
        finally:
            pool.close()
        verified = bool(vr.ok and not vr.crashed and (expected_neon is None or vr.passed == vr.total))
        z3_res = prove_neon_equiv_z3(base_raw, raw, timeout_ms=2500) if (base_raw is not None and (args.prove_z3 or verified)) else None
        if verified and args.emit_obj:
            emit_macho_object(raw, args.emit_obj, symbol=args.symbol)
        payload = {
            "status": "ok" if verified else "no_verified_candidate",
            "verified": verified,
            "task": "verify_neon",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "winner": {
                "u32_words": " ".join(f"{int.from_bytes(raw[i:i+4], 'little'):08x}" for i in range(0, len(raw), 4)),
                "hex": raw.hex(),
                "bytes": len(raw),
                "disassembly": disassemble_arm64(raw),
                "ns_per_call": round(vr.ns_per_call, 3),
                "passed": vr.passed if expected_neon is not None else len(vecs),
                "total": vr.total if expected_neon is not None else len(vecs),
                "z3_2_512": z3_res,
                "emitted_obj": str(args.emit_obj) if (verified and args.emit_obj) else None,
                "symbol": args.symbol if (verified and args.emit_obj) else None,
            },
        }
        _emit_response(payload, args.json)
        return

    if args.cmd == "compile-neon":
        from verifier.neon_client import NeonVerifierPool, default_neon_test_vectors, is_pure_neon_leaf_arm64
        from verifier.neon_lifter import prove_neon_equiv_z3

        t0 = time.perf_counter()
        x86_spaced, x86_asm = assemble_x86_snippet(args.x86_asm)
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an Apple Silicon ARM64 NEON SIMD machine-code compiler. "
                    "Translate the given x86_64 128-bit SSE/AVX SIMD leaf function (ABI: xmm0..xmm3 -> xmm0) "
                    "directly into valid, fast, compact Apple Silicon ARM64 NEON machine code (ABI: v0..v3 -> v0, ending in `ret`). "
                    "Output ONLY raw hex, no explanation."
                ),
            },
            {
                "role": "user",
                "content": (
                    "ABI: arm64-v128-reg (v0..v3 -> v0)\n"
                    "Format: space-separated 8-hex-digit 32-bit ARM64 instruction words.\n"
                    f"x86_64 bytes: {x86_spaced}\n"
                    f"x86_64 asm:\n{x86_asm}"
                ),
            },
        ]
        model, tokenizer = load_fused_mlx_compiler("sse_to_neon", quiet=args.json)
        candidates, gen_ms = generate_candidates(model, tokenizer, msgs, n_samples=args.n, temperature=args.temperature)
        vecs = default_neon_test_vectors(16)
        base_raw = decode_candidate_bytes(args.baseline_words, "u32_words") if args.baseline_words else None
        pool = NeonVerifierPool(num_workers=1)
        best = None
        try:
            exp_neon = None
            if base_raw is not None:
                exp_neon = pool.verify_one(base_raw.hex(), vecs, expected=None, bench_iters=0, return_outputs=True).outputs
            for idx, c in enumerate(candidates):
                raw = decode_candidate_bytes(c, "u32_words")
                if not raw or not is_pure_neon_leaf_arm64(raw)[0]:
                    continue
                vr = pool.verify_one(raw.hex(), vecs, expected=exp_neon, bench_iters=400)
                if vr.ok and not vr.crashed and (exp_neon is None or vr.passed == vr.total):
                    if best is None or len(raw) < len(best["raw"]):
                        best = {"idx": idx, "raw": raw, "vr": vr}
        finally:
            pool.close()
        verified = best is not None
        z3_res = prove_neon_equiv_z3(base_raw, best["raw"], timeout_ms=2500) if (verified and base_raw is not None) else None
        if verified and args.emit_obj:
            emit_macho_object(best["raw"], args.emit_obj, symbol=args.symbol)
        payload = {
            "status": "ok" if verified else "no_verified_candidate",
            "verified": verified,
            "task": "sse_to_neon",
            "model": BASE_MLX_REPO,
            "adapter": str(ADAPTERS["sse_to_neon"].name),
            "n_samples": args.n,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        if verified:
            raw = best["raw"]
            payload["winner"] = {
                "sample_idx": best["idx"],
                "u32_words": " ".join(f"{int.from_bytes(raw[i:i+4], 'little'):08x}" for i in range(0, len(raw), 4)),
                "hex": raw.hex(),
                "bytes": len(raw),
                "disassembly": disassemble_arm64(raw),
                "ns_per_call": round(best["vr"].ns_per_call, 3),
                "z3_2_512": z3_res,
                "emitted_obj": str(args.emit_obj) if args.emit_obj else None,
                "symbol": args.symbol if args.emit_obj else None,
            }
        _emit_response(payload, args.json)
        return

    if args.cmd == "patch-repair":
        from mlx_compiler.surgical_patch import normalize_u32_words

        draft_words = normalize_u32_words(args.draft_words)
        if args.c_code:
            _x86_sp, x86_asm, baseline_arm64 = compile_c_to_both_arches(args.c_code)
            inputs = default_test_vectors()
            pool = ARM64VerifierPool(num_workers=1)
            ro = pool.verify_one(baseline_arm64.hex(), inputs, expected=None, bench_iters=0, return_outputs=True)
            pool.close()
            expected = [int(x) for x in (ro.outputs or [])]
        else:
            _x86_sp, x86_asm = assemble_x86_snippet(args.x86_asm)
            if args.tests_json:
                inputs, expected = parse_tests_json(args.tests_json)
        draft_raw = decode_candidate_bytes(" ".join(draft_words), "u32_words")
        draft_disasm = disassemble_arm64(draft_raw) if draft_raw else None
        obs = "Verifier result: draft failed verification against reference. Emit surgical PATCH."
        if inputs is not None and expected is not None:
            pre = select_best_verified([" ".join(draft_words)], inputs=inputs, expected=expected)
            tc = (pre.get("diagnostics") or {}).get("top_candidates") or []
            if tc:
                ff = tc[0].get("first_failure")
                obs = (
                    f"Verifier result: draft passed {tc[0].get('passed', 0)}/{tc[0].get('total', len(inputs))}; "
                    f"first failure: {json.dumps(ff) if ff else 'mismatch'}."
                )
        res, pmeta = run_surgical_patch_repair(
            draft_words=draft_words,
            x86_asm=x86_asm,
            observation=obs,
            draft_disasm=draft_disasm,
            inputs=inputs,
            expected=expected,
            baseline_arm64=baseline_arm64,
            n_samples=args.n,
            temperature=args.temperature,
            max_rounds=args.max_rounds,
            use_prefix_cache=not args.no_prefix_cache,
            quiet=args.json,
        )
        payload = {
            "status": "ok" if res.get("verified") else "no_verified_candidate",
            "verified": bool(res.get("verified")),
            "task": "surgical_patch",
            "model": BASE_MLX_REPO,
            "adapter": pmeta["adapter"],
            "n_samples": args.n,
            "elapsed_ms": pmeta["elapsed_ms"],
            "patch_repair": pmeta,
            "diagnostics": res.get("diagnostics", {}),
        }
        if res.get("verified"):
            raw = res["winner_bytes"]
            if args.emit_obj:
                emit_macho_object(raw, args.emit_obj, symbol=args.symbol)
            payload["winner"] = {
                "sample_idx": res["winner_sample_idx"],
                "u32_words": res["winner_text"],
                "hex": raw.hex(),
                "bytes": len(raw),
                "disassembly": disassemble_arm64(raw),
                "ns_per_call": res["winner_ns"],
                "passed": res.get("passed"),
                "total": res.get("total"),
                "smoke_only": bool(res.get("smoke_only", False)),
                "smoke_io": res.get("smoke_io"),
                "emitted_obj": str(args.emit_obj) if args.emit_obj else None,
                "symbol": args.symbol if args.emit_obj else None,
            }
            if baseline_arm64 is not None:
                payload["baseline_clang"] = {
                    "hex": baseline_arm64.hex(),
                    "bytes": len(baseline_arm64),
                    "identical_bytes": raw == baseline_arm64,
                    "interleaved_bench": res.get("interleaved_bench"),
                }
        _emit_response(payload, args.json)
        return

    adapter_key: str
    if args.cmd == "compile-spec":
        task = "spec_to_arm64"
        adapter_key = args.adapter
        row = {"seen_prompt": args.spec, "paraphrase_prompts_json": "[]"}
        msgs = format_prompt(row, task=task, target_format="u32_words")
        if args.tests_json:
            inputs, expected = parse_tests_json(args.tests_json)
        elif args.verify_c:
            _, _, baseline_arm64 = compile_c_to_both_arches(args.verify_c)
            inputs = default_test_vectors()
            pool = ARM64VerifierPool(num_workers=1)
            ro = pool.verify_one(baseline_arm64.hex(), inputs, expected=None, bench_iters=0, return_outputs=True)
            pool.close()
            expected = [int(x) for x in (ro.outputs or [])]

    elif args.cmd == "compile-x86":
        task = "x86_to_arm64"
        adapter_key = "x86_to_arm64"
        if args.c_code:
            x86_spaced, x86_asm, baseline_arm64 = compile_c_to_both_arches(args.c_code)
            inputs = default_test_vectors()
            pool = ARM64VerifierPool(num_workers=1)
            ro = pool.verify_one(baseline_arm64.hex(), inputs, expected=None, bench_iters=0, return_outputs=True)
            pool.close()
            expected = [int(x) for x in (ro.outputs or [])]
        else:
            x86_spaced, x86_asm = assemble_x86_snippet(args.x86_asm)
            if args.tests_json:
                inputs, expected = parse_tests_json(args.tests_json)
        row = {"x86_64_spaced": x86_spaced, "x86_64_asm": x86_asm}
        msgs = format_prompt(row, task=task, target_format="u32_words")

    else:
        task = args.task
        adapter_key = task
        all_rows: dict[str, dict[str, Any]] = {}
        for p_jsonl in (
            ROOT / "data/colab_bundle/test.jsonl",
            ROOT / "data/colab_bundle/test_dsc.jsonl",
            ROOT / "data/colab_bundle/val.jsonl",
        ):
            if p_jsonl.exists():
                for ln in p_jsonl.read_text().splitlines():
                    if ln.strip():
                        r_i = json.loads(ln)
                        all_rows[r_i["id"]] = r_i
        row = all_rows[args.func_id]
        msgs = format_prompt(row, task=task, target_format="u32_words", use_paraphrase=args.paraphrase)
        inputs = json.loads(row["test_inputs_json"])
        expected = [int(x) for x in json.loads(row["test_outputs_json"])]
        baseline_arm64 = bytes.fromhex(row["arm64_hex"])

    model, tokenizer = load_fused_mlx_compiler(adapter_key, quiet=args.json)
    candidates, gen_ms = generate_candidates(
        model, tokenizer, msgs, n_samples=args.n, temperature=args.temperature
    )
    res = select_best_verified(candidates, inputs=inputs, expected=expected, baseline_arm64=baseline_arm64)

    # Automatic Stage-1 zero-GPU Z3-gated CEGIS rescue on near-misses
    cegis_info = None
    if (not res.get("verified")) and (not getattr(args, "no_cegis", False)) and inputs is not None and expected is not None:
        from mlx_compiler.cegis import cegis_repair_candidates

        near = [tc.get("u32_words", "") for tc in res.get("diagnostics", {}).get("top_candidates", []) if tc.get("u32_words")]
        seed_cands = near + [c for c in candidates if c not in near]
        pool_c = ARM64VerifierPool(num_workers=1)
        try:
            cres = cegis_repair_candidates(
                seed_cands,
                inputs,
                expected,
                pool=pool_c,
                baseline_raw=baseline_arm64,
                max_seed_candidates=6,
                max_rounds=2,
            )
        finally:
            pool_c.close()
        if cres.get("repaired") and cres.get("repaired_u32_words"):
            cegis_info = {
                "rescued": True,
                "edit": cres.get("edit"),
                "z3_proved": cres.get("z3_proved"),
                "candidates_tested": cres.get("candidates_tested"),
            }
            res = select_best_verified(
                [cres["repaired_u32_words"]],
                inputs=inputs,
                expected=expected,
                baseline_arm64=baseline_arm64,
            )

    # Automatic Stage-2 neural surgical `PATCH` rescue (Round 8/8.5 adapter) for x86_to_arm64 misses
    patch_info = None
    if (
        (not res.get("verified"))
        and (not getattr(args, "no_cegis", False))
        and task == "x86_to_arm64"
        and row.get("x86_64_asm")
        and ADAPTERS["surgical_patch"].exists()
        and inputs is not None
        and expected is not None
    ):
        from mlx_compiler.surgical_patch import normalize_u32_words

        top_cands = res.get("diagnostics", {}).get("top_candidates", [])
        if top_cands and top_cands[0].get("u32_words"):
            try:
                draft_words = normalize_u32_words(top_cands[0]["u32_words"])
            except ValueError:
                draft_words = []
            if draft_words:
                del model  # free primary adapter before loading surgical_patch on unified memory
                ff = top_cands[0].get("first_failure")
                obs = (
                    f"Verifier result: draft passed {top_cands[0].get('passed', 0)}/{top_cands[0].get('total', len(inputs))}; "
                    f"first failure: {json.dumps(ff) if ff else 'mismatch'}."
                )
                pres, patch_info = run_surgical_patch_repair(
                    draft_words=draft_words,
                    x86_asm=str(row["x86_64_asm"]),
                    observation=obs,
                    draft_disasm=top_cands[0].get("disassembly"),
                    inputs=inputs,
                    expected=expected,
                    baseline_arm64=baseline_arm64,
                    n_samples=min(args.n, 8),
                    temperature=0.80,
                    quiet=args.json,
                )
                if pres.get("verified"):
                    res = pres

    payload = {
        "status": "ok" if res.get("verified") else "no_verified_candidate",
        "verified": bool(res.get("verified")),
        "task": task,
        "model": BASE_MLX_REPO,
        "adapter": str(ADAPTERS[adapter_key].name),
        "n_samples": args.n,
        "elapsed_ms": round(gen_ms, 1),
        "cegis_rescue": cegis_info,
        "patch_repair": patch_info,
        "diagnostics": res.get("diagnostics", {}),
    }

    if res.get("verified"):
        raw = res["winner_bytes"]
        disasm = disassemble_arm64(raw)
        if args.emit_obj:
            emit_macho_object(raw, args.emit_obj, symbol=args.symbol)
        payload["winner"] = {
            "sample_idx": res["winner_sample_idx"],
            "u32_words": res["winner_text"],
            "hex": raw.hex(),
            "bytes": len(raw),
            "disassembly": disasm,
            "ns_per_call": res["winner_ns"],
            "passed": res.get("passed"),
            "total": res.get("total"),
            "smoke_only": bool(res.get("smoke_only", False)),
            "smoke_io": res.get("smoke_io"),
            "emitted_obj": str(args.emit_obj) if args.emit_obj else None,
            "symbol": args.symbol if args.emit_obj else None,
        }
        if baseline_arm64 is not None:
            payload["baseline_clang"] = {
                "hex": baseline_arm64.hex(),
                "bytes": len(baseline_arm64),
                "identical_bytes": raw == baseline_arm64,
                "interleaved_bench": res.get("interleaved_bench"),
            }

    _emit_response(payload, args.json)


if __name__ == "__main__":
    main()
