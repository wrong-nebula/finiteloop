"""Stage 1: Synthesize verified English specs, unseen paraphrases, and C reference code for real Apple Mach-O leaves.

Works with BOTH:
  1. OpenRouter Gemini 4 Neon (`--provider openrouter`, default `google/gemini-4-neon`, reasoning `medium`)
  2. Local OpenAI-compatible servers (`--provider local`, e.g. Ternary Bonsai 2.5 27B / Qwen / Gemma via
     llama-server, mlx_lm.server, or Ollama at $0/token!)

Zero-Noise Differential Gate:
  Every generated `c_body` is compiled with `/usr/bin/clang -arch arm64 -O2` and live-executed on this Mac's
  Apple Silicon via `arm64_jit_verifier` against all 64 test vectors. ONLY functions matching Apple's original
  Mach-O ARM64 machine code 64/64 bit-for-bit are kept!

Examples:
  # With OpenRouter Gemini 4 Neon medium (budget-capped at $15):
  OPENROUTER_API_KEY=... python3 pipeline/synthesize_specs_neon.py --max-usd 15.0

  # With your local Ternary Bonsai 2.5 27B (e.g. llama-server / mlx_lm.server / Ollama at $0):
  python3 pipeline/synthesize_specs_neon.py --provider local --base-url http://127.0.0.1:8080/v1 --model bonsai-2.5-27b
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.extract_universal_leaves import (
    parse_macho_functions,
    trim_arm64_trailing_nops,
)
from verifier.client import ARM64VerifierPool

SYSTEM_PROMPT = """You are an elite Apple Silicon reverse engineer and compiler engineer.
You will be given a pure-register leaf function extracted from an Apple Universal Mach-O binary:
its demangled/raw symbol name, its x86_64 disassembly, its arm64 disassembly, and a few sample (input -> output)
observations under the C ABI:
  uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5);

Your job is to return a SINGLE strict JSON object (no markdown fences, no commentary outside JSON) with keys:
- "seen_prompt": A crisp, exact 1-2 sentence mathematical/programming specification of what the function computes on uint64 inputs x0..x5 (mention exact bit widths like 32-bit zero-extended vs 64-bit if relevant).
- "paraphrase_prompts": An array of 2 genuinely different English phrasings of the same exact specification (used as held-out evaluation prompts).
- "c_body": The C body ONLY (statements inside `uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) { ... }`) using only `<stdint.h>` types (`uint64_t`, `int64_t`, `uint32_t`, `int32_t`, `uint16_t`, `uint8_t`) and standard C / clang builtins, with NO helper functions, NO memory accesses, and exact bit-for-bit equivalence to the ARM64 implementation (including 32-bit `w0` zero-extension behavior on return!).

Be careful:
- On ARM64, writing to `w0` zero-extends into `x0` (upper 32 bits become 0). Make sure your `c_body` casts to `(uint64_t)(uint32_t)(...)` when the ARM64 code returns a 32-bit `w0` result.
- Return ONLY valid JSON."""


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
        if m:
            text = m.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def compile_c_body_to_arm64(c_body: str) -> bytes | None:
    """Compile a candidate C body to raw ARM64 machine code bytes."""
    code = (
        "#include <stdint.h>\n"
        "__attribute__((noinline)) uint64_t _cand("
        "uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {\n"
        "  (void)x0; (void)x1; (void)x2; (void)x3; (void)x4; (void)x5;\n"
        f"  {c_body}\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="anc_diff_") as td:
        c_path = Path(td) / "cand.c"
        o_path = Path(td) / "cand.o"
        c_path.write_text(code)
        proc = subprocess.run(
            [
                "/usr/bin/clang", "-arch", "arm64", "-O2",
                "-fno-vectorize", "-fno-slp-vectorize", "-mgeneral-regs-only",
                "-c", str(c_path), "-o", str(o_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if proc.returncode != 0 or not o_path.exists():
            return None
        raw_obj = o_path.read_bytes()
        funcs = parse_macho_functions(memoryview(raw_obj), 0, len(raw_obj))
        for k, v in funcs.items():
            if "cand" in k:
                return trim_arm64_trailing_nops(v.raw)
    return None


def build_user_prompt(row: dict[str, Any]) -> str:
    samples = []
    for vec, out in zip(row["test_inputs"][:6], row["test_outputs"][:6]):
        samples.append(f"  ({vec[0]}, {vec[1]}, {vec[2]}, {vec[3]}) -> {out}")
    return (
        f"Symbol: {row['symbol']}\n"
        f"Source binary: {row['source_binary']}\n\n"
        f"ARM64 disassembly ({row['arm64_bytes']} bytes):\n{row.get('arm64_asm', '')}\n\n"
        f"x86_64 disassembly ({row['x86_64_bytes']} bytes):\n{row.get('x86_64_asm', '')}\n\n"
        f"Sample I/O (x0, x1, x2, x3) -> x0:\n" + "\n".join(samples)
    )


async def call_llm(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    model: str,
    provider: str,
    reasoning_effort: str,
    user_prompt: str,
    thinking_budget: int = 300,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.4 if provider == "local" else 0.2,
        "max_tokens": 1200 if provider == "local" else 6000,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    if provider == "openrouter":
        payload["reasoning"] = {"effort": reasoning_effort}
        payload["provider"] = {"sort": "throughput"}
    else:
        payload["reasoning_effort"] = reasoning_effort
        payload["thinking_budget_tokens"] = thinking_budget

    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=240.0)
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(2.0 * (2**attempt))
                continue
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage", {})
            toks = {
                "prompt": int(usage.get("prompt_tokens", 0)),
                "cached": int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)),
                "completion": int(usage.get("completion_tokens", 0)),
            }
            return (_extract_json_obj(content) if content else None), toks
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                await asyncio.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"LLM call failed after retries: {last_exc}")


async def run_pipeline(args: argparse.Namespace) -> None:
    rows = [json.loads(ln) for ln in args.input.read_text().splitlines() if ln.strip()]
    rows.sort(key=lambda r: (int(r["arm64_bytes"]), r["id"]))
    if args.limit:
        rows = rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "verified_specs.jsonl"

    # Resume support
    done_ids: set[str] = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text().splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])
    pending = [r for r in rows if r["id"] not in done_ids]
    print(f"[stage1] Total={len(rows)} | already_done={len(done_ids)} | pending={len(pending)}")
    if not pending:
        return

    if args.provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key and (ROOT / ".env").exists():
            for ln in (ROOT / ".env").read_text().splitlines():
                if ln.strip().startswith("OPENROUTER_API_KEY="):
                    api_key = ln.split("=", 1)[1].strip().strip('"').strip("'")
                    break
        if not api_key:
            raise SystemExit("Set OPENROUTER_API_KEY (env or apple-neural-compiler/.env) or use --provider local.")
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    else:
        url = args.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"}

    try:
        os.nice(10)
    except OSError:
        pass
    pool = ARM64VerifierPool(num_workers=2)
    qa_client = None
    if getattr(args, "qa_backend", "none") != "none":
        from mlx_compiler.decision_client import make_decision_client

        qa_client = make_decision_client(
            args.qa_backend,
            model=args.qa_model,
            max_usd=args.qa_max_usd,
        )
    sem = asyncio.Semaphore(args.concurrency)
    spent_usd = 0.0
    verified_ok = 0
    failed_gate = 0
    lock = asyncio.Lock()

    # OpenRouter Gemini 4 Neon pricing: $3/M fresh in, $0.15/M cached in, $15/M out
    def est_cost(toks: dict[str, int]) -> float:
        if args.provider != "openrouter":
            return 0.0
        fresh = max(0, toks["prompt"] - toks["cached"])
        return (fresh * 3.0 + toks["cached"] * 0.15 + toks["completion"] * 15.0) / 1_000_000.0

    async with httpx.AsyncClient() as client:
        async def handle(row: dict[str, Any]) -> None:
            nonlocal spent_usd, verified_ok, failed_gate
            async with sem:
                if args.provider == "openrouter" and spent_usd >= args.max_usd:
                    return
                try:
                    parsed, toks = await call_llm(
                        client, url, headers, args.model, args.provider, args.reasoning, build_user_prompt(row),
                        thinking_budget=args.thinking_budget,
                    )
                except Exception as exc:
                    print(f"  [err] {row['id']}: {exc}")
                    return

                cost = est_cost(toks)
                async with lock:
                    spent_usd += cost

                if not parsed or not all(k in parsed for k in ("seen_prompt", "paraphrase_prompts", "c_body")):
                    async with lock:
                        failed_gate += 1
                    return

                # Zero-noise differential verification on real Apple Silicon!
                cand_arm64 = compile_c_body_to_arm64(str(parsed["c_body"]))
                if cand_arm64 is None:
                    async with lock:
                        failed_gate += 1
                    return

                expected = [int(x) for x in row["test_outputs"]]
                vr = pool.verify_one(
                    cand_arm64.hex(),
                    inputs=row["test_inputs"],
                    expected=expected,
                    bench_iters=0,
                    require_pure_leaf=False,
                )
                if not vr.ok or vr.passed != vr.total:
                    async with lock:
                        failed_gate += 1
                    return

                enriched = dict(row)
                enriched["seen_prompt"] = str(parsed["seen_prompt"]).strip()
                enriched["paraphrase_prompts"] = [str(p).strip() for p in parsed["paraphrase_prompts"][:3]]
                enriched["c_body"] = str(parsed["c_body"]).strip()
                enriched["spec_provider"] = args.provider
                enriched["spec_model"] = args.model

                if qa_client is not None:
                    from pipeline.qa_filter_decisions import (
                        SPEC_QA_QUESTIONS,
                        evaluate_spec_row,
                        format_spec_qa_state,
                    )

                    qa_state, has_paras = format_spec_qa_state(enriched)
                    qa_resp = await asyncio.to_thread(qa_client.decide, qa_state, SPEC_QA_QUESTIONS)
                    qa_ok, _, qa_meta = evaluate_spec_row(enriched, qa_resp, has_paraphrases=has_paras)
                    if not qa_ok:
                        async with lock:
                            failed_gate += 1
                        return
                    enriched["decision_qa"] = {
                        "backend": qa_client.backend,
                        "model": qa_client.model,
                        **qa_meta,
                    }

                async with lock:
                    verified_ok += 1
                    with out_jsonl.open("a") as f:
                        f.write(json.dumps(enriched) + "\n")
                    if verified_ok % 10 == 0 or verified_ok <= 5:
                        print(
                            f"  [ok {verified_ok:4d} | reject {failed_gate:4d} | ${spent_usd:5.2f}] "
                            f"{row['id']} ({row['symbol'][:42]}) -> {enriched['seen_prompt'][:70]}"
                        )

        t0 = time.perf_counter()
        await asyncio.gather(*(handle(r) for r in pending))
    pool.close()
    print(
        f"\n[done] Verified 64/64 bit-exact specs: {verified_ok} | rejected: {failed_gate} | "
        f"est_cost: ${spent_usd:.2f} | elapsed: {time.perf_counter() - t0:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Verified Spec Synthesis (Neon or local Bonsai/Qwen/Gemma).")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "universal_leaves" / "all.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "neon_specs")
    parser.add_argument("--provider", choices=["openrouter", "local"], default="openrouter")
    parser.add_argument("--model", default="google/gemini-4-neon")
    parser.add_argument("--reasoning", choices=["none", "low", "medium", "high"], default="medium")
    parser.add_argument("--thinking-budget", type=int, default=300)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="Used when --provider local")
    parser.add_argument("--api-key", default="local", help="Used when --provider local")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="0 = all")
    parser.add_argument("--max-usd", type=float, default=15.0)
    parser.add_argument(
        "--qa-backend",
        choices=["none", "heuristic", "openrouter", "auto"],
        default="none",
        help="Optional System One decision QA gate (e.g. liquid/d1.3-ultra) after M1 JIT pass.",
    )
    parser.add_argument("--qa-model", default="liquid/d1.3-ultra")
    parser.add_argument("--qa-max-usd", type=float, default=1.0)
    args = parser.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
