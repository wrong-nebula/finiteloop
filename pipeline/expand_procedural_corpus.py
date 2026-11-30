"""$0 Verified Procedural Leaf Corpus Expander (Apple Clang -O2 x86_64 + arm64, live-verified on M1).

Generates ~1,800 diverse, structurally distinct pure-register C leaf functions (arithmetic, bitwise,
shifts/rotates, bitfield extract/insert, branchless predicates/selects, clamps, saturating ops,
signed/unsigned 32/64-bit mixes, constant div/mod, hash/CRC steps, 2-to-5-step expression DAGs),
compiles EVERY ONE with `/usr/bin/clang -O2` for BOTH `-arch x86_64` and `-arch arm64`, deduplicates
strictly against existing ARM64 machine-code bytes, and verifies 100% live on native Apple Silicon!

Every generated function also gets a crisp `seen_prompt` + 2 unseen `paraphrase_prompts` so BOTH
`x86_to_arm64` AND `spec_to_arm64` get ~2,000+ clean training examples for $0!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.extract_universal_leaves import (
    assign_split,
    disassemble_via_clang_objdump,
    generate_deterministic_vectors,
    parse_macho_functions,
    trim_arm64_trailing_nops,
    trim_x86_trailing_padding,
)
from verifier.client import (
    ARM64VerifierPool,
    bytes_hex_to_spaced_bytes,
    bytes_hex_to_u32_words,
    is_pure_register_leaf_arm64,
)


def _gen_procedural_specs(count: int = 1800, seed: int = 20261130) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    specs: list[dict[str, Any]] = []
    seen_bodies: set[str] = set()

    def add(name: str, family: str, body: str, seen: str, paras: list[str]) -> None:
        if body in seen_bodies:
            return
        seen_bodies.add(body)
        specs.append({
            "name": name,
            "family": family,
            "c_body": body,
            "seen_prompt": seen,
            "paraphrase_prompts": paras,
        })

    regs = ["x0", "x1", "x2", "x3", "x4", "x5"]
    bin_ops = [
        ("+", "plus", "add"),
        ("-", "minus", "subtract"),
        ("^", "XOR", "bitwise exclusive-or"),
        ("&", "AND", "bitwise and"),
        ("|", "OR", "bitwise or"),
        ("*", "times", "multiply"),
    ]
    cmp_ops = [
        ("<", "unsigned less than"),
        ("<=", "unsigned less than or equal to"),
        (">", "unsigned greater than"),
        (">=", "unsigned greater than or equal to"),
        ("==", "equal to"),
        ("!=", "not equal to"),
    ]

    # Family 1: 2-op & 3-op 64-bit register expression DAGs
    for i in range(count // 4):
        r0, r1, r2 = rng.sample(regs[:4], 3)
        op1, op1_w, _ = rng.choice(bin_ops)
        op2, op2_w, _ = rng.choice(bin_ops)
        c = rng.choice([0, 1, 3, 5, 7, 13, 15, 31, 63, 255, 1023, 4095, 65535])
        if c == 0:
            body = f"return ({r0} {op1} {r1}) {op2} {r2};"
            seen = f"Compute ({r0} {op1} {r1}) {op2} {r2} in unsigned 64-bit arithmetic."
            p1 = f"Combine {r0} and {r1} using {op1_w}, then apply {op2_w} with {r2} (uint64)."
            p2 = f"Return uint64 result of ({r0} {op1} {r1}) {op2} {r2}."
        else:
            body = f"return (({r0} {op1} {r1}) {op2} {r2}) ^ {c}ULL;"
            seen = f"Compute (({r0} {op1} {r1}) {op2} {r2}) XOR {c} in uint64."
            p1 = f"Evaluate ({r0} {op1_w} {r1}) {op2_w} {r2}, then XOR with constant {c}."
            p2 = f"64-bit expression: (({r0} {op1} {r1}) {op2} {r2}) ^ {c}."
        add(f"dag64_{i}", "dag64", body, seen, [p1, p2])

    # Family 2: 32-bit zero-extended arithmetic & bitwise (forces ARM64 w-register codegen!)
    for i in range(count // 5):
        r0, r1, r2 = rng.sample(regs[:4], 3)
        op1, op1_w, _ = rng.choice(bin_ops)
        sh = rng.randint(1, 24)
        dir_op = rng.choice(["<<", ">>"])
        dir_w = "left-shifted" if dir_op == "<<" else "right-shifted"
        body = f"uint32_t a = (uint32_t){r0}, b = (uint32_t){r1}, c = (uint32_t){r2}; return (uint64_t)((a {op1} b) ^ (c {dir_op} {sh}));"
        seen = f"In unsigned 32-bit arithmetic (zero-extended to 64 bits), compute ((uint32({r0}) {op1} uint32({r1})) ^ (uint32({r2}) {dir_op} {sh}))."
        p1 = f"Compute 32-bit ({r0} {op1_w} {r1}) XOR ({r2} {dir_w} by {sh}), returning uint64."
        p2 = f"32-bit unsigned operation: ((w({r0}) {op1} w({r1})) ^ (w({r2}) {dir_op} {sh}))."
        add(f"alu32_{i}", "alu32", body, seen, [p1, p2])

    # Family 3: Branchless conditional selects & predicated arithmetic (csel / csinc / csinv / csneg!)
    for i in range(count // 5):
        r0, r1, r2, r3 = rng.sample(regs[:5], 4)
        cop, cop_w = rng.choice(cmp_ops)
        signed = rng.choice([False, True])
        if signed:
            body = f"return ((int64_t){r0} {cop} (int64_t){r1}) ? {r2} : {r3};"
            seen = f"If signed int64 {r0} is {cop_w.replace('unsigned ', '')} int64 {r1}, return {r2}, else return {r3}."
            p1 = f"Signed 64-bit branchless select: ((int64){r0} {cop} (int64){r1}) ? {r2} : {r3}."
            p2 = f"Choose {r2} when signed {r0} {cop} {r1}, otherwise choose {r3}."
        else:
            k = rng.choice([0, 1, 7, 15, 32, 100, 255, 1024])
            if k == 0:
                body = f"return ({r0} {cop} {r1}) ? ({r2} + {r3}) : ({r2} - {r3});"
                seen = f"If unsigned {r0} {cop} {r1}, return {r2} + {r3}, otherwise return {r2} - {r3}."
                p1 = f"Return {r2} + {r3} when uint64 {r0} is {cop_w} {r1}; else {r2} - {r3}."
                p2 = f"Unsigned conditional add/sub: ({r0} {cop} {r1}) ? ({r2}+{r3}) : ({r2}-{r3})."
            else:
                body = f"return ({r0} {cop} {k}ULL) ? {r1} : {r2};"
                seen = f"If unsigned {r0} {cop} {k}, return {r1}, else return {r2}."
                p1 = f"Compare uint64 {r0} against {k} with '{cop}': select {r1} if true else {r2}."
                p2 = f"Branchless ternary: ({r0} {cop} {k}) ? {r1} : {r2}."
        add(f"csel_{i}", "csel", body, seen, [p1, p2])

    # Family 4: Shift + mask / rotate + combine / bitfield extract+merge (ubfx, bfi, extr, ror!)
    for i in range(count // 6):
        r0, r1 = rng.sample(regs[:4], 2)
        s1 = rng.randint(1, 56)
        s2 = rng.randint(1, 31)
        w = rng.randint(2, min(16, 64 - s1))
        mask = (1 << w) - 1
        kind = i % 3
        if kind == 0:
            body = f"return (({r0} >> {s1}) & {mask}ULL) | (({r1} & {mask}ULL) << {w});"
            seen = f"Extract {w} bits from {r0} at bit {s1} into low bits and place low {w} bits of {r1} above them (shifted left by {w})."
            p1 = f"Pack ({r0} >> {s1}) & 0x{mask:x} with (({r1} & 0x{mask:x}) << {w})."
            p2 = f"Concatenate {w}-bit slice of {r0}[{s1 + w - 1}:{s1}] and low {w} bits of {r1}."
        elif kind == 1:
            body = f"return (({r0} << {s2}) | ({r0} >> {64 - s2})) ^ {r1};"
            seen = f"Rotate 64-bit {r0} left by {s2} bits and XOR with {r1}."
            p1 = f"Circular left shift {r0} by {s2} bits then XOR the result with {r1}."
            p2 = f"Compute rotl64({r0}, {s2}) ^ {r1}."
        else:
            body = f"return ({r0} & ~({mask}ULL << {s1})) | (({r1} & {mask}ULL) << {s1});"
            seen = f"Bitfield insert: replace {w} bits of {r0} starting at bit {s1} with the low {w} bits of {r1}."
            p1 = f"Overwrite bits [{s1 + w - 1}:{s1}] of {r0} using the lowest {w} bits of {r1}."
            p2 = f"Insert {r1}[{w - 1}:0] into {r0} at offset {s1}."
        add(f"bitf_{i}", "bitfield_mix", body, seen, [p1, p2])

    # Family 5: Multiply-add, constant multiply/div/mod, saturating & clamping
    for i in range(count // 6):
        r0, r1, r2 = rng.sample(regs[:4], 3)
        kind = i % 4
        if kind == 0:
            c1 = rng.choice([3, 5, 6, 7, 9, 10, 11, 12, 15, 17, 24, 31, 33, 63, 100, 127, 257])
            c2 = rng.randint(1, 200)
            body = f"return {r0} * {c1}ULL + {r1} + {c2}ULL;"
            seen = f"Compute {c1}*{r0} + {r1} + {c2} modulo 2^64."
            p1 = f"Multiply {r0} by {c1}, add {r1}, and add {c2} (uint64 wrapping)."
            p2 = f"Unsigned 64-bit affine sum: {r0}*{c1} + {r1} + {c2}."
        elif kind == 1:
            d = rng.choice([3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 19, 23, 24, 25, 29, 31, 36, 48, 60, 100, 360, 1000])
            c = rng.randint(0, d - 1)
            body = f"return ({r0} + {c}ULL) / {d}ULL;"
            seen = f"Compute unsigned 64-bit quotient ({r0} + {c}) / {d}."
            p1 = f"Add {c} to uint64 {r0} (wrapping mod 2^64) and divide by {d}."
            p2 = f"Unsigned integer division ({r0} + {c}) // {d}."
        elif kind == 2:
            lo = rng.choice([0, 1, 4, 8, 16, 32, 100])
            hi = lo + rng.choice([15, 63, 100, 255, 511, 1000, 4095, 65535])
            body = f"uint64_t v = {r0} < {lo}ULL ? {lo}ULL : {r0}; return v > {hi}ULL ? {hi}ULL : v;"
            seen = f"Clamp unsigned 64-bit {r0} into the closed interval [{lo}, {hi}]."
            p1 = f"Saturate uint64 {r0} between lower bound {lo} and upper bound {hi}."
            p2 = f"Return min(max({r0}, {lo}), {hi}) in unsigned 64-bit arithmetic."
        else:
            body = f"return ({r0} * {r1}) + {r2};"
            seen = f"Compute multiply-add {r0} * {r1} + {r2} modulo 2^64."
            p1 = f"Return uint64 product of {r0} and {r1} plus {r2}."
            p2 = f"64-bit MADD: {r0}*{r1} + {r2}."
        add(f"arith_{i}", "arith_mix", body, seen, [p1, p2])

    # Family 6: Compound range predicates & flag/mask logic (ccmp / cset / tst)
    for i in range(count // 8):
        r0, r1 = rng.sample(regs[:4], 2)
        lo = rng.randint(1, 200)
        hi = lo + rng.randint(5, 300)
        kind = i % 3
        if kind == 0:
            body = f"return ({r0} >= {lo}ULL && {r0} <= {hi}ULL) ? 1ULL : 0ULL;"
            seen = f"Return 1 if unsigned {r0} is in [{lo}, {hi}], else 0."
            p1 = f"Check whether uint64 {r0} satisfies {lo} <= {r0} <= {hi}."
            p2 = f"Inclusive range predicate [{lo}, {hi}] on {r0}."
        elif kind == 1:
            mask = rng.choice([0x3, 0x7, 0xF, 0x1F, 0x3F, 0xFF, 0x101, 0x8001, 0xF0F0])
            body = f"return (({r0} & {mask}ULL) == 0ULL) ? {r1} : ({r1} + 1ULL);"
            seen = f"If ({r0} & 0x{mask:x}) == 0 return {r1}, else return {r1} + 1."
            p1 = f"Increment {r1} by 1 iff any bit in mask 0x{mask:x} is set in {r0}."
            p2 = f"Return {r1} + (({r0} & 0x{mask:x}) != 0)."
        else:
            b1 = rng.randint(0, 62)
            b2 = rng.randint(0, 62)
            body = f"return (({r0} >> {b1}) & 1ULL) ^ (({r1} >> {b2}) & 1ULL);"
            seen = f"Return the XOR of bit {b1} of {r0} and bit {b2} of {r1}."
            p1 = f"Extract bit {b1} from {r0} and bit {b2} from {r1}, returning their 1-bit XOR."
            p2 = f"Compare bit {b1} of {r0} against bit {b2} of {r1} (1 if different, 0 if equal)."
        add(f"pred_{i}", "predicate", body, seen, [p1, p2])

    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1800)
    parser.add_argument("--bench-iters", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "procedural_seed")
    args = parser.parse_args()

    t0 = time.perf_counter()
    specs = _gen_procedural_specs(count=args.count)
    vectors = generate_deterministic_vectors(seed=20261130, count=64)

    # Deduplicate against existing universal_leaves and synthetic_seed ARM64 bytes!
    existing_arm64: set[str] = set()
    for p in [
        ROOT / "data" / "universal_leaves" / "all.jsonl",
        ROOT / "data" / "synthetic_seed" / "all.jsonl",
    ]:
        if p.exists():
            for ln in p.read_text().splitlines():
                if ln.strip():
                    existing_arm64.add(json.loads(ln)["arm64_hex"])

    # Compile in chunks of 400 so clang stays super fast
    candidates: list[tuple[dict[str, Any], bytes, bytes]] = []
    chunk_sz = 400
    with tempfile.TemporaryDirectory(prefix="anc_proc_") as td:
        for ci in range(0, len(specs), chunk_sz):
            chunk = specs[ci : ci + chunk_sz]
            c_path = Path(td) / f"c_{ci}.c"
            lines = ["#include <stdint.h>\n"]
            for s in chunk:
                lines.append(
                    f"__attribute__((noinline)) uint64_t {s['name']}"
                    f"(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {{\n"
                    f"  (void)x0;(void)x1;(void)x2;(void)x3;(void)x4;(void)x5;\n"
                    f"  {s['c_body']}\n"
                    f"}}\n"
                )
            c_path.write_text("".join(lines))
            o_arm = Path(td) / f"a_{ci}.o"
            o_x86 = Path(td) / f"x_{ci}.o"
            subprocess.run(
                ["/usr/bin/clang", "-arch", "arm64", "-O2", "-fno-vectorize", "-fno-slp-vectorize",
                 "-mgeneral-regs-only", "-c", str(c_path), "-o", str(o_arm)],
                check=True,
            )
            subprocess.run(
                ["/usr/bin/clang", "-arch", "x86_64", "-O2", "-fno-vectorize", "-fno-slp-vectorize",
                 "-c", str(c_path), "-o", str(o_x86)],
                check=True,
            )
            raw_a = o_arm.read_bytes()
            raw_x = o_x86.read_bytes()
            arm_syms = {k.lstrip("_"): v.raw for k, v in parse_macho_functions(memoryview(raw_a), 0, len(raw_a)).items()}
            x86_syms = {k.lstrip("_"): v.raw for k, v in parse_macho_functions(memoryview(raw_x), 0, len(raw_x)).items()}
            for s in chunk:
                if s["name"] not in arm_syms or s["name"] not in x86_syms:
                    continue
                ar = trim_arm64_trailing_nops(arm_syms[s["name"]])
                xr = trim_x86_trailing_padding(x86_syms[s["name"]])
                ok, _ = is_pure_register_leaf_arm64(ar, max_bytes=256)
                if not ok:
                    continue
                ah = ar.hex()
                if ah in existing_arm64:
                    continue
                existing_arm64.add(ah)
                candidates.append((s, xr, ar))

    print(f"[proc] Compiled {len(candidates)} unique ARM64 candidates; live-verifying on M1...")
    pool = ARM64VerifierPool()
    verified: list[dict[str, Any]] = []
    try:
        batch = [
            {
                "code_hex": ar.hex(),
                "inputs": vectors,
                "expected": None,
                "bench_iters": args.bench_iters,
                "require_pure_leaf": True,
                "return_outputs": True,
            }
            for (_s, _xr, ar) in candidates
        ]
        results = pool.verify_batch(batch)
        for (s, xr, ar), res in zip(candidates, results):
            if not res["ok"] or res["crashed"] or "outputs" not in res:
                continue
            outs = [int(x) for x in res["outputs"]]
            if len(set(outs)) <= 1:
                continue
            shash = hashlib.sha256(f"proc|{s['family']}|{s['name']}".encode()).hexdigest()[:16]
            verified.append({
                "id": f"proc_{len(verified):05d}",
                "split": assign_split(shash),
                "structural_hash": shash,
                "abi": "u64_reg",
                "family": s["family"],
                "symbol": s["name"],
                "c_body": s["c_body"],
                "seen_prompt": s["seen_prompt"],
                "paraphrase_prompts": s["paraphrase_prompts"],
                "x86_64_hex": xr.hex(),
                "x86_64_spaced": bytes_hex_to_spaced_bytes(xr.hex()),
                "x86_64_bytes": len(xr),
                "arm64_hex": ar.hex(),
                "arm64_spaced": bytes_hex_to_spaced_bytes(ar.hex()),
                "arm64_u32_words": bytes_hex_to_u32_words(ar.hex()),
                "arm64_bytes": len(ar),
                "arm64_insns": len(ar) // 4,
                "baseline_ns": round(float(res["ns_per_call"]), 4),
                "test_inputs": vectors,
                "test_outputs": [str(x) for x in outs],
            })
    finally:
        pool.close()

    disassemble_via_clang_objdump(verified)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "all.jsonl").open("w") as f:
        for r in verified:
            f.write(json.dumps(r) + "\n")

    summary = {
        "generated_specs": len(specs),
        "verified_unique": len(verified),
        "train": sum(1 for r in verified if r["split"] == "train"),
        "val": sum(1 for r in verified if r["split"] == "val"),
        "test": sum(1 for r in verified if r["split"] == "test"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("[done] Procedural seed summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
