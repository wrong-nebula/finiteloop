"""Build a Zero-Leakage CEGIS (Counterexample-Guided Neural Repair) Dataset (`pipeline/build_cegis_dataset.py`).

Generates realistic near-miss ARM64 bugs strictly from `data/colab_bundle/train.jsonl` and `val.jsonl`
(ZERO overlap with `test.jsonl` or `test_dsc.jsonl`!), mirroring the real failure modes observed in
Round 6 `exp52` and `exp51`:
  1. Condition-code confusion (`eq<->ne`, `lt<->lo`, `gt<->hi`, `ge<->hs`, `le<->ls`, `lt<->le`)
  2. 32-bit vs 64-bit width mismatch (`sf` bit 31 flip on ALU/shift/cmp/csel)
  3. Immediate off-by-one / shift-amount error (imm12 ± 1, bitfield immr/imms ± 1)
  4. ALU opcode confusion (`add<->sub`, `and<->orr<->eor`, `lsl<->lsr<->asr`)
  5. Register operand swap (`Rn<->Rm`, `x0<->x1`)
  6. Dropped body instruction (missing final mask/add/cmp)

For every mutated draft, runs Apple M1 `MAP_JIT` (+ Z3 `2^384` when vectors pass!) to extract a
genuine failing counterexample `(x0..x5, expected, actual)` and formats a compact repair prompt:
  (x86_64 asm, buggy ARM64 u32_words + disasm, exact counterexample) -> fixed ARM64 u32_words.

Run (CPU-only, gentle):
    nice -n 10 python3 pipeline/build_cegis_dataset.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import re
import subprocess
import tempfile
from verifier.arm64_lifter import prove_arm64_equiv_z3  # noqa: E402
from verifier.client import (  # noqa: E402
    ARM64VerifierPool,
    bytes_hex_to_u32_words,
    is_pure_register_leaf_arm64,
)


def _batch_disassemble_arm64(raws: list[bytes]) -> list[list[str]]:
    """Disassemble thousands of ARM64 byte snippets in ONE `clang` + `objdump` invocation."""
    if not raws:
        return []
    with tempfile.TemporaryDirectory() as td:
        s_path = Path(td) / "batch.s"
        o_path = Path(td) / "batch.o"
        lines = [".text", ".p2align 2", ".globl _anchor", "_anchor:", "  .long 0xd65f03c0"]
        for i, raw in enumerate(raws):
            words = [struct.unpack_from("<I", raw, j)[0] for j in range(0, len(raw), 4)]
            lines.append(f".globl _d_{i}")
            lines.append(f"_d_{i}:")
            for w in words:
                lines.append(f"  .long 0x{w:08x}")
        s_path.write_text("\n".join(lines) + "\n")
        subprocess.run(["/usr/bin/clang", "-arch", "arm64", "-c", str(s_path), "-o", str(o_path)], check=True)
        out = subprocess.run(["/usr/bin/objdump", "-d", "--no-show-raw-insn", str(o_path)], capture_output=True, text=True, check=True).stdout
    by_idx: dict[int, list[str]] = {}
    cur: int | None = None
    for ln in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <_d_(\d+)>:", ln)
        if m:
            cur = int(m.group(1))
            by_idx[cur] = []
            continue
        if re.match(r"^[0-9a-f]+ <", ln):
            cur = None
            continue
        if cur is not None and "\t" in ln:
            asm = re.sub(r"\s+", " ", ln.split("\t", 1)[1].replace("\t", " ")).strip()
            if asm:
                by_idx[cur].append(asm)
    return [by_idx.get(i, []) for i in range(len(raws))]

ARM64_RET = 0xD65F03C0

# Realistic ARM64 condition-code confusion pairs (cond bits 12..15 in csel/csinc/csinv/csneg/ccmp)
COND_MUTATIONS: dict[int, list[int]] = {
    0x0: [0x1],              # eq -> ne
    0x1: [0x0],              # ne -> eq
    0x2: [0x3, 0xA, 0x8],    # hs -> lo, ge, hi
    0x3: [0x2, 0xB, 0x9],    # lo -> hs, lt, ls
    0x8: [0x9, 0xC, 0x2],    # hi -> ls, gt, hs
    0x9: [0x8, 0xD, 0x3],    # ls -> hi, le, lo
    0xA: [0xB, 0x2, 0xC],    # ge -> lt, hs, gt
    0xB: [0xA, 0x3, 0xD],    # lt -> ge, lo, le
    0xC: [0xD, 0x8, 0xA],    # gt -> le, hi, ge
    0xD: [0xC, 0x9, 0xB],    # le -> gt, ls, lt
}


def mutate_arm64_instruction(words: list[int], rng: random.Random) -> list[tuple[list[int], str]]:
    """Return realistic single-bug ARM64 variants `(mutated_words, bug_kind)`."""
    n = len(words)
    if n < 2 or words[-1] != ARM64_RET:
        return []
    body = words[:-1]
    out: list[tuple[list[int], str]] = []

    indices = list(range(len(body)))
    rng.shuffle(indices)

    for idx in indices:
        w = body[idx]
        op0 = (w >> 25) & 0xF

        # 1. Conditional select (`csel`, `csinc`, `csinv`, `csneg`): bits [28:21] == 0b11010100 -> (w>>21)&0xFF == 0xD4
        if ((w >> 21) & 0xFF) == 0xD4 and ((w >> 11) & 1) == 0:
            cond = (w >> 12) & 0xF
            for mc in COND_MUTATIONS.get(cond, []):
                nw = (w & ~(0xF << 12)) | (mc << 12)
                out.append((body[:idx] + [nw] + body[idx + 1 :] + [ARM64_RET], "cond_code_bug"))

        # 2. Add/Sub immediate: bits [28:24] == 0b10001
        if ((w >> 24) & 0x1F) == 0x11:
            # Flip add <-> sub (bit 30)
            out.append((body[:idx] + [w ^ (1 << 30)] + body[idx + 1 :] + [ARM64_RET], "add_sub_flip"))
            # Imm12 ± 1
            imm12 = (w >> 10) & 0xFFF
            delta = rng.choice([-1, 1])
            nimm = (imm12 + delta) & 0xFFF
            if nimm != imm12:
                nw = (w & ~(0xFFF << 10)) | (nimm << 10)
                out.append((body[:idx] + [nw] + body[idx + 1 :] + [ARM64_RET], "imm12_off_by_one"))
            # Flip 32-bit <-> 64-bit (`sf` bit 31)
            out.append((body[:idx] + [w ^ (1 << 31)] + body[idx + 1 :] + [ARM64_RET], "width_32_64_bug"))

        # 3. Logical shifted register (`and`/`orr`/`eor`/`ands`): op0 in (0x5, 0xD) and bit 24 == 0
        if (op0 & 0x7) == 0x5 and ((w >> 24) & 1) == 0:
            opc = (w >> 29) & 0x3
            if opc in (0, 1, 2):
                alt_opc = (opc + 1) % 3
                nw = (w & ~(0x3 << 29)) | (alt_opc << 29)
                out.append((body[:idx] + [nw] + body[idx + 1 :] + [ARM64_RET], "bitwise_op_bug"))
            # Flip 32-bit <-> 64-bit
            out.append((body[:idx] + [w ^ (1 << 31)] + body[idx + 1 :] + [ARM64_RET], "width_32_64_bug"))

        # 4. Add/Sub shifted register: (op0 & 0x7) == 0x5 and ((w >> 24) & 1) == 1 and ((w >> 21) & 1) == 0
        if (op0 & 0x7) == 0x5 and ((w >> 24) & 1) == 1 and ((w >> 21) & 1) == 0:
            out.append((body[:idx] + [w ^ (1 << 30)] + body[idx + 1 :] + [ARM64_RET], "add_sub_flip"))
            out.append((body[:idx] + [w ^ (1 << 31)] + body[idx + 1 :] + [ARM64_RET], "width_32_64_bug"))

        # 5. Bitfield (`sbfm`/`bfm`/`ubfm`, covers `lsl`/`lsr`/`asr`/`ubfx`/`sbfx`/`bfi`): bits [28:23] == 0b100110
        if ((w >> 23) & 0x3F) == 0x26:
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            sf = (w >> 31) & 1
            lim = 63 if sf else 31
            if immr < lim:
                nw = (w & ~(0x3F << 16)) | (((immr + 1) & lim) << 16)
                out.append((body[:idx] + [nw] + body[idx + 1 :] + [ARM64_RET], "bitfield_shift_bug"))
            if imms > 0:
                nw = (w & ~(0x3F << 10)) | (((imms - 1) & lim) << 10)
                out.append((body[:idx] + [nw] + body[idx + 1 :] + [ARM64_RET], "bitfield_width_bug"))
            # Signed vs unsigned bitfield confusion (`sbfm` opc=0 <-> `ubfm` opc=2)
            opc = (w >> 29) & 0x3
            if opc in (0, 2):
                nw = (w & ~(0x3 << 29)) | ((2 if opc == 0 else 0) << 29)
                out.append((body[:idx] + [nw] + body[idx + 1 :] + [ARM64_RET], "signed_unsigned_shift_bug"))

        # 6. Register swap `x0 <-> x1` in Rn (bits 5..9)
        rn = (w >> 5) & 0x1F
        if rn in (0, 1):
            nw = (w & ~(0x1F << 5)) | ((1 - rn) << 5)
            out.append((body[:idx] + [nw] + body[idx + 1 :] + [ARM64_RET], "reg_operand_bug"))

    # 7. Dropped instruction (only when >= 3 body instructions)
    if len(body) >= 3:
        drop_i = rng.randrange(len(body))
        out.append((body[:drop_i] + body[drop_i + 1 :] + [ARM64_RET], "dropped_insn_bug"))

    rng.shuffle(out)
    return out


def format_cegis_prompt(
    x86_asm: str,
    draft_words: str,
    draft_asm: list[str],
    passed: int,
    total: int,
    cex: dict[str, Any],
) -> str:
    in_str = ", ".join(f"x{k}=0x{int(v):x}" for k, v in enumerate(cex["inputs"]))
    return (
        "Repair the buggy ARM64 pure-register leaf function so it matches the x86_64 reference.\n"
        f"x86_64 assembly:\n{x86_asm.strip()}\n\n"
        f"Buggy ARM64 u32_words: {draft_words}\n"
        f"Buggy ARM64 disassembly:\n" + "\n".join(draft_asm) + "\n\n"
        f"Verifier result: {passed}/{total} passed.\n"
        f"Counterexample ({cex['source']}): {in_str} -> expected=0x{int(cex['expected']):x}, actual=0x{int(cex['actual']):x}\n"
        "Output ONLY the repaired space-separated 32-bit hex ARM64 u32_words ending in d65f03c0:"
    )


def _process_split(
    rows: list[dict[str, Any]],
    pool: ARM64VerifierPool,
    max_pairs: int,
    per_fn: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    pairs: list[dict[str, Any]] = []

    for r in shuffled:
        if len(pairs) >= max_pairs:
            break
        base_raw = bytes.fromhex(r["arm64_hex"])
        if not (8 <= len(base_raw) <= 64):
            continue
        x86_asm = str(r.get("x86_64_asm") or "").strip()
        if not x86_asm:
            continue
        inputs = json.loads(r["test_inputs_json"]) if isinstance(r.get("test_inputs_json"), str) else r.get("test_inputs")
        expected = [int(x) for x in (json.loads(r["test_outputs_json"]) if isinstance(r.get("test_outputs_json"), str) else r.get("test_outputs"))]
        if not inputs or not expected:
            continue

        base_words = [struct.unpack_from("<I", base_raw, i)[0] for i in range(0, len(base_raw), 4)]
        muts = mutate_arm64_instruction(base_words, rng)
        got_here = 0
        seen_draft: set[bytes] = {base_raw}
        for m_words, bug_kind in muts:
            if got_here >= per_fn or len(pairs) >= max_pairs:
                break
            cand_raw = b"".join(struct.pack("<I", w & 0xFFFFFFFF) for w in m_words)
            if cand_raw in seen_draft:
                continue
            ok_leaf, _ = is_pure_register_leaf_arm64(cand_raw, max_bytes=64)
            if not ok_leaf:
                continue
            seen_draft.add(cand_raw)

            vr = pool.verify_one(cand_raw.hex(), inputs, expected, bench_iters=0, return_outputs=True)
            if vr.crashed or not vr.outputs:
                continue

            cex: dict[str, Any] | None = None
            if vr.passed < vr.total:
                for inp, exp_v, act_v in zip(inputs, expected, vr.outputs):
                    if int(act_v) != int(exp_v):
                        cex = {"source": "m1_vector", "inputs": inp, "expected": int(exp_v), "actual": int(act_v)}
                        break
            else:
                # Subtle bug that slipped past test vectors — ask Z3 2^384 for an exact counterexample!
                pr = prove_arm64_equiv_z3(base_raw, cand_raw, timeout_ms=1000)
                if pr.get("status") == "counterexample_found" and pr.get("counterexample"):
                    c = pr["counterexample"]
                    cex = {
                        "source": "z3_2_384",
                        "inputs": c["inputs"],
                        "expected": int(c["expected"]),
                        "actual": int(c["actual"]),
                    }
            if cex is None:
                continue

            draft_u32 = bytes_hex_to_u32_words(cand_raw.hex())
            pairs.append({
                "id": f"cegis_{r['id']}_{got_here}",
                "parent_id": r["id"],
                "bug_kind": bug_kind,
                "cex_source": cex["source"],
                "passed": vr.passed,
                "total": vr.total,
                "cex": cex,
                "draft_raw_hex": cand_raw.hex(),
                "target_arm64_u32_words": r.get("arm64_u32_words") or bytes_hex_to_u32_words(r["arm64_hex"]),
                "draft_arm64_u32_words": draft_u32,
                "arm64_hex": r["arm64_hex"],
                "x86_64_asm": x86_asm,
            })
            got_here += 1

    # Single-shot batch disassembly for all drafts!
    disasms = _batch_disassemble_arm64([bytes.fromhex(p["draft_raw_hex"]) for p in pairs])
    final_pairs: list[dict[str, Any]] = []
    for p, draft_asm in zip(pairs, disasms):
        if not draft_asm:
            continue
        p["prompt"] = format_cegis_prompt(
            p["x86_64_asm"], p["draft_arm64_u32_words"], draft_asm, p["passed"], p["total"], p["cex"]
        )
        p.pop("cex", None)
        p.pop("draft_raw_hex", None)
        final_pairs.append(p)
    return final_pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-max", type=int, default=4000)
    ap.add_argument("--val-max", type=int, default=400)
    ap.add_argument("--per-fn", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    try:
        os.nice(10)
    except OSError:
        pass

    t0 = time.perf_counter()
    train_rows = [json.loads(ln) for ln in (ROOT / "data/colab_bundle/train.jsonl").read_text().splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in (ROOT / "data/colab_bundle/val.jsonl").read_text().splitlines() if ln.strip()]

    pool = ARM64VerifierPool(num_workers=args.workers)
    try:
        print(f"[cegis] Building zero-leakage CEGIS repair dataset from train ({len(train_rows)}) + val ({len(val_rows)})...", flush=True)
        train_pairs = _process_split(train_rows, pool, max_pairs=args.train_max, per_fn=args.per_fn, seed=20261201)
        val_pairs = _process_split(val_rows, pool, max_pairs=args.val_max, per_fn=1, seed=20261202)
    finally:
        pool.close()

    out_dir = ROOT / "data/cegis_repair"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_cegis.jsonl").write_text("\n".join(json.dumps(r) for r in train_pairs) + "\n")
    (out_dir / "val_cegis.jsonl").write_text("\n".join(json.dumps(r) for r in val_pairs) + "\n")

    kinds: dict[str, int] = {}
    z3_cnt = 0
    for p in train_pairs:
        kinds[p["bug_kind"]] = kinds.get(p["bug_kind"], 0) + 1
        if p["cex_source"] == "z3_2_384":
            z3_cnt += 1
    print(
        f"[cegis] Built train={len(train_pairs)} (z3_only_cex={z3_cnt}) | val={len(val_pairs)} in {time.perf_counter()-t0:.1f}s -> {out_dir}\n"
        f"        bug_kinds={kinds}",
        flush=True,
    )


if __name__ == "__main__":
    main()
