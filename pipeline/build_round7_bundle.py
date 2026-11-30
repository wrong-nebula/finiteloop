"""Assemble Compact, Zero-Leakage Round 7 Colab Bundle (`data/round7_bundle/` + `/tmp` or local `.tar.gz`).

Creates slim JSONLs (stripping multi-MB `test_inputs_json`/`test_outputs_json` from Colab upload since
final verification runs natively on Apple Silicon M1 + Z3!) for ALL THREE Round 7 tracks:
  1. `exp60_r7_sse_to_neon_05b`:
     - Merged `638` Clang `-O2` SSE4.2<->NEON + `846` real Apple `dyld_shared_cache` SSE/AVX<->NEON (`1,484` pairs)
     - Deterministic zero-leakage split -> `neon_train.jsonl`, `neon_val.jsonl`, `neon_test.jsonl`
     - Also saves full-vector `data/neon_simd/r7_neon_test_full.jsonl` locally for M1+Z3 `2^512` eval!
  2. `exp61_r7_cegis_repair_05b`:
     - `cegis_train.jsonl` + `cegis_val.jsonl` (strictly from `train.jsonl` + `val.jsonl`, ZERO test overlap!)
     - Real held-out Round 6 `exp52` failures on `test.jsonl` (`307`) and `test_dsc.jsonl` (`392`)
       formatted with exact M1/Z3 counterexamples -> `cegis_eval_exp52_test.jsonl`, `cegis_eval_exp52_dsc.jsonl`
  3. `exp62_r7_x86_15b_dsc`:
     - `scalar_train_r7.jsonl`: existing `5,351` `train.jsonl` + `+1,155` new `train`-split real Apple DSC leaves
       from `data/dyld_shared_cache_leaves_r7_extra.jsonl` = `6,506` verified functions (`4,620` REAL Apple Mach-O!)
     - Strictly disjoint from frozen `test.jsonl` (`307`) and `test_dsc.jsonl` (`392`) — asserted programmatically!
     - `scalar_test.jsonl` (`307`) & `scalar_test_dsc.jsonl` (`392`) slim eval files.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.build_cegis_dataset import _batch_disassemble_arm64, format_cegis_prompt  # noqa: E402
from verifier.client import ARM64VerifierPool, bytes_hex_to_u32_words, is_pure_register_leaf_arm64  # noqa: E402

OUT_DIR = ROOT / "data" / "round7_bundle"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))


def _slim_x86(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": r["id"],
        "source": r.get("source") or r.get("source_binary") or r.get("source_kind") or "",
        "source_kind": r.get("source_kind", ""),
        "symbol": r.get("symbol", ""),
        "arm64_bytes": int(r.get("arm64_bytes") or len(bytes.fromhex(r["arm64_hex"]))),
        "arm64_u32_words": r.get("arm64_u32_words") or bytes_hex_to_u32_words(r["arm64_hex"]),
        "x86_64_spaced": r.get("x86_64_spaced") or " ".join(r["x86_64_hex"][i : i + 2] for i in range(0, len(r["x86_64_hex"]), 2)),
        "x86_64_asm": r.get("x86_64_asm", ""),
    }


def build_neon_splits() -> dict[str, int]:
    """Merge Clang SSE4.2<->NEON (638) + real Apple DSC SSE/AVX<->NEON (846) with zero duplicate leakage."""
    clang_train = _load_jsonl(ROOT / "data/neon_simd/train_neon.jsonl")
    clang_val = _load_jsonl(ROOT / "data/neon_simd/val_neon.jsonl")
    clang_test = _load_jsonl(ROOT / "data/neon_simd/test_neon.jsonl")
    dsc_all = _load_jsonl(ROOT / "data/neon_simd/dsc_neon_leaves.jsonl")

    seen_arm64: set[str] = set()
    train_full: list[dict[str, Any]] = []
    val_full: list[dict[str, Any]] = []
    test_full: list[dict[str, Any]] = []

    for split_list, bucket in [(clang_train, train_full), (clang_val, val_full), (clang_test, test_full)]:
        for r in split_list:
            hx = r["arm64_hex"]
            if hx in seen_arm64:
                continue
            seen_arm64.add(hx)
            bucket.append(r)

    # Split real Apple DSC NEON leaves deterministically by structural_hash (80% train / 10% val / 10% test)
    for r in dsc_all:
        hx = r["arm64_hex"]
        if hx in seen_arm64:
            continue
        seen_arm64.add(hx)
        hkey = str(r.get("structural_hash") or r["id"])
        hv = int(hashlib.sha256(hkey.encode()).hexdigest()[:8], 16) % 100
        if hv < 10:
            test_full.append(r)
        elif hv < 20:
            val_full.append(r)
        else:
            train_full.append(r)

    # Save full test file locally (with test_inputs/test_outputs) for native M1+Z3 2^512 evaluation!
    _write_jsonl(ROOT / "data/neon_simd/r7_neon_test_full.jsonl", test_full)

    # Slim copies for Colab upload
    _write_jsonl(OUT_DIR / "neon_train.jsonl", [_slim_x86(r) for r in train_full])
    _write_jsonl(OUT_DIR / "neon_val.jsonl", [_slim_x86(r) for r in val_full])
    _write_jsonl(OUT_DIR / "neon_test.jsonl", [_slim_x86(r) for r in test_full])

    n_test_clang = sum(1 for r in test_full if r.get("source") == "clang_sse42_neon")
    n_test_dsc = sum(1 for r in test_full if r.get("source") != "clang_sse42_neon")
    print(
        f"[bundle] NEON: train={len(train_full)}, val={len(val_full)}, "
        f"test={len(test_full)} (clang={n_test_clang}, apple_dsc={n_test_dsc})",
        flush=True,
    )
    return {"neon_train": len(train_full), "neon_val": len(val_full), "neon_test": len(test_full)}


def _parse_u32_text(text: str) -> bytes | None:
    toks = str(text).strip().split()
    if not toks:
        return None
    try:
        return b"".join(struct.pack("<I", int(t, 16) & 0xFFFFFFFF) for t in toks)
    except Exception:
        return None


def build_real_exp52_cegis_eval(
    bon_path: Path,
    ref_path: Path,
    out_path: Path,
    pool: ARM64VerifierPool,
    label: str,
) -> int:
    """Build real held-out CEGIS repair prompts for every function that Round 6 `exp52` failed in Bo16!"""
    ref_map = {r["id"]: r for r in _load_jsonl(ref_path)}
    pending: list[dict[str, Any]] = []

    for row in _load_jsonl(bon_path):
        rid = row["id"]
        ref = ref_map.get(rid)
        if not ref:
            continue
        inputs = json.loads(ref["test_inputs_json"]) if isinstance(ref.get("test_inputs_json"), str) else ref["test_inputs"]
        expected = [int(x) for x in (json.loads(ref["test_outputs_json"]) if isinstance(ref.get("test_outputs_json"), str) else ref["test_outputs"])]

        drafts = [b for b in (_parse_u32_text(c) for c in row.get("candidates", [])) if b is not None]
        best_draft: bytes | None = None
        best_passed = -1
        best_cex: dict[str, Any] | None = None
        passed_any = False

        for d in drafts:
            ok_leaf, _ = is_pure_register_leaf_arm64(d)
            if not ok_leaf:
                continue
            vr = pool.verify_one(d.hex(), inputs, expected, bench_iters=0, return_outputs=True)
            if vr.ok and not vr.crashed and vr.passed == vr.total:
                passed_any = True
                break
            if not vr.crashed and vr.outputs and vr.passed > best_passed:
                for inp, exp_v, act_v in zip(inputs, expected, vr.outputs):
                    if int(act_v) != int(exp_v):
                        best_draft = d
                        best_passed = vr.passed
                        best_cex = {
                            "source": "m1_jit",
                            "inputs": [int(v) for v in inp],
                            "expected": int(exp_v),
                            "actual": int(act_v),
                        }
                        break

        if passed_any or best_draft is None or best_cex is None:
            continue

        pending.append({
            "id": rid,
            "parent_id": rid,
            "source": ref.get("source_binary") or ref.get("source_kind") or "",
            "x86_64_asm": str(ref.get("x86_64_asm") or "").strip(),
            "draft_raw_hex": best_draft.hex(),
            "draft_arm64_u32_words": bytes_hex_to_u32_words(best_draft.hex()),
            "passed": best_passed,
            "total": len(inputs),
            "cex": best_cex,
            "target_arm64_u32_words": ref.get("arm64_u32_words") or bytes_hex_to_u32_words(ref["arm64_hex"]),
        })

    disasms = _batch_disassemble_arm64([bytes.fromhex(p["draft_raw_hex"]) for p in pending])
    out_rows: list[dict[str, Any]] = []
    for p, dasm in zip(pending, disasms):
        if not dasm:
            continue
        out_rows.append({
            "id": p["id"],
            "parent_id": p["parent_id"],
            "source": p["source"],
            "draft_passed": p["passed"],
            "total": p["total"],
            "prompt": format_cegis_prompt(p["x86_64_asm"], p["draft_arm64_u32_words"], dasm, p["passed"], p["total"], p["cex"]),
            "target_arm64_u32_words": p["target_arm64_u32_words"],
        })

    _write_jsonl(out_path, out_rows)
    print(f"[bundle] CEGIS eval ({label}): {len(out_rows)} real exp52 failed functions -> {out_path.name}", flush=True)
    return len(out_rows)


def build_scalar_r7() -> dict[str, int]:
    """Build zero-leakage Round 7 expanded scalar corpus for Qwen2.5-Coder-1.5B."""
    orig_train = _load_jsonl(ROOT / "data/colab_bundle/train.jsonl")
    orig_test = _load_jsonl(ROOT / "data/colab_bundle/test.jsonl")
    orig_test_dsc = _load_jsonl(ROOT / "data/colab_bundle/test_dsc.jsonl")
    extra_dsc = _load_jsonl(ROOT / "data/dyld_shared_cache_leaves_r7_extra.jsonl")

    forbidden_arm64 = {r["arm64_hex"] for r in orig_test} | {r["arm64_hex"] for r in orig_test_dsc}
    forbidden_x86 = {r["x86_64_hex"] for r in orig_test} | {r["x86_64_hex"] for r in orig_test_dsc}
    forbidden_ids = {r["id"] for r in orig_test} | {r["id"] for r in orig_test_dsc}

    seen_arm64: set[str] = set()
    merged_train: list[dict[str, Any]] = []
    skipped_orig = 0
    for r in orig_train:
        if r["id"] in forbidden_ids or r["arm64_hex"] in forbidden_arm64 or r["x86_64_hex"] in forbidden_x86:
            skipped_orig += 1
            continue
        if r["arm64_hex"] in seen_arm64:
            continue
        seen_arm64.add(r["arm64_hex"])
        merged_train.append(_slim_x86(r))

    added = 0
    for r in extra_dsc:
        if r.get("split") != "train":
            continue
        if r["id"] in forbidden_ids or r["arm64_hex"] in forbidden_arm64 or r["x86_64_hex"] in forbidden_x86:
            continue
        if r["arm64_hex"] in seen_arm64:
            continue
        seen_arm64.add(r["arm64_hex"])
        merged_train.append(_slim_x86(r))
        added += 1

    # Hard zero-leakage assertion
    train_arm64 = {r["arm64_u32_words"] for r in merged_train}
    test_arm64 = {_slim_x86(r)["arm64_u32_words"] for r in orig_test}
    dsc_arm64 = {_slim_x86(r)["arm64_u32_words"] for r in orig_test_dsc}
    assert not (train_arm64 & test_arm64), f"Leakage with test.jsonl: {len(train_arm64 & test_arm64)}"
    assert not (train_arm64 & dsc_arm64), f"Leakage with test_dsc.jsonl: {len(train_arm64 & dsc_arm64)}"

    _write_jsonl(OUT_DIR / "scalar_train_r7.jsonl", merged_train)
    _write_jsonl(OUT_DIR / "scalar_test.jsonl", [_slim_x86(r) for r in orig_test])
    _write_jsonl(OUT_DIR / "scalar_test_dsc.jsonl", [_slim_x86(r) for r in orig_test_dsc])
    print(
        f"[bundle] Scalar R7: train={len(merged_train)} (+{added} new Apple DSC leaves, filtered {skipped_orig} orig overlaps), "
        f"test={len(orig_test)}, test_dsc={len(orig_test_dsc)} | ZERO LEAKAGE VERIFIED",
        flush=True,
    )
    return {"scalar_train_r7": len(merged_train), "scalar_added_dsc": added}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    stats.update(build_neon_splits())
    stats.update(build_scalar_r7())

    # Copy slim CEGIS train/val (strictly zero leakage against test + test_dsc)
    cegis_train_src = ROOT / "data/cegis_repair/train_cegis.jsonl"
    cegis_val_src = ROOT / "data/cegis_repair/val_cegis.jsonl"
    if cegis_train_src.exists() and cegis_val_src.exists():
        test_ids = {r["id"] for r in _load_jsonl(ROOT / "data/colab_bundle/test.jsonl")} | {
            r["id"] for r in _load_jsonl(ROOT / "data/colab_bundle/test_dsc.jsonl")
        }
        c_train = _load_jsonl(cegis_train_src)
        c_val = _load_jsonl(cegis_val_src)
        assert not any(r.get("parent_id") in test_ids for r in c_train), "CEGIS train leaked test ID!"
        assert not any(r.get("parent_id") in test_ids for r in c_val), "CEGIS val leaked test ID!"
        _write_jsonl(OUT_DIR / "cegis_train.jsonl", [
            {"id": r["id"], "parent_id": r["parent_id"], "prompt": r["prompt"], "target_arm64_u32_words": r["target_arm64_u32_words"]}
            for r in c_train
        ])
        _write_jsonl(OUT_DIR / "cegis_val.jsonl", [
            {"id": r["id"], "parent_id": r["parent_id"], "prompt": r["prompt"], "target_arm64_u32_words": r["target_arm64_u32_words"]}
            for r in c_val
        ])
        stats["cegis_train"] = len(c_train)
        stats["cegis_val"] = len(c_val)
        print(f"[bundle] CEGIS train={len(c_train)}, val={len(c_val)} | ZERO LEAKAGE VERIFIED", flush=True)
    else:
        print(f"[bundle] NOTE: {cegis_train_src} not ready yet; building NEON + Scalar15B bundle first!", flush=True)

    # Build real held-out exp52 failure eval prompts using native M1 verifier
    pool = ARM64VerifierPool(num_workers=1)
    try:
        stats["cegis_eval_test"] = build_real_exp52_cegis_eval(
            ROOT / "runs/round6_t4/bon16_r6_x86_warm_test.jsonl",
            ROOT / "data/colab_bundle/test.jsonl",
            OUT_DIR / "cegis_eval_exp52_test.jsonl",
            pool,
            "exp52 test.jsonl",
        )
        stats["cegis_eval_dsc"] = build_real_exp52_cegis_eval(
            ROOT / "runs/round6_t4/bon16_r6_x86_warm_test_dsc.jsonl",
            ROOT / "data/colab_bundle/test_dsc.jsonl",
            OUT_DIR / "cegis_eval_exp52_dsc.jsonl",
            pool,
            "exp52 test_dsc.jsonl",
        )
    finally:
        pool.close()

    # Package compact tarball into /private/var/folders/.../opencode or OUT_DIR
    tar_path = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/round7_bundle.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        for p in sorted(OUT_DIR.glob("*.jsonl")):
            tar.add(p, arcname=f"data/{p.name}")
        tar.add(ROOT / "colab/train_round7_suite.py", arcname="train_round7_suite.py")
        tar.add(ROOT / "colab/run_round7_colab.py", arcname="run_round7_colab.py")
        exp52_adp = ROOT / "runs/round6_t4/exp52_r6_x86_warm_dsc_ct_grpo/adapter"
        if exp52_adp.exists():
            for fp in sorted(exp52_adp.iterdir()):
                if fp.is_file() and fp.name in ("adapter_config.json", "adapter_model.safetensors"):
                    tar.add(fp, arcname=f"exp52_adapter/{fp.name}")
    mb = tar_path.stat().st_size / (1024 * 1024)
    stats["tarball"] = str(tar_path)
    stats["tarball_mb"] = round(mb, 2)
    (OUT_DIR / "manifest.json").write_text(json.dumps(stats, indent=2))
    print(f"[done] Round 7 bundle ready: {tar_path} ({mb:.2f} MB) | {stats}", flush=True)


if __name__ == "__main__":
    main()
