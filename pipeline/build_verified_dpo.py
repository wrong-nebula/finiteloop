#!/usr/bin/env python3
"""Formally Verified Both-Correct Brevity/CT DPO Dataset Builder (`pipeline/build_verified_dpo.py`).

Adapts the `caveling-2-mini` / `Inkling-2-Mini-pi-adapted` verified both-correct
DPO training recipe for `finiteloop`:
  - Every preference pair `(prompt, chosen, rejected)` satisfies BOTH:
      1. `chosen` and `rejected` are functionally exact AND formally proved
         equivalent to the Clang `-O2` reference across all 2^384 inputs via
         Z3 (`verifier.arm64_lifter.prove_arm64_equiv_z3`).
      2. `chosen` strictly dominates `rejected` on at least one objective:
         - Constant-time safety (`ct(chosen) and not ct(rejected)`), OR
         - Shorter ARM64 machine code (`len(chosen) < len(rejected)`), OR
         - Equal length with verified M1 interleaved speedup (`speedup >= 1.03x`).
  - Zero wrong-answer contamination: incorrect candidates are NEVER included
    as `rejected` so DPO optimizes pure code quality/brevity/CT without
    destabilizing correctness or syntax.

Sources supported:
  - `runs/best_of_n_m1/best_of_16_candidates.json.gz` + `best_of_16_{x86,spec,spec_para}.json`
  - `runs/map_elites_archive.json` + `data/map_elites_selfplay.jsonl`
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import prove_arm64_equiv_z3  # noqa: E402

_HEX_WORD_RE = re.compile(r"^[0-9a-fA-F]{8}$")


def parse_u32_words(text: str) -> bytes | None:
    toks = str(text or "").strip().split()
    if not toks or not all(_HEX_WORD_RE.match(t) for t in toks):
        return None
    return b"".join(int(t, 16).to_bytes(4, "little") for t in toks)


def _is_ct_leaf(code: bytes) -> bool:
    """Fast static constant-time check (no branches, no udiv/sdiv, no loads/stores)."""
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
        if op0 in (0x4, 0x6, 0xA, 0xB, 0xC, 0xE):
            return False
        if (w & 0x7FE0FC00) == 0x1AC00800:  # UDIV / SDIV
            return False
    return has_ret


def _bytes_to_u32_words(raw: bytes) -> str:
    return " ".join(f"{int.from_bytes(raw[i : i + 4], 'little'):08x}" for i in range(0, len(raw), 4))


def _format_task_prompt(row: dict[str, Any], task: str, use_paraphrase: bool = False) -> list[dict[str, str]]:
    """Build chat messages matching `autoresearch/prepare_eval.py` without requiring pyarrow/unicorn."""
    sys_msg = (
        "You are an Apple Silicon ARM64 neural compiler. "
        "Emit ONLY space-separated 32-bit little-endian ARM64 instruction words (u32_words) ending in d65f03c0."
    )
    if task == "x86_to_arm64":
        user_msg = (
            "Compile this x86_64 leaf function to optimal Apple Silicon ARM64 u32_words.\n"
            f"x86_64 bytes: {row.get('x86_64_spaced', '')}\n"
            f"x86_64 asm:\n{row.get('x86_64_asm', '')}"
        )
    elif task == "arm64_superopt":
        user_msg = (
            "Superoptimize this Apple Silicon ARM64 leaf function into shorter, faster, constant-time u32_words.\n"
            f"Lifted C:\n{row.get('lifted_c', '')}\n"
            f"Baseline ARM64 u32_words: {row.get('base_u32_words', '')}\n"
            f"Baseline ARM64 asm:\n{row.get('base_asm', '')}"
        )
    else:
        spec = str(row.get("seen_prompt") or "")
        if use_paraphrase:
            paras = json.loads(row.get("paraphrase_prompts_json", "[]") or "[]")
            if paras:
                spec = str(paras[0])
        user_msg = (
            "Compile this specification to optimal Apple Silicon ARM64 u32_words "
            "(ABI: uint64_t fn(x0..x5)).\n"
            f"Spec: {spec}"
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _z3_equiv_cached(
    base_raw: bytes,
    cand_raw: bytes,
    cache: dict[tuple[bytes, bytes], bool],
    timeout_ms: int = 3000,
) -> bool:
    if cand_raw == base_raw:
        return True
    key = (base_raw, cand_raw)
    if key in cache:
        return cache[key]
    try:
        res = prove_arm64_equiv_z3(base_raw, cand_raw, timeout_ms=timeout_ms)
        ok = bool(res.get("proved_equiv"))
    except Exception:
        ok = False
    cache[key] = ok
    return ok


def extract_verified_dpo_pairs_from_candidates(
    *,
    task: str,
    use_paraphrase: bool,
    row: dict[str, Any],
    candidate_texts: list[str],
    z3_cache: dict[tuple[bytes, bytes], bool],
    timeout_ms: int = 3000,
    source_tag: str = "best_of_16",
    speedup_by_hex: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Given one task row + candidate u32_words strings, emit Z3-verified both-correct DPO pairs."""
    base_hex = str(row.get("arm64_hex") or "").strip()
    if not base_hex:
        return []
    try:
        base_raw = bytes.fromhex(base_hex)
    except ValueError:
        return []
    if not base_raw or (len(base_raw) % 4) != 0:
        return []

    # Collect unique raw variants (including Clang -O2 baseline as an anchor!)
    variants: dict[bytes, str] = {base_raw: "clang_o2"}
    for txt in candidate_texts:
        raw = parse_u32_words(txt)
        if raw and (len(raw) % 4) == 0 and raw not in variants:
            variants[raw] = "model"

    if len(variants) < 2:
        return []

    # Verify every non-baseline candidate formally with Z3 over all 2^384 inputs
    proved_variants: list[tuple[bytes, str, bool]] = []
    for raw, origin in variants.items():
        if _z3_equiv_cached(base_raw, raw, z3_cache, timeout_ms=timeout_ms):
            proved_variants.append((raw, origin, _is_ct_leaf(raw)))

    if len(proved_variants) < 2:
        return []

    prompt_msgs = _format_task_prompt(row, task=task, use_paraphrase=use_paraphrase)
    speedups = speedup_by_hex or {}

    # Rank proved variants: CT first, then fewer bytes, then higher measured speedup
    def _rank_key(item: tuple[bytes, str, bool]) -> tuple[int, int, float]:
        raw, _origin, is_ct = item
        sp = float(speedups.get(raw.hex(), 1.0))
        return (0 if is_ct else 1, len(raw), -sp)

    proved_variants.sort(key=_rank_key)
    best_raw, best_origin, best_ct = proved_variants[0]
    best_sp = float(speedups.get(best_raw.hex(), 1.0))

    pairs: list[dict[str, Any]] = []
    for rej_raw, rej_origin, rej_ct in proved_variants[1:]:
        if rej_raw == best_raw:
            continue
        rej_sp = float(speedups.get(rej_raw.hex(), 1.0))
        reason = None
        if best_ct and not rej_ct:
            reason = "ct_hardening"
        elif len(best_raw) < len(rej_raw):
            reason = "strict_shorter_bytes"
        elif len(best_raw) == len(rej_raw) and (best_sp / max(rej_sp, 1e-6)) >= 1.03:
            reason = "same_bytes_faster_m1"
        if reason is None:
            continue

        pairs.append(
            {
                "id": str(row.get("id", "")),
                "symbol": str(row.get("symbol", "")),
                "task": task,
                "use_paraphrase": use_paraphrase,
                "source": source_tag,
                "pair_kind": f"{best_origin}_over_{rej_origin}",
                "reason": reason,
                "chosen_bytes": len(best_raw),
                "rejected_bytes": len(rej_raw),
                "bytes_saved": len(rej_raw) - len(best_raw),
                "chosen_ct": best_ct,
                "rejected_ct": rej_ct,
                "z3_proved_both": True,
                "prompt": prompt_msgs,
                "chosen": _bytes_to_u32_words(best_raw),
                "rejected": _bytes_to_u32_words(rej_raw),
            }
        )
    return pairs


def build_verified_dpo_dataset(
    *,
    best_of_n_dir: Path | None = None,
    map_elites_archive: Path | None = None,
    map_elites_selfplay: Path | None = None,
    superopt_catalog: Path | None = None,
    timeout_ms: int = 3000,
    max_tasks: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build the deduplicated Z3-verified both-correct DPO dataset across all configured sources."""
    z3_cache: dict[tuple[bytes, bytes], bool] = {}
    all_pairs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    stats = {
        "tasks_scanned": 0,
        "z3_checks": 0,
        "z3_proved": 0,
        "pairs_by_reason": {},
        "pairs_by_kind": {},
        "pairs_by_source": {},
    }

    def _add_pairs(new_pairs: list[dict[str, Any]]) -> None:
        for p in new_pairs:
            k = (p["id"], p["task"], p["chosen"], p["rejected"])
            if k in seen_keys:
                continue
            seen_keys.add(k)
            all_pairs.append(p)
            stats["pairs_by_reason"][p["reason"]] = stats["pairs_by_reason"].get(p["reason"], 0) + 1
            stats["pairs_by_kind"][p["pair_kind"]] = stats["pairs_by_kind"].get(p["pair_kind"], 0) + 1
            stats["pairs_by_source"][p["source"]] = stats["pairs_by_source"].get(p["source"], 0) + 1

    # Source 1: Best-of-16 candidate pools + row metadata
    if best_of_n_dir is not None and (best_of_n_dir / "best_of_16_candidates.json.gz").exists():
        with gzip.open(best_of_n_dir / "best_of_16_candidates.json.gz", "rt", encoding="utf-8") as f:
            b16 = json.load(f)
        benchmarks = b16.get("benchmarks", {})
        for bench_name, meta in benchmarks.items():
            res_path = best_of_n_dir / f"{bench_name}.json"
            if not res_path.exists():
                continue
            res_rows = json.loads(res_path.read_text(encoding="utf-8"))
            row_by_id = {r["id"]: r["row"] for r in res_rows if isinstance(r, dict) and isinstance(r.get("row"), dict)}
            passed_ids = {r["id"] for r in res_rows if isinstance(r, dict) and r.get("first_pass_k") is not None}
            task = str(meta.get("task") or ("x86_to_arm64" if "x86" in bench_name else "spec_to_arm64"))
            use_para = bool(meta.get("use_paraphrase", False))
            items = meta.get("items", [])
            if max_tasks is not None:
                items = items[:max_tasks]
            for it in items:
                item_id = it.get("id", "")
                if item_id not in passed_ids:
                    continue
                row = row_by_id.get(item_id)
                if not row:
                    continue
                stats["tasks_scanned"] += 1
                pairs = extract_verified_dpo_pairs_from_candidates(
                    task=task,
                    use_paraphrase=use_para,
                    row=row,
                    candidate_texts=list(it.get("candidates", [])),
                    z3_cache=z3_cache,
                    timeout_ms=timeout_ms,
                    source_tag=bench_name,
                )
                _add_pairs(pairs)

    # Source 2: MAP-Elites archive (interleaved M1 speedups + byte wins over Clang -O2)
    if map_elites_archive is not None and map_elites_archive.exists():
        me = json.loads(map_elites_archive.read_text(encoding="utf-8"))
        elites = me.get("elites_by_id", {})
        sp_by_id: dict[str, dict[str, Any]] = {}
        if map_elites_selfplay is not None and map_elites_selfplay.exists():
            for ln in map_elites_selfplay.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    sp_by_id[str(r.get("id", ""))] = r

        # Build baseline map from best_of_16_x86 if available
        row_lookup: dict[str, dict[str, Any]] = {}
        if best_of_n_dir is not None and (best_of_n_dir / "best_of_16_x86.json").exists():
            for r in json.loads((best_of_n_dir / "best_of_16_x86.json").read_text(encoding="utf-8")):
                if isinstance(r, dict) and isinstance(r.get("row"), dict):
                    row_lookup[str(r["id"])] = r["row"]

        for eid, elite in elites.items():
            if elite.get("same_as_clang"):
                continue
            row = row_lookup.get(eid)
            if not row:
                continue
            cand_hex = str(elite.get("cand_hex") or "")
            cand_words = str(elite.get("cand_u32_words") or "")
            if not cand_words:
                continue
            ib = elite.get("interleaved_bench") or {}
            speedup = float(ib.get("speedup_x", 1.0) or 1.0)
            stats["tasks_scanned"] += 1
            pairs = extract_verified_dpo_pairs_from_candidates(
                task="x86_to_arm64",
                use_paraphrase=False,
                row=row,
                candidate_texts=[cand_words],
                z3_cache=z3_cache,
                timeout_ms=timeout_ms,
                source_tag="map_elites_archive",
                speedup_by_hex={cand_hex: speedup} if cand_hex else None,
            )
            _add_pairs(pairs)

    # Source 3: Z3-proved Apple Clang / macOS scalar superopt catalog (live re-proved!)
    if superopt_catalog is not None and superopt_catalog.exists():
        cat = json.loads(superopt_catalog.read_text(encoding="utf-8"))
        wins = cat.get("wins", cat) if isinstance(cat, dict) else cat
        for w in wins:
            if not isinstance(w, dict):
                continue
            base_words = str(w.get("base_u32_words") or "").strip()
            cand_words = str(w.get("cand_u32_words") or "").strip()
            base_raw = parse_u32_words(base_words)
            if not base_raw or not cand_words:
                continue
            row_cat = {
                "id": str(w.get("id") or ""),
                "symbol": str(w.get("symbol") or ""),
                "arm64_hex": base_raw.hex(),
                "base_u32_words": base_words,
                "base_asm": str(w.get("base_asm") or ""),
                "lifted_c": str(w.get("lifted_c") or ""),
            }
            stats["tasks_scanned"] += 1
            pairs = extract_verified_dpo_pairs_from_candidates(
                task="arm64_superopt",
                use_paraphrase=False,
                row=row_cat,
                candidate_texts=[cand_words],
                z3_cache=z3_cache,
                timeout_ms=timeout_ms,
                source_tag="apple_clang_superopt_wins",
            )
            _add_pairs(pairs)

    stats["z3_checks"] = len(z3_cache)
    stats["z3_proved"] = sum(1 for ok in z3_cache.values() if ok)
    stats["total_pairs"] = len(all_pairs)
    return all_pairs, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Z3-verified both-correct DPO preference dataset.")
    ap.add_argument("--best-of-n-dir", type=Path, default=ROOT / "runs/best_of_n_m1")
    ap.add_argument("--map-elites-archive", type=Path, default=ROOT / "runs/map_elites_archive.json")
    ap.add_argument("--map-elites-selfplay", type=Path, default=ROOT / "data/map_elites_selfplay.jsonl")
    ap.add_argument(
        "--superopt-catalog",
        type=Path,
        default=ROOT / "runs/superopt_catalog/apple_clang_superopt_wins.json",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "data/verified_brevity_dpo.jsonl")
    ap.add_argument("--timeout-ms", type=int, default=3000)
    ap.add_argument("--max-tasks", type=int, default=None, help="Optional cap per benchmark for fast dry-runs")
    ap.add_argument("--json", action="store_true", help="Emit summary JSON to stdout")
    args = ap.parse_args()

    pairs, stats = build_verified_dpo_dataset(
        best_of_n_dir=args.best_of_n_dir,
        map_elites_archive=args.map_elites_archive,
        map_elites_selfplay=args.map_elites_selfplay,
        superopt_catalog=args.superopt_catalog,
        timeout_ms=args.timeout_ms,
        max_tasks=args.max_tasks,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    summary = {"out_path": str(args.out), **stats}
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[verified-dpo] wrote {stats['total_pairs']} Z3-verified both-correct pairs "
            f"(z3_proved={stats['z3_proved']}/{stats['z3_checks']}, reasons={stats['pairs_by_reason']}, "
            f"kinds={stats['pairs_by_kind']}) -> {args.out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
