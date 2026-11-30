"""Test-Time Compute (`Best-of-N`) Benchmark on Local Apple Silicon M1 (MLX GPU + Native M1 JIT).

Runs adaptive parallel sampling (`pass@1` greedy -> `pass@4` -> `pass@8` -> `pass@16`) natively on
your Apple Silicon M1 using 8-bit MLX with in-memory fused LoRA adapters (`exp41_x86_to_arm64` and
`exp20_spec_to_arm64`):
  - Wave 1 (k=1): Batched greedy decode across all held-out test functions.
  - Wave 2 (k=2..N): Parallel diverse temperature sampling (`T=0.75, top_p=0.95`) for every
    function not yet solved (plus ALL real Apple Universal Mach-O functions to hunt for compact/faster
    discoveries!).
  - Every passing non-identical ARM64 binary is benchmarked via paired alternating anti-noise M1
    interleaved timing (`eval/m1_interleaved_qd.py`), archived into `runs/map_elites_archive.json`,
    and exported to `data/map_elites_selfplay.jsonl` for Expert Iteration / STaR self-play!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx_lm
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoresearch.prepare_eval import decode_candidate_bytes, format_prompt, load_split
from eval.m1_interleaved_qd import interleaved_benchmark, size_bucket
from mlx_compiler.anc_cli import load_fused_mlx_compiler
from verifier.client import ARM64VerifierPool


def run_best_of_n_task(
    task: str,
    n_max: int = 8,
    macho_n_max: int = 16,
    use_paraphrase: bool = False,
    adapter_key: str | None = None,
    batch_size: int = 4,
    max_tokens: int = 64,
    temperature: float = 0.85,
    superopt_macho: bool = True,
    yield_sec: float = 0.05,
) -> dict[str, Any]:
    import os
    import mlx.core as mx

    # Stay polite to macOS CoreAudio / WindowServer: low CPU priority, small Metal batches, capped cache
    try:
        os.nice(10)
    except OSError:
        pass
    rows = load_split(ROOT / "data" / "colab_bundle", "test", task)
    model, tok = load_fused_mlx_compiler(adapter_key or task, quiet=True)
    prompt_ids_list = [
        tok.encode(
            tok.apply_chat_template(
                format_prompt(r, task=task, target_format="u32_words", use_paraphrase=use_paraphrase),
                tokenize=False,
                add_generation_prompt=True,
            )
        )
        for r in rows
    ]

    # Store list of up to `n_max` generated strings per row index
    all_gens: list[list[str]] = [[] for _ in rows]
    pool = ARM64VerifierPool(num_workers=2)

    def _gentle_yield() -> None:
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        if yield_sec > 0:
            time.sleep(yield_sec)

    t_start = time.perf_counter()

    # ---------------- WAVE 1: GREEDY (k=1) ----------------
    print(f"\n[{task}{':para' if use_paraphrase else ''}] Wave 1 (k=1 greedy) across {len(rows)} held-out functions...", flush=True)
    greedy_sampler = make_sampler(temp=0.0)
    for start in range(0, len(rows), batch_size):
        chunk = prompt_ids_list[start : start + batch_size]
        resp = mlx_lm.batch_generate(model, tok, chunk, max_tokens=max_tokens, sampler=greedy_sampler)
        for j, txt in enumerate(resp.texts):
            all_gens[start + j].append(txt.strip())
        _gentle_yield()

    # Verify Wave 1 natively on M1
    first_pass_k: list[int | None] = [None] * len(rows)
    best_verified_raw: list[bytes | None] = [None] * len(rows)
    best_verified_txt: list[str | None] = [None] * len(rows)

    def verify_new_candidates(indices_and_k: list[tuple[int, int, str]]) -> int:
        batch_req = []
        meta = []
        for idx, k_num, txt in indices_and_k:
            raw = decode_candidate_bytes(txt, "u32_words")
            if not raw:
                continue
            r = rows[idx]
            batch_req.append({
                "code_hex": raw.hex(),
                "inputs": json.loads(r["test_inputs_json"]),
                "expected": [int(x) for x in json.loads(r["test_outputs_json"])],
                "bench_iters": 0,
            })
            meta.append((idx, k_num, raw, txt))
        if not batch_req:
            return 0
        results = pool.verify_batch(batch_req)
        newly_solved = 0
        for (idx, k_num, raw, txt), res in zip(meta, results):
            if res["ok"] and res["passed"] == res["total"]:
                if first_pass_k[idx] is None:
                    first_pass_k[idx] = k_num
                    newly_solved += 1
                prev = best_verified_raw[idx]
                if prev is None or len(raw) < len(prev):
                    best_verified_raw[idx] = raw
                    best_verified_txt[idx] = txt
        return newly_solved

    verify_new_candidates([(i, 1, all_gens[i][0]) for i in range(len(rows))])
    p1 = sum(1 for x in first_pass_k if x is not None and x <= 1)
    p1_macho = sum(
        1 for i, x in enumerate(first_pass_k)
        if x is not None and x <= 1 and rows[i]["source_kind"] == "apple_universal_macho"
    )
    n_macho = sum(1 for r in rows if r["source_kind"] == "apple_universal_macho")
    print(f"  -> pass@1: {p1}/{len(rows)} ({100*p1/len(rows):.2f}%) | Mach-O: {p1_macho}/{n_macho} ({100*p1_macho/max(1,n_macho):.2f}%) [{time.perf_counter()-t_start:.1f}s]", flush=True)

    # ---------------- ADAPTIVE SAMPLING WAVES (k=2..n_max, plus macho_n_max for real Mach-O) ----------------
    samp = make_sampler(temp=temperature, top_p=0.95)
    waves = [w for w in (4, 8, 16) if w <= n_max]
    prev_k = 1
    for target_k in waves:
        samples_per_fn = target_k - prev_k
        active_indices = [
            i for i in range(len(rows))
            if first_pass_k[i] is None or (superopt_macho and rows[i]["source_kind"] == "apple_universal_macho")
        ]
        if not active_indices:
            break
        print(
            f"[{task}{':para' if use_paraphrase else ''}] Wave k={prev_k+1}..{target_k}: "
            f"sampling {samples_per_fn}x for {len(active_indices)} functions ({len(active_indices)*samples_per_fn} rollouts)...",
            flush=True,
        )
        flat_jobs: list[tuple[int, int]] = []
        flat_prompts: list[list[int]] = []
        for idx in active_indices:
            for offset in range(samples_per_fn):
                flat_jobs.append((idx, prev_k + 1 + offset))
                flat_prompts.append(prompt_ids_list[idx])

        new_cands: list[tuple[int, int, str]] = []
        for start in range(0, len(flat_prompts), batch_size):
            chunk_p = flat_prompts[start : start + batch_size]
            chunk_j = flat_jobs[start : start + batch_size]
            resp = mlx_lm.batch_generate(model, tok, chunk_p, max_tokens=max_tokens, sampler=samp)
            for (idx, k_num), txt in zip(chunk_j, resp.texts):
                t_clean = txt.strip()
                all_gens[idx].append(t_clean)
                new_cands.append((idx, k_num, t_clean))
            _gentle_yield()

        verify_new_candidates(new_cands)
        pk = sum(1 for x in first_pass_k if x is not None and x <= target_k)
        pk_macho = sum(
            1 for i, x in enumerate(first_pass_k)
            if x is not None and x <= target_k and rows[i]["source_kind"] == "apple_universal_macho"
        )
        print(
            f"  -> pass@{target_k}: {pk}/{len(rows)} ({100*pk/len(rows):.2f}%) | "
            f"Mach-O: {pk_macho}/{n_macho} ({100*pk_macho/max(1,n_macho):.2f}%) [{time.perf_counter()-t_start:.1f}s]",
            flush=True,
        )
        prev_k = target_k

    # Bonus Mach-O-only wave up to macho_n_max (e.g. pass@16 on real Apple Universal binaries)
    macho_waves = list(waves)
    if macho_n_max > prev_k:
        samples_per_fn = macho_n_max - prev_k
        active_indices = [
            i for i in range(len(rows))
            if rows[i]["source_kind"] == "apple_universal_macho" and (first_pass_k[i] is None or superopt_macho)
        ]
        if active_indices:
            print(
                f"[{task}{':para' if use_paraphrase else ''}] Mach-O Bonus Wave k={prev_k+1}..{macho_n_max}: "
                f"sampling {samples_per_fn}x for {len(active_indices)} Mach-O functions ({len(active_indices)*samples_per_fn} rollouts)...",
                flush=True,
            )
            flat_jobs = []
            flat_prompts = []
            for idx in active_indices:
                for offset in range(samples_per_fn):
                    flat_jobs.append((idx, prev_k + 1 + offset))
                    flat_prompts.append(prompt_ids_list[idx])
            new_cands = []
            for start in range(0, len(flat_prompts), batch_size):
                chunk_p = flat_prompts[start : start + batch_size]
                chunk_j = flat_jobs[start : start + batch_size]
                resp = mlx_lm.batch_generate(model, tok, chunk_p, max_tokens=max_tokens, sampler=samp)
                for (idx, k_num), txt in zip(chunk_j, resp.texts):
                    t_clean = txt.strip()
                    all_gens[idx].append(t_clean)
                    new_cands.append((idx, k_num, t_clean))
            verify_new_candidates(new_cands)
            pk_macho = sum(
                1 for i, x in enumerate(first_pass_k)
                if x is not None and x <= macho_n_max and rows[i]["source_kind"] == "apple_universal_macho"
            )
            print(
                f"  -> Mach-O pass@{macho_n_max}: {pk_macho}/{n_macho} ({100*pk_macho/max(1,n_macho):.2f}%) [{time.perf_counter()-t_start:.1f}s]",
                flush=True,
            )
            macho_waves.append(macho_n_max)

    pool.close()

    # Build summary & winning prediction list (for MAP-Elites archive ingestion)
    pass_curve = {}
    for k in [1] + waves:
        pk = sum(1 for x in first_pass_k if x is not None and x <= k)
        pass_curve[f"pass@{k}"] = {"count": pk, "total": len(rows), "rate": round(pk / len(rows), 4)}
    macho_curve = {}
    for k in [1] + macho_waves:
        pm = sum(
            1 for i, x in enumerate(first_pass_k)
            if x is not None and x <= k and rows[i]["source_kind"] == "apple_universal_macho"
        )
        macho_curve[f"pass@{k}"] = {"count": pm, "total": n_macho, "rate": round(pm / max(1, n_macho), 4)}

    best_preds = []
    for i, r in enumerate(rows):
        pred_txt = best_verified_txt[i] if best_verified_txt[i] is not None else (all_gens[i][0] if all_gens[i] else "")
        best_preds.append({"id": r["id"], "prediction": pred_txt, "first_pass_k": first_pass_k[i], "row": r})

    return {
        "task": task,
        "use_paraphrase": use_paraphrase,
        "n_max": n_max,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "pass_curve": pass_curve,
        "macho_curve": macho_curve,
        "predictions": best_preds,
    }


def export_selfplay_jsonl(archive_path: Path, out_jsonl: Path) -> int:
    """Export MAP-Elites verified discoveries (non-identical or newly solved) for STaR / Expert Iteration."""
    archive = json.loads(archive_path.read_text())
    all_rows = {
        r["id"]: r
        for r in (json.loads(ln) for ln in (ROOT / "data/colab_bundle/all.jsonl").read_text().splitlines() if ln.strip())
    }
    count = 0
    with out_jsonl.open("w") as f:
        for fid, elite in sorted(archive["elites_by_id"].items()):
            row = all_rows.get(fid)
            if not row:
                continue
            rec = {
                "id": fid,
                "symbol": elite["symbol"],
                "source_kind": elite["source_kind"],
                "niche": elite["niche"],
                "discovered_by": elite["discovered_by"],
                "arm64_hex": elite["cand_hex"],
                "arm64_u32_words": elite["cand_u32_words"],
                "arm64_bytes": elite["cand_bytes"],
                "clang_bytes": elite["clang_bytes"],
                "same_as_clang": elite["same_as_clang"],
                "x86_64_spaced": row["x86_64_spaced"],
                "x86_64_asm": row["x86_64_asm"],
                "seen_prompt": row.get("seen_prompt", ""),
            }
            f.write(json.dumps(rec) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-max", type=int, default=8)
    parser.add_argument("--macho-n-max", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--tasks", nargs="+", default=["x86_to_arm64", "spec_to_arm64", "spec_paraphrase"])
    args = parser.parse_args()

    out_dir = ROOT / "runs" / "best_of_n_m1"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    pred_files_for_qd: list[tuple[str, Path, str]] = []

    for t in args.tasks:
        if t == "spec_paraphrase":
            res = run_best_of_n_task(
                "spec_to_arm64",
                n_max=args.n_max,
                macho_n_max=args.macho_n_max,
                use_paraphrase=True,
                adapter_key="spec_para_to_arm64",
                batch_size=args.batch_size,
                temperature=args.temperature,
            )
            tag = f"mlx_best_of_{args.n_max}_spec_para"
        else:
            res = run_best_of_n_task(
                t,
                n_max=args.n_max,
                macho_n_max=args.macho_n_max,
                use_paraphrase=False,
                batch_size=args.batch_size,
                temperature=args.temperature,
            )
            tag = f"mlx_best_of_{args.n_max}_{'x86' if t == 'x86_to_arm64' else 'spec'}"

        pfile = out_dir / f"{tag}.json"
        pfile.write_text(json.dumps(res["predictions"]))
        pred_files_for_qd.append((tag, pfile, "u32_words"))
        summary[tag] = {
            "elapsed_sec": res["elapsed_sec"],
            "pass_curve": res["pass_curve"],
            "macho_curve": res["macho_curve"],
        }
        (out_dir / "best_of_n_summary.json").write_text(json.dumps(summary, indent=2))

    # Ingest all Best-of-N M1 discoveries into our interleaved anti-noise MAP-Elites archive!
    from eval.m1_interleaved_qd import update_archive

    archive_path = ROOT / "runs" / "map_elites_archive.json"
    archive = update_archive(archive_path, pred_files_for_qd, interleave_rounds=9, bench_iters=1500)
    sp_path = ROOT / "data" / "map_elites_selfplay.jsonl"
    n_sp = export_selfplay_jsonl(archive_path, sp_path)

    print("\n================ TEST-TIME COMPUTE ON APPLE SILICON M1 SUMMARY ================")
    for tag, st in summary.items():
        pc = " | ".join(f"{k}={v['count']}/{v['total']} ({100*v['rate']:.1f}%)" for k, v in st["pass_curve"].items())
        mc = " | ".join(f"{k}={v['count']}/{v['total']}" for k, v in st["macho_curve"].items())
        print(f"  {tag:26s} [{st['elapsed_sec']:5.1f}s] ALL: {pc}")
        print(f"  {'':26s}          MACHO: {mc}")
    print(f"  MAP-ELITES ARCHIVE TOTAL: {len(archive['elites_by_id'])} UNIQUE HELD-OUT ELITES -> exported {n_sp} to {sp_path}")


if __name__ == "__main__":
    main()
