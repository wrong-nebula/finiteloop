"""CPU-only unit tests for the AutoFA-inspired failure detectors, pi-autoresearch-inspired
atomic experiment harness, and Inkling/caveling-inspired solved-only GRPO & Z3-verified DPO pipeline.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.grpo_shaping import shape_solved_only_grpo_rewards
from autoresearch.run_experiment import (
    compute_mad,
    decide_outcome,
    format_resume_summary,
    parse_metrics_and_timings,
    run_experiment,
)
from eval.failure_detectors import analyze_records, diff_reports, normalized_ppv
from pipeline.build_verified_dpo import extract_verified_dpo_pairs_from_candidates


def test_failure_detectors_blame_attribution_and_checkpoint_diff() -> None:
    """Verify deterministic model vs harness vs oracle attribution, ppv@pi0, and checkpoint diffing."""
    records = [
        # Passing clean
        {"id": "ok_1", "passed_overall": True, "prediction": "91004000 d65f03c0", "baseline_bytes": 8},
        # Passing bloated (>25% larger than baseline -> DPO brevity target)
        {
            "id": "ok_bloat",
            "passed_overall": True,
            "prediction": "aa0003e1 aa0103e2 91004040 d65f03c0",
            "baseline_bytes": 8,
        },
        # Model failure: malformed hex
        {"id": "fail_hex", "passed_overall": False, "prediction": "not-valid-hex", "reason": "malformed_hex"},
        # Model failure: missing ret terminator
        {"id": "fail_ret", "passed_overall": False, "prediction": "91004000", "reason": "jit_crashed"},
        # Model failure: constant immediate off-by-one
        {
            "id": "fail_imm",
            "passed_overall": False,
            "prediction": "91004400 d65f03c0",
            "passed": 0,
            "total": 8,
            "first_failure": {"inputs": [10, 0, 0, 0, 0, 0], "expected": 26, "actual": 27},
        },
        # Harness failure: reloc rejected (must NOT be blamed on model!)
        {"id": "harness_1", "verified": False, "status": "reloc_instruction_modified"},
        # Oracle failure: Z3 timeout (must NOT be blamed on model!)
        {"id": "oracle_1", "verified": False, "z3_status": "z3_timeout"},
    ]

    rep = analyze_records(records, pi0=0.30)
    s = rep["summary"]
    assert s["total_records"] == 7
    assert s["passing_records"] == 2
    assert s["failing_records"] == 5
    assert s["blame_breakdown"] == {
        "model": 3,
        "harness": 1,
        "oracle": 1,
        "unclassified_failure": 0,
    }

    by_id = {d["id"]: d for d in rep["detectors"]}
    assert by_id["malformed_or_non_4b_hex"]["tp_fail_hits"] == 1
    assert by_id["missing_ret_terminator"]["tp_fail_hits"] == 1
    assert by_id["const_imm_or_off_by_one"]["tp_fail_hits"] == 1
    assert by_id["verbose_bloated_passing_code"]["fp_pass_hits"] == 1
    assert by_id["reloc_or_barrier_rejected"]["blame"] == "harness"
    assert by_id["z3_or_cert_timeout"]["blame"] == "oracle"

    # Normalized precision ppv@pi0 should be 1.0 when fp==0 and tp>0
    assert normalized_ppv(2, 0, total_fail=5, total_pass=10, pi0=0.30) == 1.0

    # Checkpoint diff detects improvement when failures drop
    improved = analyze_records(records[:2] + records[5:], pi0=0.30)
    delta = diff_reports(rep, improved)
    assert delta["pass_rate_delta"] > 0.0
    delta_ids = {d["id"]: d["delta_hits"] for d in delta["detector_deltas"]}
    assert delta_ids["malformed_or_non_4b_hex"] == -1
    assert delta_ids["const_imm_or_off_by_one"] == -1


def test_atomic_experiment_harness_checks_mad_and_git_revert(tmp_path: Path) -> None:
    """Verify METRIC/TIMING parsing, formal checks backpressure, MAD noise guard, and ledger survival."""
    # 1. Pure parser checks
    sample_stdout = (
        "TIMING start sft 10.0\n"
        "TIMING end sft 14.5\n"
        "TIMING start grpo 14.5\n"
        "TIMING end grpo 26.5\n"
        "val_score: 0.785000\n"
        "METRIC val_pass_at_1=0.7200\n"
    )
    metrics, timings, longest = parse_metrics_and_timings(sample_stdout)
    assert metrics["val_score"] == 0.785
    assert metrics["val_pass_at_1"] == 0.72
    assert timings == {"sft": 4.5, "grpo": 12.0}
    assert longest == "grpo"

    # 2. MAD noise guard rejects tiny within-noise improvements
    hist = [0.70, 0.72, 0.71, 0.73, 0.71]  # median=0.71, MAD=0.01
    assert round(compute_mad(hist), 4) == 0.01
    st_noise, info_noise = decide_outcome(
        measure_rc=0,
        checks_rc=0,
        primary_value=0.735,
        best_value=0.730,
        higher_is_better=True,
        keep_on_tie=False,
        history_values=hist,
        min_mad_z=2.0,
    )
    assert st_noise == "discard_noise"
    assert info_noise["noise_guarded"] is True

    st_real, _ = decide_outcome(
        measure_rc=0,
        checks_rc=0,
        primary_value=0.760,
        best_value=0.730,
        higher_is_better=True,
        keep_on_tie=False,
        history_values=hist,
        min_mad_z=2.0,
    )
    assert st_real == "keep"

    # 3. End-to-end atomic runner in an isolated temp git repo
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "wrong-nebula"], cwd=str(repo), check=True)
    subprocess.run(
        ["git", "config", "user.email", "263823322+wrong-nebula@users.noreply.github.com"],
        cwd=str(repo),
        check=True,
    )
    target = repo / "param.txt"
    target.write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "param.txt"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

    state_dir = repo / ".auto"
    # Exp 1: baseline passes checks -> keep
    r1 = run_experiment(
        measure_cmd="printf 'TIMING start eval 1.0\\nTIMING end eval 2.25\\nMETRIC val_score=0.80\\n'",
        checks_cmd="true",
        metric_name="val_score",
        hypothesis="baseline",
        state_dir=state_dir,
        workdir=repo,
    )
    assert r1["status"] == "keep"
    assert r1["longest_phase"] == "eval"

    # Exp 2: higher metric BUT formal/CT checks fail -> checks_failed + git revert, ledger kept!
    target.write_text("v2_broken_ct\n", encoding="utf-8")
    r2 = run_experiment(
        measure_cmd="printf 'METRIC val_score=0.95\\n'",
        checks_cmd="false",
        metric_name="val_score",
        hypothesis="leaky fast variant",
        state_dir=state_dir,
        workdir=repo,
        git_revert_on_discard=True,
    )
    assert r2["status"] == "checks_failed"
    assert r2["git_action"] == "reverted"
    assert target.read_text(encoding="utf-8") == "v1\n"

    # Ledger preserves BOTH experiments + resume summary reflects best=0.80
    log_lines = [json.loads(ln) for ln in (state_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(log_lines) == 2
    assert log_lines[1]["status"] == "checks_failed"
    summary = format_resume_summary(state_dir)
    assert "0.8" in summary
    assert "checks_failed" in summary


def test_solved_only_grpo_shaping_and_z3_verified_dpo() -> None:
    """Verify solved-only GRPO shaping invariants and Z3-verified both-correct DPO extraction."""
    # 1. Solved-only GRPO shaping
    rows = [{"arm64_bytes": 12}] * 4
    verdicts = [
        {"reason": "exact_pass", "code_bytes": 8, "reward": 1.40},   # beats baseline (shortest)
        {"reason": "exact_pass", "code_bytes": 16, "reward": 1.10},  # passing but bloated
        {"reason": "wrong_output", "code_bytes": 4, "reward": 0.25}, # short WRONG -> must NOT get brevity bonus!
        {"reason": "malformed_hex", "code_bytes": 0, "reward": -1.0},
    ]
    shaped = shape_solved_only_grpo_rewards(
        verdicts,
        rows,
        group_size=4,
        brevity_weight=0.20,
        beat_baseline_bonus=0.10,
        bloat_penalty_weight=0.08,
    )
    # Failing rollouts are 100% untouched
    assert shaped[2] == 0.25
    assert shaped[3] == -1.0
    # Shortest passing beats baseline and strictly outranks bloated passing
    assert shaped[0] > 1.40
    assert shaped[1] < 1.10
    assert shaped[1] >= 0.95  # Passing ALWAYS strictly dominates every failing rollout
    assert shaped[0] > shaped[1] > shaped[2] > shaped[3]

    # All-failing group: zero shaping applied
    fail_only = shape_solved_only_grpo_rewards(
        [
            {"reason": "wrong_output", "code_bytes": 4, "reward": 0.1},
            {"reason": "wrong_output", "code_bytes": 24, "reward": 0.1},
        ],
        [{"arm64_bytes": 12}] * 2,
        group_size=2,
    )
    assert fail_only == [0.1, 0.1]

    # 2. Z3-verified both-correct DPO extraction:
    # Baseline (12B): mov x1, x0; add x0, x0, x1; ret  -> computes 2*x0
    # Shorter Z3-equiv (8B): add x0, x0, x0; ret       -> computes 2*x0 (MUST BE CHOSEN!)
    # Shorter WRONG (8B): add x0, x0, #1; ret          -> computes x0+1 (MUST BE REJECTED BY Z3!)
    base_words = [0xAA0003E1, 0x8B010000, 0xD65F03C0]
    base_hex = b"".join(w.to_bytes(4, "little") for w in base_words).hex()
    row = {
        "id": "unit_double_x0",
        "symbol": "double_x0",
        "arm64_hex": base_hex,
        "seen_prompt": "Return 2 * x0.",
        "x86_64_spaced": "48 8d 04 3f c3",
        "x86_64_asm": "leaq (%rdi,%rdi), %rax\nretq",
    }
    z3_cache: dict[tuple[bytes, bytes], bool] = {}
    pairs = extract_verified_dpo_pairs_from_candidates(
        task="spec_to_arm64",
        use_paraphrase=False,
        row=row,
        candidate_texts=[
            "8b000000 d65f03c0",  # add x0, x0, x0; ret (8B, Z3-equiv!)
            "91000400 d65f03c0",  # add x0, x0, #1; ret (8B, WRONG!)
        ],
        z3_cache=z3_cache,
        timeout_ms=5000,
        source_tag="unit_test",
    )
    assert len(pairs) == 1
    p = pairs[0]
    assert p["z3_proved_both"] is True
    assert p["reason"] == "strict_shorter_bytes"
    assert p["pair_kind"] == "model_over_clang_o2"
    assert p["chosen"] == "8b000000 d65f03c0"
    assert p["rejected"] == "aa0003e1 8b010000 d65f03c0"
    assert p["bytes_saved"] == 4


def test_verified_dpo_zero_leakage_and_ct_hardening_proof(tmp_path: Path) -> None:
    """Verify held-out split exclusion, group-aware train/val split, and branched-vs-CT Z3 proof."""
    from pipeline.build_verified_dpo import (
        _is_excluded_row,
        _load_exclusion_sets,
        split_dpo_train_val,
    )
    from verifier.mem_lifter import prove_branched_scalar_equiv_z3

    # 1. Held-out split exclusion catches id, arm64_hex, and x86_64_hex matches
    heldout = tmp_path / "test.jsonl"
    heldout.write_text(
        json.dumps({"id": "held_1", "arm64_hex": "aabbccdd", "x86_64_hex": "90c3"}) + "\n",
        encoding="utf-8",
    )
    ex_ids, ex_arm, ex_x86 = _load_exclusion_sets([heldout])
    assert _is_excluded_row({"id": "held_1"}, ex_ids, ex_arm, ex_x86)
    assert _is_excluded_row({"id": "other", "arm64_hex": "AABBCCDD"}, ex_ids, ex_arm, ex_x86)
    assert _is_excluded_row({"id": "other", "x86_64_hex": "90C3"}, ex_ids, ex_arm, ex_x86)
    assert not _is_excluded_row({"id": "train_1", "arm64_hex": "11223344"}, ex_ids, ex_arm, ex_x86)

    # 2. Group-aware split never places the same function id in both train and val
    synthetic_pairs = [
        {"id": f"fn_{i // 2}", "chosen": f"c{i}", "rejected": f"r{i}"} for i in range(40)
    ]
    tr, va = split_dpo_train_val(synthetic_pairs, val_frac=0.25)
    assert tr and va
    assert {p["id"] for p in tr}.isdisjoint({p["id"] for p in va})

    # 3. Branched scalar vs CT `csel` equivalence proof (`touched_mem` fix in mem_lifter.py):
    # CT: cmp x0, #0; csel x0, x1, x2, eq; ret
    ct_words = [0xF100001F, 0x9A820020, 0xD65F03C0]
    # Branched: cbnz x0, +8 (to mov x0, x2); mov x0, x1; ret; mov x0, x2; ret
    br_words = [0xB5000060, 0xAA0103E0, 0xD65F03C0, 0xAA0203E0, 0xD65F03C0]
    ct_raw = b"".join(w.to_bytes(4, "little") for w in ct_words)
    br_raw = b"".join(w.to_bytes(4, "little") for w in br_words)
    res = prove_branched_scalar_equiv_z3(br_raw, ct_raw, timeout_ms=5000)
    assert res.get("proved_equiv") is True

    # Negative: wrong branch target must be DISPROVED (zero false UNSAT)
    bad_br_words = [0xB5000060, 0xAA0203E0, 0xD65F03C0, 0xAA0103E0, 0xD65F03C0]
    bad_br_raw = b"".join(w.to_bytes(4, "little") for w in bad_br_words)
    res_bad = prove_branched_scalar_equiv_z3(bad_br_raw, ct_raw, timeout_ms=5000)
    assert res_bad.get("proved_equiv") is False

    # 4. On-disk verified DPO dataset has 0 overlap with held-out splits & 0 train/val id overlap
    dpo_tr_p = ROOT / "data/verified_brevity_dpo.jsonl"
    dpo_va_p = ROOT / "data/verified_brevity_dpo_val.jsonl"
    if dpo_tr_p.exists() and dpo_va_p.exists():
        tr_rows = [json.loads(ln) for ln in dpo_tr_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        va_rows = [json.loads(ln) for ln in dpo_va_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(tr_rows) >= 200 and len(va_rows) >= 10
        assert {r["id"] for r in tr_rows}.isdisjoint({r["id"] for r in va_rows})
        all_ex_ids, _, _ = _load_exclusion_sets(
            [
                ROOT / "data/colab_bundle/val.jsonl",
                ROOT / "data/colab_bundle/test.jsonl",
                ROOT / "data/colab_bundle/test_dsc.jsonl",
                ROOT / "data/synthetic_seed/val.jsonl",
                ROOT / "data/synthetic_seed/test.jsonl",
            ]
        )
        assert all(r["id"] not in all_ex_ids for r in tr_rows + va_rows)
        assert all(r.get("z3_proved_both") is True for r in tr_rows + va_rows)

