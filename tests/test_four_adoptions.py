"""Comprehensive pytest suite for the 4 external-research adoptions in `finiteloop`:
  1. `eval/spec_eval_router.py` (SpecEval conformal early stopping, IRT shards, UCB1, upfront router)
  2. `anc_opt/spill_elim.py` (Percepta-inspired Z3 MILP slot-reuse zero-spill register allocation)
  3. `anc_opt/lower_bounds.py` + `eval/ozaki_crt_arm64_verify.py` (2609.37693 lower bounds + Ozaki-II CRT)
  4. `verifier/lockstep_check.py` + `verifier/trace_receipt.py` (AbdelStark multi-engine lockstep + Merkle receipts)
"""

from __future__ import annotations

import copy
import math
import random
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.lower_bounds import compute_scalar_leaf_lower_bound
from anc_opt.spill_elim import eliminate_spills_verified
from eval.ozaki_crt_arm64_verify import (
    select_optimal_crt_moduli,
    verify_barrett_mod251_arm64,
    verify_crt_dot_product_z3,
)
from eval.spec_eval_router import (
    AdaptiveShardSplitter,
    MahalanobisConformalGate,
    UCB1ProposerScheduler,
    route_optimization_backbone,
)
from mlx_compiler.arm64_asm_encoder import encode_arm64_asm
from verifier.lockstep_check import check_arm64_execution_lockstep, check_inference_logits_lockstep
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3
from verifier.trace_receipt import build_trace_receipt, verify_trace_receipt


# ---------------------------------------------------------------------------
# 1. SpecEval + UCB1 + Upfront Router
# ---------------------------------------------------------------------------

def test_spec_eval_conformal_gate_saves_compute_and_never_misses_rank1() -> None:
    rng = random.Random(123)
    n_items = 64
    n_cands = 120

    # Generate realistic correlated per-item scores + 1 true rank-1 winner
    item_diff = [rng.uniform(-0.2, 0.2) for _ in range(n_items)]
    cand_scores: list[list[float]] = []
    for c in range(n_cands):
        base = 0.92 if c == 77 else rng.uniform(0.30, 0.78)
        row = [max(0.0, min(1.0, base + item_diff[j] + rng.gauss(0.0, 0.05))) for j in range(n_items)]
        cand_scores.append(row)

    # Fit IRT shard order on first 10 warmup candidates
    splitter = AdaptiveShardSplitter(n_items, shard_sizes=(8, 16))
    order = splitter.fit_from_score_matrix(cand_scores[:10])
    shards = splitter.shards()
    assert sorted(idx for sh in shards for idx in sh) == list(range(n_items))
    assert len(order) == n_items

    gate = MahalanobisConformalGate(alpha=0.05, min_history=10, audit_rate=0.10, seed=7)
    leader = 0.0
    total_item_evals = 0
    best_found_idx = -1
    for idx, row in enumerate(cand_scores):
        s0 = [row[i] for i in shards[0]]
        total_item_evals += len(s0)
        dec = gate.decide(s0, threshold=leader)
        if dec.should_prune:
            continue
        full = sum(row) / n_items
        total_item_evals += n_items - len(s0)
        iw = (1.0 / gate.audit_rate) if dec.audited else 1.0
        gate.observe_full(s0, full, importance_weight=iw)
        if full > leader:
            leader = full
            best_found_idx = idx

    full_cost = n_cands * n_items
    speedup = full_cost / total_item_evals
    assert best_found_idx == 77, "Rank-1 winner must NEVER be pruned"
    assert speedup >= 2.0, f"Expected >=2.0x eval speedup, got {speedup:.2f}x"
    assert gate.pruned_count >= 50

    # Unusual high-leverage OOD candidate gets higher Mahalanobis leverage than in-distribution
    d_in = gate.decide([0.55] * 8, threshold=0.90)
    d_ood = gate.decide([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], threshold=0.90)
    assert d_ood.leverage > d_in.leverage


def test_ucb1_and_upfront_router() -> None:
    sched = UCB1ProposerScheduler(["weak", "strong", "mid"])
    rng = random.Random(0)
    probs = {"weak": 0.05, "mid": 0.25, "strong": 0.80}
    for _ in range(90):
        arm = sched.select()
        rew = 1.0 if rng.random() < probs[arm] else 0.0
        sched.update(arm, rew, cost_s=0.01)
    assert sched.stats["strong"].pulls > sched.stats["weak"].pulls * 3

    r_gpu = route_optimization_backbone(
        has_fast_diagnostic=True, est_probe_cost_s=1.0, est_full_eval_cost_s=10.0,
        max_llm_calls=200, wall_budget_s=1800.0, pays_compile_or_gpu_overhead=True,
    )
    assert r_gpu.backbone == "evolutionary"

    r_ded = route_optimization_backbone(
        has_fast_diagnostic=True, est_probe_cost_s=0.5, est_full_eval_cost_s=20.0,
        max_llm_calls=200, wall_budget_s=3600.0, pays_compile_or_gpu_overhead=False,
    )
    assert r_ded.backbone == "deductive"


# ---------------------------------------------------------------------------
# 2. MILP / Z3 Zero-Spill Register Allocation
# ---------------------------------------------------------------------------

def test_milp_zero_spill_eliminates_spills_and_frame_with_bitwuzla_proof() -> None:
    # Function with 3 stack spill slots where slot +0 and +16 do NOT overlap (can reuse 1 scratch reg!)
    # while slot +8 overlaps slot +0 (needs a 2nd scratch reg!)
    spilled_asm = """
    sub sp, sp, #32
    ldr x8, [x0]
    add x8, x8, #7
    str x8, [sp]
    ldr x9, [x1]
    eor x9, x9, #0xff
    str x9, [sp, #8]
    ldr x10, [sp]
    add x10, x10, #1
    str x10, [sp, #16]
    ldr x11, [sp, #8]
    ldr x12, [sp, #16]
    add x11, x11, x12
    str x11, [x1]
    add sp, sp, #32
    mov x0, #0
    ret
    """
    raw = encode_arm64_asm(spilled_asm, require_ret=True).raw
    res = eliminate_spills_verified(
        raw,
        in_rw=False,
        alias_mode="same_or_disjoint",
        strict_cert=bool(shutil.which("bitwuzla")),
        timeout_ms=8000,
    )
    assert res["optimized"] is True, res
    assert res["spills_promoted"] == 3
    assert res["frame_elided"] is True
    assert res["bytes_saved"] >= 8
    # MILP slot-reuse packing: 3 spill slots packed into <= 2 distinct scratch registers!
    assert len(set(res["slot_allocation"].values())) <= 2
    if shutil.which("bitwuzla"):
        assert res["bitwuzla_ok"] is True

    # Conservatively reject escaping stack pointer
    esc_raw = encode_arm64_asm("sub sp, sp, #16\nadd x8, sp, #0\nstr x0, [x8]\nadd sp, sp, #16\nret", require_ret=True).raw
    esc_res = eliminate_spills_verified(esc_raw)
    assert esc_res["optimized"] is False


# ---------------------------------------------------------------------------
# 3. Combinatorial Lower Bounds + Ozaki-II CRT Modulus Selector & Barrett CT
# ---------------------------------------------------------------------------

def test_combinatorial_lower_bounds_and_ozaki_crt() -> None:
    opt_add = encode_arm64_asm("add x0, x0, x1\nret", require_ret=True).raw
    lb_opt = compute_scalar_leaf_lower_bound(opt_add)
    assert lb_opt.min_insns_lb == 2
    assert lb_opt.is_provably_optimal is True
    assert lb_opt.live_inputs == (0, 1)

    redundant_id = encode_arm64_asm("add x8, x0, #0\nmov x0, x8\nret", require_ret=True).raw
    lb_red = compute_scalar_leaf_lower_bound(redundant_id)
    assert lb_red.min_insns_lb == 1
    assert lb_red.is_provably_optimal is False

    # Ozaki-II CRT plan matches information-theoretic lower bound for FP32 K=1024
    plan = select_optimal_crt_moduli(target_bits=24, inner_dim_k=1024, max_modulus=256)
    assert plan["matches_lower_bound"] is True
    mods = plan["moduli"]
    for i in range(len(mods)):
        for j in range(i + 1, len(mods)):
            assert math.gcd(mods[i], mods[j]) == 1

    # Exact Garner CRT reconstruction proved in QF_LIA over (256, 255, 253)
    crt = verify_crt_dot_product_z3(moduli=(256, 255, 253))
    assert crt["proved_equiv"] is True

    # Branchless ARM64 Barrett mod-251 step is formally proved bit-exact (Z3 + Bitwuzla) AND 2-safety CT
    bar = verify_barrett_mod251_arm64(strict_cert=bool(shutil.which("bitwuzla")))
    assert bar["proved_exact_mod251"] is True
    if shutil.which("bitwuzla"):
        assert bar["bitwuzla_strict_cert_ok"] is True
    assert bar["ct_proved"] is True


# ---------------------------------------------------------------------------
# 4. Multi-Engine Lockstep Drift Checker + Tamper-Evident Merkle Trace Receipt
# ---------------------------------------------------------------------------

def test_four_engine_arm64_lockstep_and_inference_drift_gate() -> None:
    fn_raw = encode_arm64_asm(
        "eor x8, x0, x1\nadd x9, x8, x2\ncmp x0, x1\ncsel x0, x9, x8, hi\nret",
        require_ret=True,
    ).raw
    vecs = [
        [0, 0, 0],
        [5, 3, 11],
        [3, 5, 11],
        [0xFFFFFFFFFFFFFFFF, 1, 0x12345678],
    ]
    ls = check_arm64_execution_lockstep(fn_raw, vecs)
    assert ls["ok"] is True
    assert ls["checked"] == 4
    assert len(ls["engines"]) == 4

    # Inference lockstep passes close engines and catches argmax drift
    ok_inf = check_inference_logits_lockstep(
        lambda p: [1.0, 5.0, -2.0],
        lambda p: [1.02, 4.98, -1.99],
        ["p1", "p2"],
    )
    assert ok_inf["ok"] is True

    bad_inf = check_inference_logits_lockstep(
        lambda p: [1.0, 5.0, -2.0],
        lambda p: [5.1, 4.9, -2.0],
        ["p1"],
    )
    assert bad_inf["ok"] is False
    assert bad_inf["drift"]["argmax_a"] == 1 and bad_inf["drift"]["argmax_b"] == 0


def test_merkle_trace_receipt_verification_and_tamper_detection() -> None:
    fake_recheck = {
        "object_format": "macho",
        "orig_sha256": "a" * 64,
        "opt_sha256": "b" * 64,
        "verdict": "VERIFIED_EQUIV",
        "verified": True,
        "recheck_sha256": "c" * 64,
        "summary": {"total_symbols": 2, "modified_symbols": 1, "verified_modified_symbols": 1},
        "modified_symbols": [
            {
                "symbol": "_demo",
                "abi": "mem64",
                "verified": True,
                "orig_bytes": 48,
                "opt_bytes": 32,
                "z3_status": "proved_mem64_symbolic_base_equiv(same_or_disjoint)",
                "ct_static": True,
                "smt2_cert": {"ok": True, "status": "dual_solver_unsat_confirmed", "smt2_sha256": "d" * 64},
            }
        ],
    }
    receipt = build_trace_receipt(fake_recheck, kat_output="ALL_KATS_PASSED", lockstep_summary={"ok": True, "checked": 4})
    ok, errs = verify_trace_receipt(receipt)
    assert ok is True and errs == []

    # Tampering ANY field breaks chain & Merkle root
    tampered = copy.deepcopy(receipt)
    tampered["events"][1]["payload"]["ct_static"] = False
    ok2, errs2 = verify_trace_receipt(tampered)
    assert ok2 is False
    assert any("tampered_event_hash" in e for e in errs2)
