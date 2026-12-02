"""Multi-Engine Lockstep Semantic-Drift Verifier (`verifier/lockstep_check.py`).

Inspired by `AbdelStark/llm-provable-computer`'s multi-engine lockstep execution:
  1. `check_arm64_execution_lockstep`: Executes identical ARM64 machine-code inputs across
     4 independent semantic engines (`M1DiffOracle` native Apple Silicon `MAP_JIT` vs
     `arm64_lifter` vs `mem_lifter` vs `region_lifter`) and halts on the first bit-level
     semantic divergence.
  2. `check_inference_logits_lockstep`: Compares any two neural inference engines (e.g.
     local Apple Silicon MLX `8-bit` vs ONNX-WebGPU `q4f16` vs CPU reference) step-by-step
     for greedy argmax agreement, max absolute logit drift, and symmetric KL divergence.

Strictly TCB-isolated: imports ONLY stdlib, `z3`, and `verifier.*`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import z3  # type: ignore

from verifier.arm64_lifter import _eval_z3_sequence, decode_arm64_sequence
from verifier.diff_oracle import M1DiffOracle
from verifier.mem_lifter import BUF_SIZE, _bv, _eval_mem64_paths, disassemble_with_addrs
from verifier.region_lifter import _RegionState, _exec_region


def _z3_concrete_u64(expr: Any) -> int:
    s = z3.simplify(expr)
    if z3.is_bv_value(s):
        return int(s.as_long()) & 0xFFFFFFFFFFFFFFFF
    sol = z3.Solver()
    sol.set("timeout", 1000)
    assert sol.check() == z3.sat
    return int(sol.model().evaluate(expr, model_completion=True).as_long()) & 0xFFFFFFFFFFFFFFFF


def check_arm64_execution_lockstep(
    raw: bytes,
    test_vectors: Sequence[Sequence[int]],
    *,
    oracle: M1DiffOracle | None = None,
) -> dict[str, Any]:
    """Run 4 independent ARM64 engines in lockstep (`M1_JIT`, `arm64_lifter`, `mem_lifter`, `region_lifter`)."""
    jit = oracle or M1DiffOracle()
    dis = disassemble_with_addrs(raw)
    body_dis = dis[:-1] if (dis and dis[-1][1].strip().lower() == "ret") else dis
    dummy_buf = [_bv(0, 8)] * BUF_SIZE

    checked = 0
    for idx, vec in enumerate(test_vectors):
        x6 = [int(v) & 0xFFFFFFFFFFFFFFFF for v in list(vec)[:6]]
        while len(x6) < 6:
            x6.append(0)
        x_bvs = [_bv(v, 64) for v in x6]

        # Engine 1: Native Apple Silicon M1 MAP_JIT
        jit_st = jit.execute(raw, x=x6 + [0] * 10)
        if not jit_st.ok:
            return {
                "ok": False,
                "checked": checked,
                "divergence": {"vector_idx": idx, "inputs": x6, "engine": "m1_jit", "error": jit_st.error},
            }
        v_jit = jit_st.x[0] & 0xFFFFFFFFFFFFFFFF

        # Engine 2: Z3 scalar `arm64_lifter`
        ops = decode_arm64_sequence(raw)
        if ops is None:
            return {"ok": False, "checked": checked, "divergence": {"vector_idx": idx, "engine": "arm64_lifter", "error": "decode_failed"}}
        v_arm = _z3_concrete_u64(_eval_z3_sequence(ops, x_bvs, uninit_tag=f"ls_a_{idx}"))

        # Engine 3: Z3 `mem_lifter`
        m_res = _eval_mem64_paths(
            raw, dummy_buf, dummy_buf, x_bvs[2], x_bvs[3],
            uninit_tag=f"ls_m_{idx}", init_x_override=x_bvs,
        )
        v_mem = _z3_concrete_u64(m_res["paths"][0].x[0])

        # Engine 4: Z3 `region_lifter` (straight-line body before `ret`)
        reg_init_x = list(x_bvs) + [_bv(0, 64)] * (31 - len(x_bvs)) + [_bv(0, 64), _bv(0x30000100, 64)]
        init_st = _RegionState(
            x=reg_init_x,
            v=[_bv(0, 128)] * 32,
            flag_n=z3.BoolVal(False),
            flag_z=z3.BoolVal(False),
            flag_c=z3.BoolVal(False),
            flag_v=z3.BoolVal(False),
            mem=z3.K(z3.BitVecSort(64), _bv(0, 8)),
        )
        reg_st = _exec_region(
            raw[:-4] if (dis and dis[-1][1].strip().lower() == "ret") else raw,
            init_st,
            dis=body_dis,
        )
        v_reg = _z3_concrete_u64(reg_st.x[0])

        engines = {
            "m1_jit": v_jit,
            "arm64_lifter": v_arm,
            "mem_lifter": v_mem,
            "region_lifter": v_reg,
        }
        if len(set(engines.values())) != 1:
            return {
                "ok": False,
                "checked": checked,
                "engines": list(engines.keys()),
                "divergence": {
                    "vector_idx": idx,
                    "inputs": [hex(v) for v in x6],
                    "outputs": {k: hex(v) for k, v in engines.items()},
                },
            }
        checked += 1

    return {
        "ok": True,
        "checked": checked,
        "engines": ["m1_jit", "arm64_lifter", "mem_lifter", "region_lifter"],
        "divergence": None,
    }


def _softmax(logits: Sequence[float]) -> list[float]:
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _kl_div(p: Sequence[float], q: Sequence[float]) -> float:
    acc = 0.0
    for pi, qi in zip(p, q):
        if pi > 1e-12:
            acc += pi * math.log(pi / max(qi, 1e-12))
    return max(0.0, acc)


def check_inference_logits_lockstep(
    engine_a: Callable[[str], Sequence[float]],
    engine_b: Callable[[str], Sequence[float]],
    prompts: Sequence[str],
    *,
    name_a: str = "mlx_8bit",
    name_b: str = "onnx_webgpu_q4f16",
    max_logit_diff: float = 0.75,
    max_kl: float = 0.05,
    require_argmax_match: bool = True,
) -> dict[str, Any]:
    """Compare two inference engines on identical prompts; fail closed on first semantic drift."""
    worst_diff = 0.0
    worst_kl = 0.0
    argmax_matches = 0
    for idx, prompt in enumerate(prompts):
        la = [float(v) for v in engine_a(prompt)]
        lb = [float(v) for v in engine_b(prompt)]
        if len(la) != len(lb) or not la:
            return {
                "ok": False,
                "checked": idx,
                "drift": {"prompt_idx": idx, "reason": f"vocab_len_mismatch:{len(la)}!={len(lb)}"},
            }
        diff = max(abs(a - b) for a, b in zip(la, lb))
        pa, pb = _softmax(la), _softmax(lb)
        kl = 0.5 * (_kl_div(pa, pb) + _kl_div(pb, pa))
        arg_a = max(range(len(la)), key=lambda i: la[i])
        arg_b = max(range(len(lb)), key=lambda i: lb[i])
        if arg_a == arg_b:
            argmax_matches += 1
        worst_diff = max(worst_diff, diff)
        worst_kl = max(worst_kl, kl)
        if (require_argmax_match and arg_a != arg_b) or diff > max_logit_diff or kl > max_kl:
            return {
                "ok": False,
                "checked": idx + 1,
                "engines": [name_a, name_b],
                "worst_abs_logit_diff": round(worst_diff, 5),
                "worst_sym_kl": round(worst_kl, 6),
                "drift": {
                    "prompt_idx": idx,
                    "argmax_a": arg_a,
                    "argmax_b": arg_b,
                    "abs_logit_diff": round(diff, 5),
                    "sym_kl": round(kl, 6),
                },
            }

    return {
        "ok": True,
        "checked": len(prompts),
        "engines": [name_a, name_b],
        "argmax_matches": argmax_matches,
        "worst_abs_logit_diff": round(worst_diff, 5),
        "worst_sym_kl": round(worst_kl, 6),
        "drift": None,
    }
