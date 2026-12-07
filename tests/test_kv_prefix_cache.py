"""Unit tests for append-only MLX Prefix KV-Cache planning and CEGIS prompt prefix stability."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.kv_prefix_cache import (  # noqa: E402
    longest_common_prefix_len,
    plan_prefix_cache_step,
)
from mlx_compiler.surgical_patch import format_surgical_patch_prompt  # noqa: E402


def test_plan_prefix_cache_step_cold_and_warm_append_only() -> None:
    # Cold turn 1: [10, 20, 30, 40, 99] -> prefix=[10, 20, 30, 40], tail=[99]
    p1 = plan_prefix_cache_step([], [10, 20, 30, 40, 99])
    assert p1.common_prefix_tokens == 0
    assert p1.trim_tokens == 0
    assert p1.prefill_tokens == 4
    assert p1.delta_tokens == (10, 20, 30, 40)
    assert p1.tail_tokens == (99,)
    assert p1.target_prefix_tokens == (10, 20, 30, 40)
    assert p1.prefix_hit_rate == 0.0

    # Warm turn 2: replaces final EMIT_PATCH marker token (40 -> 41, 42, 43, 40) + tail 99
    # Expects O(1) trim of 1 token (40) and delta-only prefill of [41, 42, 43, 40]
    p2 = plan_prefix_cache_step(p1.target_prefix_tokens, [10, 20, 30, 41, 42, 43, 40, 99])
    assert p2.common_prefix_tokens == 3
    assert p2.trim_tokens == 1
    assert p2.prefill_tokens == 4
    assert p2.delta_tokens == (41, 42, 43, 40)
    assert p2.tail_tokens == (99,)
    assert p2.prefix_hit_rate == round(3 / 7, 4)

    # Identical prompt on repeat call -> 100% prefix hit, 0 trim, 0 prefill
    p3 = plan_prefix_cache_step(p2.target_prefix_tokens, [10, 20, 30, 41, 42, 43, 40, 99])
    assert p3.common_prefix_tokens == 7
    assert p3.trim_tokens == 0
    assert p3.prefill_tokens == 0
    assert p3.prefix_hit_rate == 1.0


def test_plan_prefix_cache_step_edge_cases() -> None:
    p0 = plan_prefix_cache_step([1, 2, 3], [])
    assert p0.prompt_tokens == 0
    assert p0.trim_tokens == 3
    assert p0.tail_tokens == ()

    p1 = plan_prefix_cache_step([1, 2, 3], [77])
    assert p1.prompt_tokens == 1
    assert p1.trim_tokens == 3
    assert p1.prefill_tokens == 0
    assert p1.tail_tokens == (77,)

    assert longest_common_prefix_len([1, 2, 3], [1, 2, 4], max_len=1) == 1


def test_surgical_patch_prompt_preserves_high_prefix_hit_across_cegis_rounds() -> None:
    base_kwargs = dict(
        abi="arm64-u64-reg (x0..x5 -> x0)",
        reference_spec="x86_64 assembly:\nmov %rdi, %rax\nadd %rsi, %rax\nret",
        draft_words=["8b010000", "91000400", "d65f03c0"],
        draft_disasm=["add x0, x0, x1", "add x0, x0, #1", "ret"],
        observation="Verifier result: passed 0/64; first failure: x0=1, x1=2 -> expected 3, got 4.",
    )
    r1 = format_surgical_patch_prompt(**base_kwargs)
    r2 = format_surgical_patch_prompt(
        **base_kwargs,
        prior_attempts=[
            {
                "patch": "PATCH 1 2\n91000800\nEND",
                "observation": "Passed 0/64; first failure: expected 3, got 5.",
            }
        ],
    )
    r3 = format_surgical_patch_prompt(
        **base_kwargs,
        prior_attempts=[
            {
                "patch": "PATCH 1 2\n91000800\nEND",
                "observation": "Passed 0/64; first failure: expected 3, got 5.",
            },
            {
                "patch": "PATCH 1 2\nd503201f\nEND",
                "observation": "Passed 64/64; Z3 proved.",
            },
        ],
    )

    # Byte-level tokenizer proxy validates strict append-only prefix property
    b1 = list(r1.encode("utf-8"))
    b2 = list(r2.encode("utf-8"))
    b3 = list(r3.encode("utf-8"))

    plan1 = plan_prefix_cache_step([], b1)
    plan2 = plan_prefix_cache_step(plan1.target_prefix_tokens, b2)
    plan3 = plan_prefix_cache_step(plan2.target_prefix_tokens, b3)

    # Only `\n\nEMIT_PATCH:` (~12 bytes) is trimmed between rounds; immutable prefix is 100% preserved
    assert plan2.trim_tokens <= 16
    assert plan2.common_prefix_tokens >= len(b1) - 16
    assert plan3.trim_tokens <= 16
    assert plan3.common_prefix_tokens >= len(b2) - 16
    assert plan3.prefix_hit_rate > 0.75
