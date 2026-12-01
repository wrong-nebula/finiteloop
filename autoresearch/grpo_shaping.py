"""Solved-Only GRPO Brevity & Efficiency Reward Shaping (`autoresearch/grpo_shaping.py`).

Adapts the `Inkling-2-Mini-pi-adapted` / `caveling-2-mini` solved-only reward
shaping discipline for `finiteloop`'s ARM64 RLVR (`autoresearch/train.py`):

  - Failing rollouts (`reason != "exact_pass"`) NEVER receive brevity or
    instruction-count shaping bonuses/penalties, preventing degenerate
    early-EOS / minimal-wrong-token collapse.
  - Passing rollouts within each GRPO prompt group (`group_size = num_generations`)
    receive a bounded group-relative brevity/efficiency advantage:
      * Strictly shorter than the longest passing completion in the group ->
        positive relative bonus up to `+brevity_weight`.
      * Strictly shorter than the Clang `-O2` baseline -> extra superopt bonus
        `+beat_baseline_bonus`.
      * Passing but bloated (`cand_bytes > baseline_bytes`) -> gentle penalty
        (capped so any passing completion strictly outranks every failing one).
"""

from __future__ import annotations

from typing import Any


def shape_solved_only_grpo_rewards(
    verdicts: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    group_size: int,
    brevity_weight: float = 0.20,
    beat_baseline_bonus: float = 0.10,
    bloat_penalty_weight: float = 0.08,
) -> list[float]:
    """Apply solved-only group-relative brevity/efficiency shaping to GRPO rewards.

    Args:
        verdicts: Per-completion dicts returned by `verify_candidates(...)`,
            containing `reward`, `reason`, and `code_bytes`.
        rows: Corresponding prompt metadata dicts containing `arm64_bytes`.
        group_size: Number of rollouts per prompt (`num_generations`).
        brevity_weight: Max group-relative brevity bonus among passing rollouts.
        beat_baseline_bonus: Extra bonus when passing rollout beats Clang `-O2` bytes.
        bloat_penalty_weight: Gentle penalty on bloated passing rollouts (never drops
            a passing rollout below `0.95` so passes always dominate failures).

    Returns:
        List of shaped scalar float rewards, same length as `verdicts`.
    """
    n = len(verdicts)
    if n == 0:
        return []
    g = max(1, int(group_size))
    shaped = [float(v.get("reward", 0.0)) for v in verdicts]
    if brevity_weight <= 0.0 and beat_baseline_bonus <= 0.0 and bloat_penalty_weight <= 0.0:
        return shaped

    for start in range(0, n, g):
        end = min(start + g, n)
        pass_indices = [
            idx
            for idx in range(start, end)
            if verdicts[idx].get("reason") == "exact_pass" and int(verdicts[idx].get("code_bytes", 0) or 0) > 0
        ]
        if not pass_indices:
            # Zero passing rollouts in group: leave failure rewards untouched!
            continue

        pass_bytes = [int(verdicts[idx]["code_bytes"]) for idx in pass_indices]
        max_b = max(pass_bytes)
        min_b = min(pass_bytes)
        span_b = max_b - min_b

        for idx in pass_indices:
            cand_b = int(verdicts[idx]["code_bytes"])
            base_b = int(rows[idx].get("arm64_bytes", 0) or 0) if idx < len(rows) else 0
            r = shaped[idx]

            # 1. Group-relative brevity bonus (only when multiple lengths pass in the group)
            if span_b > 0 and brevity_weight > 0.0:
                rel = (max_b - cand_b) / float(span_b)  # 1.0 for shortest, 0.0 for longest
                r += brevity_weight * rel

            # 2. Superopt bonus for strictly beating Clang -O2 byte size
            if base_b > 0 and cand_b < base_b and beat_baseline_bonus > 0.0:
                frac = min((base_b - cand_b) / float(base_b), 0.5) / 0.5
                r += beat_baseline_bonus * (0.5 + 0.5 * frac)

            # 3. Gentle bloat penalty for passing code longer than Clang -O2
            #    (clamped >= 0.95 so passing ALWAYS dominates every failure reward <= 0.5)
            if base_b > 0 and cand_b > base_b and bloat_penalty_weight > 0.0:
                over_frac = min((cand_b - base_b) / float(base_b), 1.0)
                r = max(0.95, r - bloat_penalty_weight * over_frac)

            shaped[idx] = round(r, 5)

    return shaped
