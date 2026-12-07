"""Append-Only MLX Prefix KV-Cache for Sub-100ms Surgical `PATCH` CEGIS Loops.

Implements `ROADMAP_NOTES.md` §2:
  - Keeps immutable task context (`SYSTEM + ABI + REFERENCE + DRAFT_WORDS`) hot in an
    MLX `KVCache` across both Best-of-N candidate samples and multi-round CEGIS retries.
  - On each prompt, computes the exact longest common token prefix with the cached KV
    state, trims only the tiny differing tail (e.g., `EMIT_PATCH:` + assistant header)
    in O(1), prefills only the new delta tokens once, and decodes all `N` samples
    (sample 0 greedy + samples 1..N-1 sampled) in one fused `BatchGenerator` pass
    without duplicating prompt prefill or mutating the cached prefix.
  - Pure planning helpers (`longest_common_prefix_len`, `plan_prefix_cache_step`) have
    zero MLX/Metal imports so unit tests can verify prefix-hit math on CPU/Linux CI.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class PrefixCachePlan:
    prompt_tokens: int
    cached_tokens_before: int
    common_prefix_tokens: int
    trim_tokens: int
    prefill_tokens: int
    delta_tokens: tuple[int, ...]
    tail_tokens: tuple[int, ...]
    target_prefix_tokens: tuple[int, ...]

    @property
    def prefix_hit_rate(self) -> float:
        denom = max(1, len(self.target_prefix_tokens))
        return round(self.common_prefix_tokens / denom, 4)


@dataclass
class PrefixCacheStats:
    prompt_tokens: int
    prefix_hit_tokens: int
    trimmed_tokens: int
    prefill_tokens: int
    prefix_hit_rate: float
    prefill_ms: float
    decode_ms: float
    total_ms: float
    n_samples: int
    cache_reset: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def longest_common_prefix_len(
    a: Sequence[int],
    b: Sequence[int],
    *,
    max_len: int | None = None,
) -> int:
    """Return the exact longest common prefix length of two token ID sequences."""
    limit = min(len(a), len(b))
    if max_len is not None:
        limit = min(limit, max(0, max_len))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def plan_prefix_cache_step(
    cached_tokens: Sequence[int],
    prompt_ids: Sequence[int],
) -> PrefixCachePlan:
    """Plan O(1) KV-cache trim + delta-only prefill for `prompt_ids`.

    Always leaves at least the final token (`prompt_ids[-1:]`) outside the prefix cache
    so `mlx_lm.generate` / `BatchGenerator` can evaluate logits on the final token and
    begin autoregressive decoding without re-prefilling the shared prefix.
    """
    n = len(prompt_ids)
    if n == 0:
        return PrefixCachePlan(
            prompt_tokens=0,
            cached_tokens_before=len(cached_tokens),
            common_prefix_tokens=0,
            trim_tokens=len(cached_tokens),
            prefill_tokens=0,
            delta_tokens=(),
            tail_tokens=(),
            target_prefix_tokens=(),
        )
    if n == 1:
        return PrefixCachePlan(
            prompt_tokens=1,
            cached_tokens_before=len(cached_tokens),
            common_prefix_tokens=0,
            trim_tokens=len(cached_tokens),
            prefill_tokens=0,
            delta_tokens=(),
            tail_tokens=(int(prompt_ids[0]),),
            target_prefix_tokens=(),
        )

    target_prefix = tuple(int(t) for t in prompt_ids[:-1])
    tail = (int(prompt_ids[-1]),)
    common = longest_common_prefix_len(cached_tokens, target_prefix)
    trim = len(cached_tokens) - common
    delta = target_prefix[common:]
    return PrefixCachePlan(
        prompt_tokens=n,
        cached_tokens_before=len(cached_tokens),
        common_prefix_tokens=common,
        trim_tokens=trim,
        prefill_tokens=len(delta),
        delta_tokens=delta,
        tail_tokens=tail,
        target_prefix_tokens=target_prefix,
    )


def _eos_stop_tokens(tokenizer: Any) -> list[list[int]]:
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids:
        return [[int(t)] for t in eos_ids]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        return [[int(eos_id)]]
    return []


class MLXPrefixKVCache:
    """Stateful MLX KV-cache session with O(1) prefix trimming and fused Best-of-N decode."""

    def __init__(self, model: Any, tokenizer: Any, *, prefill_step_size: int = 512) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prefill_step_size = max(16, int(prefill_step_size))
        self.cache: list[Any] | None = None
        self.cached_tokens: list[int] = []
        self.history: list[PrefixCacheStats] = []

    def reset(self) -> None:
        self.cache = None
        self.cached_tokens = []

    def encode_messages(self, messages: list[dict[str, str]]) -> list[int]:
        prompt_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return [int(t) for t in self.tokenizer.encode(prompt_str)]

    def _prefill_delta(self, delta: Sequence[int]) -> None:
        import mlx.core as mx

        if not delta or self.cache is None:
            return
        step = self.prefill_step_size
        arr = mx.array(list(delta), dtype=mx.uint32)
        for off in range(0, len(delta), step):
            chunk = arr[off : off + step]
            self.model(chunk[None], cache=self.cache)
            mx.eval([c.state for c in self.cache])

    def prepare_prefix(self, prompt_ids: Sequence[int]) -> tuple[list[int], PrefixCachePlan, float, bool]:
        """Advance or trim the cached KV prefix to match `prompt_ids[:-1]`."""
        from mlx_lm.models.cache import (
            can_trim_prompt_cache,
            make_prompt_cache,
            trim_prompt_cache,
        )

        t0 = time.perf_counter()
        cache_reset = False
        plan = plan_prefix_cache_step(self.cached_tokens, prompt_ids)

        if self.cache is None:
            self.cache = make_prompt_cache(self.model)
            self.cached_tokens = []
            plan = plan_prefix_cache_step([], prompt_ids)
        elif plan.trim_tokens > 0:
            if can_trim_prompt_cache(self.cache):
                trimmed = trim_prompt_cache(self.cache, plan.trim_tokens)
                if trimmed != plan.trim_tokens:
                    self.cache = make_prompt_cache(self.model)
                    self.cached_tokens = []
                    plan = plan_prefix_cache_step([], prompt_ids)
                    cache_reset = True
                else:
                    self.cached_tokens = self.cached_tokens[: plan.common_prefix_tokens]
            else:
                self.cache = make_prompt_cache(self.model)
                self.cached_tokens = []
                plan = plan_prefix_cache_step([], prompt_ids)
                cache_reset = True

        if plan.delta_tokens:
            self._prefill_delta(plan.delta_tokens)
        self.cached_tokens = list(plan.target_prefix_tokens)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        return list(plan.tail_tokens), plan, prefill_ms, cache_reset

    def generate_best_of_n(
        self,
        messages_or_ids: list[dict[str, str]] | Sequence[int],
        *,
        n_samples: int = 8,
        max_tokens: int = 192,
        temperature: float = 0.80,
        top_p: float = 0.95,
    ) -> tuple[list[str], PrefixCacheStats]:
        """Prefill the shared prefix once and decode `n_samples` (sample 0 greedy, 1..N-1 sampled)."""
        import mlx_lm
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        n_samples = max(1, int(n_samples))
        if messages_or_ids and isinstance(messages_or_ids[0], dict):
            prompt_ids = self.encode_messages(messages_or_ids)  # type: ignore[arg-type]
        else:
            prompt_ids = [int(t) for t in messages_or_ids]  # type: ignore[arg-type]

        t_total = time.perf_counter()
        tail_tokens, plan, prefill_ms, cache_reset = self.prepare_prefix(prompt_ids)
        prefix_len = len(self.cached_tokens)

        t_dec = time.perf_counter()
        if n_samples == 1 and self.cache is not None and can_trim_prompt_cache(self.cache):
            greedy = mlx_lm.generate(
                self.model,
                self.tokenizer,
                prompt=tail_tokens,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=0.0),
                prompt_cache=self.cache,
                verbose=False,
            ).strip()
            # Roll cache offset back to `prefix_len` so subsequent CEGIS rounds reuse the clean prefix
            cur_size = self.cache[0].size() if self.cache else prefix_len
            if cur_size > prefix_len:
                trim_prompt_cache(self.cache, cur_size - prefix_len)
            candidates = [greedy]
        else:
            samplers = [make_sampler(temp=0.0)]
            if n_samples > 1:
                sampled = make_sampler(temp=temperature, top_p=top_p)
                samplers.extend([sampled] * (n_samples - 1))
            gen = BatchGenerator(
                self.model,
                stop_tokens=_eos_stop_tokens(self.tokenizer),
                completion_batch_size=max(32, n_samples),
                prefill_batch_size=max(8, n_samples),
            )
            try:
                uids = gen.insert(
                    [list(tail_tokens) for _ in range(n_samples)],
                    max_tokens=[max_tokens] * n_samples,
                    caches=[self.cache] * n_samples,
                    samplers=samplers,
                )
                tok_map: dict[int, list[int]] = {uid: [] for uid in uids}
                while responses := gen.next_generated():
                    for r in responses:
                        if r.finish_reason != "stop":
                            tok_map[r.uid].append(r.token)
            finally:
                gen.close()
            candidates = [self.tokenizer.decode(tok_map[uid]).strip() for uid in uids]

        decode_ms = (time.perf_counter() - t_dec) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        stats = PrefixCacheStats(
            prompt_tokens=plan.prompt_tokens,
            prefix_hit_tokens=plan.common_prefix_tokens,
            trimmed_tokens=plan.trim_tokens,
            prefill_tokens=plan.prefill_tokens,
            prefix_hit_rate=plan.prefix_hit_rate,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            total_ms=round(total_ms, 2),
            n_samples=n_samples,
            cache_reset=cache_reset,
        )
        self.history.append(stats)
        return candidates, stats

    def summary(self) -> dict[str, Any]:
        if not self.history:
            return {
                "calls": 0,
                "total_prompt_tokens": 0,
                "total_prefix_hit_tokens": 0,
                "total_prefill_tokens": 0,
                "mean_prefix_hit_rate": 0.0,
                "total_prefill_ms": 0.0,
                "total_decode_ms": 0.0,
                "total_ms": 0.0,
                "rounds": [],
            }
        tot_prompt = sum(s.prompt_tokens for s in self.history)
        tot_hit = sum(s.prefix_hit_tokens for s in self.history)
        tot_prefill = sum(s.prefill_tokens for s in self.history)
        later = self.history[1:]
        followup_hit_rate = (
            round(sum(s.prefix_hit_rate for s in later) / len(later), 4) if later else 0.0
        )
        return {
            "calls": len(self.history),
            "total_prompt_tokens": tot_prompt,
            "total_prefix_hit_tokens": tot_hit,
            "total_prefill_tokens": tot_prefill,
            "followup_prefix_hit_rate": followup_hit_rate,
            "total_prefill_ms": round(sum(s.prefill_ms for s in self.history), 2),
            "total_decode_ms": round(sum(s.decode_ms for s in self.history), 2),
            "total_ms": round(sum(s.total_ms for s in self.history), 2),
            "rounds": [s.to_dict() for s in self.history],
        }
