"""Pure-MLX Looped Transformer (`ByteDance/Ouro-1.4B`) + Floodgates Multi-Token Drafter.

Implements lossless self-speculative decoding from:
  "Looped Models are Fast Multi-Token Predictors" (arXiv:2611.33896, Floodgates)
natively on Apple Silicon MLX with:
  1. Exact `OuroForCausalLM` architecture: 24 sandwich-RMSNorm decoder layers looped
     `R = total_ut_steps` (default 4) times per token, with model `norm` applied after
     EVERY loop step and fed into the next loop, plus untied `lm_head`.
  2. O(1) rollback `OuroKVCache` across `(R, num_layers)` slots, exposing the final loop's
     deep prefix KV cache `c_{<t}^R` directly to the Floodgates drafter with zero copies.
  3. Exact Floodgates single-loop parallel mask drafting (`k=8` or `k=12` mask slots +
     clean slot 0 at position `cut`, sinusoidal `time_mlp(t)` for `t=1`/`t=0`, rank-64
     LoRA adapters active only on draft slots, bidirectional slot attention over `[c_{<t}^R, slots]`).
  4. Lossless greedy AND speculative rejection sampling verification, optional 8-bit/4-bit
     MLX weight quantization, and gentle Apple Silicon Metal cache capping (`<=256 MiB`).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def cap_metal_cache(limit_mb: int = 256) -> None:
    limit_bytes = int(limit_mb) * 1024 * 1024
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(limit_bytes)
    elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
        mx.metal.set_cache_limit(limit_bytes)


def clear_metal_cache() -> None:
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


@dataclass
class OuroConfig:
    vocab_size: int = 49152
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    total_ut_steps: int = 4
    bos_token_id: int = 0
    eos_token_id: int = 0

    @classmethod
    def from_json(cls, path: Path | str) -> "OuroConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(raw.get("vocab_size", 49152)),
            hidden_size=int(raw.get("hidden_size", 2048)),
            intermediate_size=int(raw.get("intermediate_size", 5632)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 24)),
            num_attention_heads=int(raw.get("num_attention_heads", 16)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 16)),
            head_dim=int(raw.get("head_dim", 128)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
            total_ut_steps=int(raw.get("total_ut_steps", 4)),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 0)),
        )


class OuroLayerCache:
    """Growable preallocated KV cache for a single `(ut_step, layer_idx)` slot with O(1) rollback."""

    def __init__(self, step: int = 256) -> None:
        self.step = step
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        n_new = k.shape[2]
        if self.keys is None or (prev + n_new) > self.keys.shape[2]:
            b, h, _, d = k.shape
            n_steps = (self.step + n_new - 1) // self.step
            alloc = n_steps * self.step
            k_ext = mx.zeros((b, h, alloc, d), dtype=k.dtype)
            v_ext = mx.zeros((b, h, alloc, d), dtype=v.dtype)
            if self.keys is None:
                self.keys = k_ext
                self.values = v_ext
            else:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, k_ext], axis=2)
                self.values = mx.concatenate([self.values, v_ext], axis=2)
        self.offset = prev + n_new
        self.keys[..., prev : self.offset, :] = k
        self.values[..., prev : self.offset, :] = v
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def fetch(self) -> tuple[mx.array, mx.array]:
        assert self.keys is not None and self.values is not None
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def truncate(self, new_offset: int) -> None:
        if new_offset < 0 or new_offset > self.offset:
            raise ValueError(f"Invalid cache truncate {new_offset} (current offset={self.offset})")
        self.offset = new_offset


class OuroKVCache:
    """Multi-loop KV cache holding `R x L` `OuroLayerCache` slots."""

    def __init__(self, num_loops: int, num_layers: int, step: int = 256) -> None:
        self.num_loops = num_loops
        self.num_layers = num_layers
        self.slots = [
            [OuroLayerCache(step=step) for _ in range(num_layers)]
            for _ in range(num_loops)
        ]

    @property
    def offset(self) -> int:
        return self.slots[0][0].offset

    def truncate(self, new_offset: int) -> None:
        for ut in range(self.num_loops):
            for li in range(self.num_layers):
                self.slots[ut][li].truncate(new_offset)

    def last_loop_kv(self) -> list[tuple[mx.array, mx.array]]:
        """Return deep prefix KV `(k, v)` from final loop `R-1` without copying."""
        return [self.slots[self.num_loops - 1][li].fetch() for li in range(self.num_layers)]


def _apply_proj(layer_proj: nn.Module, x: mx.array, lora_pair: tuple[mx.array, mx.array] | None) -> mx.array:
    y = layer_proj(x)
    if lora_pair is not None:
        a_t, b_t = lora_pair  # (din, r), (r, dout)
        y = y + ((x @ a_t) @ b_t).astype(y.dtype)
    return y


class OuroDecoderLayerMLX(nn.Module):
    """Exact Ouro sandwich-RMSNorm Transformer block in MLX."""

    def __init__(self, cfg: OuroConfig) -> None:
        super().__init__()
        d = cfg.hidden_size
        f = cfg.intermediate_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim ** -0.5
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(d, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, d, bias=False)

        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

        self.input_layernorm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.input_layernorm_2 = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm_2 = nn.RMSNorm(d, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        *,
        offset: int,
        mask: str | mx.array | None,
        layer_cache: OuroLayerCache | None = None,
        ctx_kv: tuple[mx.array, mx.array] | None = None,
        lora: dict[str, tuple[mx.array, mx.array]] | None = None,
    ) -> mx.array:
        b, t, _ = x.shape
        h = self.input_layernorm(x)

        q = _apply_proj(self.q_proj, h, lora.get("q_proj") if lora else None)
        k = _apply_proj(self.k_proj, h, lora.get("k_proj") if lora else None)
        v = _apply_proj(self.v_proj, h, lora.get("v_proj") if lora else None)

        q = q.reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)

        if layer_cache is not None:
            k_all, v_all = layer_cache.update_and_fetch(k, v)
        elif ctx_kv is not None:
            ck, cv = ctx_kv
            k_all = mx.concatenate([ck, k], axis=2)
            v_all = mx.concatenate([cv, v], axis=2)
        else:
            k_all, v_all = k, v

        attn_out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(b, t, self.num_heads * self.head_dim)
        attn_out = _apply_proj(self.o_proj, attn_out, lora.get("o_proj") if lora else None)
        x = x + self.input_layernorm_2(attn_out)

        h2 = self.post_attention_layernorm(x)
        gate = _apply_proj(self.gate_proj, h2, lora.get("gate_proj") if lora else None)
        up = _apply_proj(self.up_proj, h2, lora.get("up_proj") if lora else None)
        mlp_out = _apply_proj(self.down_proj, nn.silu(gate) * up, lora.get("down_proj") if lora else None)
        x = x + self.post_attention_layernorm_2(mlp_out)
        return x


class OuroForCausalLMMLX(nn.Module):
    """Exact pure-MLX `OuroForCausalLM` with configurable test-time loop depth `R`."""

    def __init__(self, cfg: OuroConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [OuroDecoderLayerMLX(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def make_cache(self, num_loops: int | None = None, step: int = 256) -> OuroKVCache:
        r = self.cfg.total_ut_steps if num_loops is None else int(num_loops)
        return OuroKVCache(r, self.cfg.num_hidden_layers, step=step)

    def forward_verify(
        self,
        input_ids: mx.array,
        cache: OuroKVCache,
        *,
        num_loops: int | None = None,
    ) -> mx.array:
        """Run `R` causal loops over `input_ids` `(B, T)`, updating `cache`, returning logits `(B, T, V)`."""
        r = cache.num_loops if num_loops is None else int(num_loops)
        offset = cache.offset
        t = input_ids.shape[1]
        mask = "causal" if t > 1 else None
        x = self.embed_tokens(input_ids)
        for ut in range(r):
            for li, layer in enumerate(self.layers):
                x = layer(x, offset=offset, mask=mask, layer_cache=cache.slots[ut][li])
            x = self.norm(x)
        return self.lm_head(x)

    def forward_draft_loop(
        self,
        slot_embeds: mx.array,
        *,
        offset: int,
        ctx_kv: list[tuple[mx.array, mx.array]],
        lora_layers: list[dict[str, tuple[mx.array, mx.array]]],
    ) -> mx.array:
        """Run 1 Floodgates draft loop over `(1, k+1, d)` attending to deep prefix `ctx_kv` + all slots (bidirectional)."""
        x = slot_embeds
        for li, layer in enumerate(self.layers):
            # Bidirectional over [ctx_kv (0..offset-1), slots (offset..offset+k)] -> mask=None!
            x = layer(x, offset=offset, mask=None, ctx_kv=ctx_kv[li], lora=lora_layers[li])
        x = self.norm(x)
        return self.lm_head(x)


def load_ouro_mlx(
    model_dir: Path | str,
    *,
    quant_bits: int | None = None,
    group_size: int = 64,
    dtype: mx.Dtype = mx.bfloat16,
) -> OuroForCausalLMMLX:
    """Load `ByteDance/Ouro-1.4B` safetensors into `OuroForCausalLMMLX` (optionally 8-bit/4-bit quantized)."""
    mdir = Path(model_dir)
    cfg = OuroConfig.from_json(mdir / "config.json")
    model = OuroForCausalLMMLX(cfg)

    raw_weights = mx.load(str(mdir / "model.safetensors"))
    mapped: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if k.startswith("model.early_exit_gate"):
            continue
        nk = k[len("model.") :] if k.startswith("model.") else k
        nk = nk.replace(".self_attn.", ".").replace(".mlp.", ".")
        mapped[nk] = v.astype(dtype)
    model.load_weights(list(mapped.items()), strict=True)
    mx.eval(model.parameters())

    if quant_bits in (4, 8):
        # Quantize linear projections & embeddings (keep RMSNorms in full precision)
        nn.quantize(model, group_size=group_size, bits=int(quant_bits))
        mx.eval(model.parameters())
    return model


# ---------------------------------------------------------------------------
# Floodgates Multi-Token Drafter (exact checkpoint loader & lossless engine)
# ---------------------------------------------------------------------------

def _sinusoidal_scalar(t_val: float, dim: int = 256) -> mx.array:
    half = dim // 2
    idx = mx.arange(half, dtype=mx.float32)
    f = mx.exp(-math.log(10000.0) * idx / half)
    a = float(t_val) * f * 1000.0
    return mx.concatenate([mx.sin(a), mx.cos(a)], axis=-1)


class FloodgatesDrafterMLX:
    """Exact Floodgates LoRA + mask-embedding drafter matching `MisakiTaro0414/floodgates`."""

    def __init__(
        self,
        *,
        k: int,
        mask_emb: mx.array,
        time_emb_clean: mx.array,
        time_emb_mask: mx.array,
        lora_layers: list[dict[str, tuple[mx.array, mx.array]]],
        dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        self.k = int(k)
        self.dtype = dtype
        self.time_emb_clean = time_emb_clean.astype(dtype)  # (d,)
        # Pre-sum mask_emb + time_emb_mask so slot construction is a single broadcast
        self.mask_slot_vec = (mask_emb + time_emb_mask).astype(dtype)  # (d,)
        self.lora_layers = lora_layers

    @classmethod
    def from_checkpoint(
        cls,
        drafter_pt: Path | str,
        args_json: Path | str | None = None,
        *,
        num_layers: int = 24,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> "FloodgatesDrafterMLX":
        import torch

        dpath = Path(drafter_pt)
        ckpt = torch.load(str(dpath), map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt

        k = 12
        if args_json is not None and Path(args_json).exists():
            args = json.loads(Path(args_json).read_text(encoding="utf-8"))
            k = int(args.get("k", 12))
        elif isinstance(ckpt, dict) and "args" in ckpt and isinstance(ckpt["args"], dict):
            k = int(ckpt["args"].get("k", 12))

        def _to_mx(t: torch.Tensor, dt: mx.Dtype = mx.float32) -> mx.array:
            return mx.array(t.detach().float().cpu().numpy()).astype(dt)

        mask_emb = _to_mx(sd["mask_emb"], mx.float32)

        # Precompute time_mlp(sinusoidal(t, 256)) for t=1.0 (clean slot 0) and t=0.0 (mask slots)
        w0 = _to_mx(sd["time_mlp.0.weight"], mx.float32)
        b0 = _to_mx(sd["time_mlp.0.bias"], mx.float32)
        w2 = _to_mx(sd["time_mlp.2.weight"], mx.float32)
        b2 = _to_mx(sd["time_mlp.2.bias"], mx.float32)

        def _time_mlp(t_val: float) -> mx.array:
            s = _sinusoidal_scalar(t_val, 256)
            h = nn.silu(s @ w0.T + b0)
            return h @ w2.T + b2

        time_emb_clean = _time_mlp(1.0)
        time_emb_mask = _time_mlp(0.0)

        lora_layers: list[dict[str, tuple[mx.array, mx.array]]] = []
        for li in range(num_layers):
            layer_dict: dict[str, tuple[mx.array, mx.array]] = {}
            for name in LORA_TARGETS:
                ak = f"lora.{li}.{name}.A"
                bk = f"lora.{li}.{name}.B"
                if ak in sd and bk in sd:
                    # Store transposed (din, r) and (r, dout) in compute dtype for fast Metal GEMM
                    a_t = _to_mx(sd[ak], dtype).T
                    b_t = _to_mx(sd[bk], dtype).T
                    layer_dict[name] = (a_t, b_t)
            lora_layers.append(layer_dict)

        inst = cls(
            k=k,
            mask_emb=mask_emb,
            time_emb_clean=time_emb_clean,
            time_emb_mask=time_emb_mask,
            lora_layers=lora_layers,
            dtype=dtype,
        )
        mx.eval(inst.time_emb_clean, inst.mask_slot_vec)
        for ld in inst.lora_layers:
            for a_t, b_t in ld.values():
                mx.eval(a_t, b_t)
        return inst

    def build_canvas(self, model: OuroForCausalLMMLX, y_m: int, k_active: int | None = None) -> mx.array:
        k_use = self.k if k_active is None else min(int(k_active), self.k)
        tok = mx.array([[int(y_m)]], dtype=mx.int32)
        clean = model.embed_tokens(tok) + self.time_emb_clean.reshape(1, 1, -1)
        masks = mx.broadcast_to(self.mask_slot_vec.reshape(1, 1, -1), (1, k_use, self.mask_slot_vec.shape[0]))
        return mx.concatenate([clean.astype(self.dtype), masks], axis=1)


# ---------------------------------------------------------------------------
# Generation & Benchmarking Drivers (Plain vs Lossless Floodgates)
# ---------------------------------------------------------------------------

@dataclass
class GenerateStats:
    token_ids: list[int]
    n_tokens: int
    n_cycles: int
    mean_accepted: float
    draft_accept_rate: float
    prefill_s: float
    decode_s: float
    draft_s: float
    verify_s: float
    tok_per_s: float


def _sample_from_logits(logits_1d: mx.array, temperature: float, top_p: float) -> tuple[int, mx.array]:
    """Return `(token_id, probs_1d)` for greedy (`temperature <= 0`) or nucleus sampling."""
    if temperature <= 0.0:
        tok = int(mx.argmax(logits_1d).item())
        return tok, logits_1d
    scaled = logits_1d.astype(mx.float32) / float(temperature)
    probs = mx.softmax(scaled, axis=-1)
    if 0.0 < top_p < 1.0:
        sorted_idx = mx.argsort(-probs)
        sorted_probs = probs[sorted_idx]
        cum = mx.cumsum(sorted_probs)
        keep = (cum - sorted_probs) < top_p
        filtered = mx.where(keep, sorted_probs, mx.zeros_like(sorted_probs))
        filtered = filtered / mx.maximum(mx.sum(filtered), mx.array(1e-12, dtype=mx.float32))
        # Scatter back for exact rejection sampling probability lookup
        probs_out = mx.zeros_like(probs)
        probs_out = probs_out.at[sorted_idx].add(filtered)
        probs = probs_out
    log_p = mx.log(mx.maximum(probs, mx.array(1e-30, dtype=mx.float32)))
    tok = int(mx.random.categorical(log_p).item())
    return tok, probs


def _hits_stop_seq(out: list[int], stop_seqs: list[list[int]]) -> bool:
    for seq in stop_seqs:
        n = len(seq)
        if n > 0 and len(out) >= n and out[-n:] == seq:
            return True
    return False


def generate_plain_ouro(
    model: OuroForCausalLMMLX,
    prompt_ids: list[int],
    *,
    max_tokens: int = 128,
    stop_ids: set[int] | tuple[int, ...] = (),
    stop_sequences: list[list[int]] | tuple[list[int], ...] = (),
    num_loops: int | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> GenerateStats:
    """Plain lossless autoregressive Ouro decoding (`R` loops per token)."""
    stop_set = set(stop_ids)
    stop_seqs = [list(s) for s in stop_sequences if s]
    cache = model.make_cache(num_loops=num_loops)

    t0 = time.perf_counter()
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits = model.forward_verify(p_arr, cache, num_loops=num_loops)
    first_tok, _ = _sample_from_logits(logits[0, -1], temperature, top_p)
    mx.eval(logits)
    t_prefill = time.perf_counter() - t0

    out = [first_tok]
    if first_tok in stop_set or _hits_stop_seq(out, stop_seqs) or max_tokens <= 1:
        return GenerateStats(out, len(out), 1, 1.0, 0.0, t_prefill, 0.0, 0.0, 0.0, 0.0)

    t_dec0 = time.perf_counter()
    cur = first_tok
    cycles = 1
    while len(out) < max_tokens:
        step_in = mx.array([[cur]], dtype=mx.int32)
        logits = model.forward_verify(step_in, cache, num_loops=num_loops)
        nxt, _ = _sample_from_logits(logits[0, -1], temperature, top_p)
        cycles += 1
        out.append(nxt)
        if nxt in stop_set or _hits_stop_seq(out, stop_seqs):
            break
        cur = nxt
    t_decode = time.perf_counter() - t_dec0
    gen_decoded = max(0, len(out) - 1)
    tps = gen_decoded / t_decode if t_decode > 0 else 0.0
    return GenerateStats(out, len(out), cycles, 1.0, 0.0, t_prefill, t_decode, 0.0, t_decode, tps)


def generate_floodgates_ouro(
    model: OuroForCausalLMMLX,
    drafter: FloodgatesDrafterMLX,
    prompt_ids: list[int],
    *,
    max_tokens: int = 128,
    k_active: int | None = None,
    stop_ids: set[int] | tuple[int, ...] = (),
    stop_sequences: list[list[int]] | tuple[list[int], ...] = (),
    num_loops: int | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> GenerateStats:
    """Lossless Floodgates self-speculative decoding on Apple Silicon MLX."""
    stop_set = set(stop_ids)
    stop_seqs = [list(s) for s in stop_sequences if s]
    k_use = drafter.k if k_active is None else min(int(k_active), drafter.k)
    cache = model.make_cache(num_loops=num_loops)

    # Prefill prompt (positions 0 .. P-1) -> emits first token y_0 at position P (not yet cached)
    t0 = time.perf_counter()
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits = model.forward_verify(p_arr, cache, num_loops=num_loops)
    y_m, _ = _sample_from_logits(logits[0, -1], temperature, top_p)
    mx.eval(logits)
    t_prefill = time.perf_counter() - t0

    out = [y_m]
    if y_m in stop_set or _hits_stop_seq(out, stop_seqs) or max_tokens <= 1:
        return GenerateStats(out, len(out), 1, 1.0, 0.0, t_prefill, 0.0, 0.0, 0.0, 0.0)

    t_dec0 = time.perf_counter()
    draft_s = 0.0
    verify_s = 0.0
    n_cycles = 0
    total_drafted = 0
    total_draft_accepted = 0

    while len(out) < max_tokens:
        cut = cache.offset
        rem = max_tokens - len(out)
        k_step = min(k_use, rem)

        # 1. Single-loop parallel mask drafting attending to deep prefix cache c_{<cut}^R
        td0 = time.perf_counter()
        ctx_kv = cache.last_loop_kv()
        canvas = drafter.build_canvas(model, y_m, k_active=k_step)
        d_logits = model.forward_draft_loop(canvas, offset=cut, ctx_kv=ctx_kv, lora_layers=drafter.lora_layers)
        if temperature <= 0.0:
            draft_ids_arr = mx.argmax(d_logits[0, 1 : 1 + k_step], axis=-1)
            mx.eval(draft_ids_arr)
            draft_ids = [int(x) for x in draft_ids_arr.tolist()]
            draft_probs_list = None
        else:
            d_slice = d_logits[0, 1 : 1 + k_step]
            mx.eval(d_slice)
            draft_ids = []
            draft_probs_list = []
            for j in range(k_step):
                dj, qj = _sample_from_logits(d_slice[j], temperature, top_p)
                draft_ids.append(dj)
                draft_probs_list.append(qj)
        draft_s += time.perf_counter() - td0

        # 2. Full R-loop causal verification of [y_m, d_1, ..., d_{k_step}] in one batched pass
        tv0 = time.perf_counter()
        verify_in = mx.array([[y_m] + draft_ids], dtype=mx.int32)
        v_logits = model.forward_verify(verify_in, cache, num_loops=num_loops)

        n_acc = 0
        bonus_tok: int | None = None
        if temperature <= 0.0:
            v_argmax = mx.argmax(v_logits[0], axis=-1)
            mx.eval(v_argmax)
            v_preds = [int(x) for x in v_argmax.tolist()]
            for j in range(k_step):
                if v_preds[j] == draft_ids[j]:
                    n_acc += 1
                else:
                    bonus_tok = v_preds[j]
                    break
            if bonus_tok is None:
                bonus_tok = v_preds[k_step]
        else:
            assert draft_probs_list is not None
            v_slice = v_logits[0]
            mx.eval(v_slice)
            for j in range(k_step):
                _, pj = _sample_from_logits(v_slice[j], temperature, top_p)
                qj = draft_probs_list[j]
                dj = draft_ids[j]
                p_val = float(pj[dj].item())
                q_val = max(float(qj[dj].item()), 1e-30)
                u = float(mx.random.uniform().item())
                if u <= min(1.0, p_val / q_val):
                    n_acc += 1
                else:
                    res = mx.maximum(pj - qj, mx.array(0.0, dtype=mx.float32))
                    res_sum = float(mx.sum(res).item())
                    if res_sum > 1e-12:
                        res = res / res_sum
                        bonus_tok = int(mx.random.categorical(mx.log(mx.maximum(res, mx.array(1e-30)))).item())
                    else:
                        bonus_tok = int(mx.argmax(pj).item())
                    break
            if bonus_tok is None:
                bonus_tok, _ = _sample_from_logits(v_slice[k_step], temperature, top_p)

        # Roll back KV cache to keep [0..cut-1, y_m, d_1..d_{n_acc}] (length = cut + 1 + n_acc)
        cache.truncate(cut + 1 + n_acc)
        verify_s += time.perf_counter() - tv0

        n_cycles += 1
        total_drafted += k_step
        total_draft_accepted += n_acc

        # Emit accepted drafts + bonus/correction token, stopping immediately on stop_ids
        emitted = draft_ids[:n_acc] + [int(bonus_tok)]
        stopped = False
        for tok in emitted:
            if len(out) >= max_tokens:
                stopped = True
                break
            out.append(tok)
            if tok in stop_set or _hits_stop_seq(out, stop_seqs):
                stopped = True
                break
        if stopped:
            break
        y_m = int(bonus_tok)

    t_decode = time.perf_counter() - t_dec0
    gen_decoded = max(0, len(out) - 1)
    mean_acc = gen_decoded / max(1, n_cycles)
    accept_rate = total_draft_accepted / max(1, total_drafted)
    tps = gen_decoded / t_decode if t_decode > 0 else 0.0
    return GenerateStats(
        token_ids=out,
        n_tokens=len(out),
        n_cycles=n_cycles,
        mean_accepted=mean_acc,
        draft_accept_rate=accept_rate,
        prefill_s=t_prefill,
        decode_s=t_decode,
        draft_s=draft_s,
        verify_s=verify_s,
        tok_per_s=tps,
    )
