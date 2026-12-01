# Apple Silicon Neural Compiler — Karpathy `autoresearch` Program

This follows Andrej Karpathy's `autoresearch` methodology adapted for Google Colab GPU training of a
direct `(x86_64 | Spec) -> raw ARM64 machine code` neural compiler.

## Rules of the Loop
1. **Immutable evaluator:** `autoresearch/prepare_eval.py` is NEVER edited. Every experiment is judged by its exact scalar **`val_score`** (higher is better):
   `val_score = val_pass_at_1 + 0.15 * val_beat_bytes + 0.25 * val_beat_speed`
2. **Fixed wall-clock budget:** Every experiment runs for the exact same `TIME_BUDGET_SEC` (default `300s` on L4/A100, `600s` on T4).
3. **Single editable surface:** Only `autoresearch/train.py` (hyperparameters, tokenization format, curriculum, LoRA targets, SFT/GRPO schedule, reward shaping, model family) is mutated between runs.
4. **Keep or discard:** Log every run to `results.tsv`:
   `exp_id\tval_score\tval_pass_at_1\tval_beat_bytes\tval_beat_speed\tstatus\tdescription`
   - If `val_score > best_val_score`: mark `keep`, promote its `adapter/` to `runs/best_adapter/`, and branch the next mutation from this config.
   - Otherwise: mark `discard` and revert to the best-known config before trying the next hypothesis.

## High-Leverage Hypothesis Ladder (Ordered by Expected `val_score` Gain)
1. **Tokenization:** `spaced_bytes` (`00 00 01 8b ...`) vs. `u32_words` (`8b010000 d65f03c0`). Fixed 32-bit ARM64 instruction words cut sequence length ~25% and eliminate 4-byte misalignment bugs.
2. **SFT vs. GRPO budget split:** Test `sft_fraction` in `{1.0 (SFT-only baseline), 0.70, 0.55, 0.40}`. Too little SFT causes 0-reward GRPO collapse; too much SFT wastes time that GRPO uses to discover branchless `csel`/`ccmp` superoptimizations.
3. **Curriculum ordering:** `curriculum_sort=True` (shortest 8–24 byte functions first during SFT) vs shuffled.
4. **Model scale & family:** Compare `Qwen/Qwen2.5-0.5B-Instruct` vs `Qwen/Qwen2.5-1.5B-Instruct` vs `google/gemma-3-1b-it`.
5. **LoRA capacity & LR:** Sweep `lora_r` (`16 -> 64`), `sft_lr` (`1e-4 -> 4e-4`), `grpo_lr` (`2e-5 -> 8e-5`).
6. **GRPO exploration:** Sweep `grpo_num_generations` (`4 -> 16`), `grpo_beta` (`0.01 -> 0.05`), `grpo_temperature` (`0.6 -> 1.0`).
7. **Real-silicon superopt stage (`remote_mac` + Interleaved Anti-Noise Benchmarking + MAP-Elites):**
   - Once `val_pass_at_1 >= 0.70` under Unicorn on Colab, switch `VERIFIER_MODE=remote_mac` pointing at your Mac's `verifier/server.py` to optimize directly for **real Apple M1 `ns_per_call`**.
   - **TODO (Anti-Noise Interleaved Benchmarking):** Upgrade `verifier/arm64_jit_verifier.c` / `verifier/server.py` to run paired interleaved timing (`candidate` vs. Apple Clang `-O2` baseline alternating under a single hardware lock across `K` rounds) and only grant a speed bonus / promote a faster kernel when median speedup exceeds `max(1%, 2 × spread)`.
   - **TODO (MAP-Elites Stepping-Stone Archive):** Maintain a quality-diversity archive of 64/64 bit-exact verified ARM64 elites per niche (bucketed by byte length × function class: ALU / bitfield / branchless `csel` / real Apple Mach-O) so compact/fast discoveries feed back into SFT + GRPO self-play rather than collapsing to a single greedy trajectory.

## Atomic Harness, Failure Attribution & Verified Brevity DPO
- **Atomic Experiment Runner (`autoresearch/run_experiment.py`):** Wraps any `--measure-cmd` (parsing `METRIC k=v`, Karpathy `val_score:`, and `TIMING start/end <phase>` lines) with an optional non-timed formal/CT backpressure gate (`--checks-cmd`, e.g., `pytest` / Z3 / Bitwuzla recheck), MAD noise guard (`--min-mad-z`), persistent `.auto/log.jsonl` ledger preserved across `--git-revert-on-discard`, and `--resume-summary` for fresh sessions.
- **Deterministic Failure Detectors (`eval/failure_detectors.py`):** Classifies eval traces into `model` vs `harness` vs `oracle` blame using versioned deterministic detectors ranked by `coverage × ppv@pi0`, with `--diff` across checkpoints.
- **Verified Both-Correct DPO & Solved-Only GRPO (`pipeline/build_verified_dpo.py`, `autoresearch/grpo_shaping.py`):** Mines `(prompt, chosen, rejected)` pairs where *both* sequences are formally Z3-proved equivalent over $2^{384}$ inputs and `chosen` strictly dominates on CT safety, byte length, or M1 speed; during GRPO (`autoresearch/train.py`), group-relative brevity/efficiency rewards are gated strictly on `reason == "exact_pass"` so failing rollouts never receive length bonuses.
