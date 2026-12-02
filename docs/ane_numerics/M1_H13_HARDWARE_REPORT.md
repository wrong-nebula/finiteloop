# Apple M1 (`H13 / t8103`) ANE Fixed-Point MAC & Formally Verified Ozaki ML-KEM (`q = 3329`) Report

## Summary

Using `coremltools` + `MLComputePlan` (confirming placement on `MLNeuralEngineComputeDevice`), we probed live **Apple M1 (`H13 / t8103`)** Neural Engine arithmetic and compared it bit-for-bit against our TCB-isolated Z3 `QF_BV` verifier ([`verifier/ane_numerics_z3.py`](../../verifier/ane_numerics_z3.py)).

Two concrete results:

1. **Hardware architecture finding (`Apple M1 / H13 / t8103`):** Every architectural signature probe executed on our live Apple M1 ANE matched the **$2^{-16}$ fixed-point 32-bit sticky-overflow, ties-away-from-zero accumulator** model (documented for M2 `H14G` in [`123-code/Apple-Neural-Engine`](https://github.com/123-code/Apple-Neural-Engine)), rather than a 12-bit-window `fp16` tile model.
2. **Formally verified Ozaki ML-KEM (`k = 256, q = 3329`) on live M1 ANE — 2.48× faster end-to-end than CPU:** Using a compositional 3-obligation Z3 `QF_BV` proof (independently replayed in `bitwuzla` as `unsat`), we executed **65,536 batched length-256 ML-KEM modular dot products (`16,777,216` MACs)** on live M1 `MLNeuralEngineComputeDevice` via 3 grouped `conv1x1` dispatches + an ARMv8.2-A NEON `fcvtzs.8h` & constant-time Barrett `mod 3329` kernel ([`scripts/ozaki_recombine_neon.c`](../../scripts/ozaki_recombine_neon.c)) with **0 / 65,536 integer mismatches and 0 / 65,536 mod-3329 mismatches (100.0% bit-exact)** in **`11.81 ms` end-to-end** (`9.42 ms` ANE + `2.39 ms` NEON recomb & CT `mod 3329`, **`1.42 eff GMAC/s`**, **`2.48×` faster** than NumPy `int64` CPU at `29.27 ms`).

---

## 1. Live Apple M1 (`H13 / t8103`) Signature Probes

Executed via [`scripts/probe_ane_numerics.py`](../../scripts/probe_ane_numerics.py) on `conv1x1` `(1, Cin=1040, 32, 32) -> 64` with `opset_version=macOS14`, `FLOAT16`, and `MLComputePlan` confirming `MLNeuralEngineComputeDevice`:

| Probe | Live M1 ANE (`H13`) | CPU `fp16` | Z3 `QF_BV` Oracle | Match |
| --- | --- | --- | --- | --- |
| `4096 + 1024 * 1` | `5120.0` (`0x6d00`) | `4096.0` (`0x6c00`) | `5120.0` (`0x6d00`) | Bit-exact |
| `[4096, -4096, 1] * 16` | `16.0` (`0x4c00`) | `1.0` (`0x3c00`) | `16.0` (`0x4c00`) | Bit-exact |
| `2048 + 1` (ties-away vs RNE) | `2050.0` (`0x6801`) | `2048.0` (`0x6800`) | `2050.0` (`0x6801`) | Bit-exact |
| `256*64 + 256*64 - 256*64 - 256*64` (true `0`) | `+inf` (`0x7c00`) | `0.0` (`0x0000`) | `+inf` (`0x7c00`) | Bit-exact |
| Ozaki exact `8 * (15 * 15)` | `1800.0` (`0x6708`) | `1800.0` (`0x6708`) | `1800.0` (`0x6708`) | Bit-exact |
| Z3 CE `[-31,5,-31,29] · [-22,5,-30,18]` (true `2159`) | `2160.0` (`0x6838`) | `2160.0` (`0x6838`) | `2160.0` (`0x6838`) | Bit-exact |

Notice especially:
- `2048 + 1 -> 2050.0 (0x6801)` proves **ties away from zero** on output conversion (IEEE-754 RNE rounds to even `2048.0`).
- `256*64 + 256*64 - 256*64 - 256*64 -> +inf (0x7c00)` proves **sticky `±2^15` intermediate accumulator overflow** even when every per-lane product is finite (`16384 < 32768`) and the exact mathematical sum is `0`. Our Z3 verifier also proves `k = 3` sticky cancellation with finite lane products is **UNSAT**, while `k = 4` is the minimal witness.

---

## 2. Formally Verified Multi-Slice Ozaki ML-KEM (`k = 256, q = 3329`)

Standard `fp16` outputs lose integer exactness above `|sum| = 2048` (`2049 -> 2050`). To run bit-exact 12-bit ML-KEM (`[-1664, +1664]`) matrix-vector products on ANE, we decompose operands into **balanced signed base-16 slices** (`radix = 16`, `S = 3`, digits in `[-8, +7]`, `|d_s| <= 8`) and split `k = 256` into **`8` grouped tiles of `tile_k = 32`**:

$$32 \times 8 \times 8 = 2048 \quad (\text{exact ANE } \mathrm{fp16} \text{ integer boundary})$$

### Formal `QF_BV` Proof (`./anc ane-check --preset mlkem-tiled --replay-bitwuzla`)

Three machine-checked `QF_BV` obligations (proved in **~94 ms** in Z3 and replayed independently as `unsat` in `bitwuzla`):

1. **Slicer Lemma (`smt2_slicer`):** For all `x ∈ [-1664, +1664]`, balanced base-16 slicing produces `d_0, d_1, d_2` with `|d_s| <= 8` and `d_0 + 16 d_1 + 256 d_2 == x`.
2. **ANE Tile Exactness Lemma (`smt2_ane_tile`):** 3-lemma O(1) inductive `QF_BV` proof over full `m2_prod -> m2_accum -> m2_to_fp16` showing zero sticky overflow and bit-exact integer output for every length-32 tile dot product (`|d_s|, |d_t| <= 8`).
3. **Int64 Recombination Safety (`smt2_recombination`):** Weighted accumulation across all `8` tiles × `9` slice pairs stays strictly inside signed 64-bit integer range (zero wraparound), preserving exact equality and reduction `mod 3329`.
4. **Constant-Time Barrett Reduction (`prove_barrett_mod_ct_z3` + ARM64 2-safety CT):** 2-lemma (`QF_LIA` range + `QF_BV` branchless bitwise masks) proof certifies `ozaki_mod3329_scalar_ct` (`mu = 1321129871, shift = 42`) equals exact Euclidean `x mod 3329` across all **`2,147,483,649` signed integers `|x| <= 2^30`** in **43.6 ms** (Z3) + **34.4 ms** (Bitwuzla `unsat`), and its Clang `-O3` compiled 68B ARM64 machine code (`mul`/`asr`/`smaddl`/`csel`, zero branches, zero `sdiv`/`udiv`) passes `proved_relational_ct_2safety`.

*(An untiled `radix = 4, slices = 6, tile_k = 256` preset `--preset mlkem-untiled` is also formally proved: `256 × 2 × 2 = 1024 <= 2048`.)*

### Live Apple M1 ANE Execution (`scripts/probe_ane_numerics.py`)

Packing all `8` tiles (`groups = 8`, `Cin/group = 32`) × `3` weight slices into a single grouped `conv1x1` (`(1, 256, 32, 32) -> (1, 1536, 32, 32)`) reduces the entire `3 × 3` Ozaki matmul to **only 3 ANE dispatches**:

| Metric | Measured on Apple M1 (`H13`) |
| --- | --- |
| `MLComputePlan` placement | `MLNeuralEngineComputeDevice` (`ane_confirmed = True`) |
| Z3 `QF_BV` proof time | `~94–238 ms` (all 3 obligations `unsat` in Z3 & Bitwuzla) |
| Workload | `65,536` length-256 dot products (`16,777,216` MACs) |
| Integer mismatches (incl. worst-case `±1664` & `±8` digits) | **`0 / 65,536` (100.0% bit-exact)** |
| `mod 3329` mismatches (CT Barrett `ozaki_mod3329_ct`) | **`0 / 65,536` (100.0% bit-exact)** |
| Live ANE predict time (3 native `fp16` dispatches) | **`9.42 ms` (`1.78 GMAC/s`)** |
| ARM64 NEON `fcvtzs` recomb + CT Barrett `mod 3329` | **`2.39 ms`** (down from `17.13 ms` in Python NumPy — **7.2× faster recomb**) |
| **End-to-end ANE + NEON recomb + CT `mod 3329`** | **`11.81 ms` (`1.42 eff GMAC/s`)** |
| NumPy `int64` CPU reference (`W @ X % 3329`) | `29.27 ms` |
| **End-to-end speedup vs CPU** | **`2.48×` faster (100% bit-exact, formally proved)** |

### 3. Batched ML-KEM-768 Negacyclic Polynomial Ring Multiply (`ℤ_3329[X]/(X^256 + 1)`)

Encoding $a(X) \cdot s(X) + e(X) \pmod{X^{256} + 1, 3329}$ as a $256 \times 256$ negacyclic Toeplitz matrix $T(a)$ preserves the exact $[-1664, +1664]$ operand bound, so the same closed-loop Ozaki + Barrett theorem certifies the full ring multiplication:

| Metric | Measured on Apple M1 (`H13`) |
| --- | --- |
| Formal proof chain | Ozaki (`unsat`) + Barrett `mod 3329` (`unsat`) + ARM64 2-safety CT (`proved`) |
| `MLComputePlan` placement | `MLNeuralEngineComputeDevice` (`ane_confirmed = True`, all 4 blocks) |
| Batch workload | **`1,024` negacyclic `a(X)·s(X) + e(X)` ring multiplies** (`262,144` coefficients, `67.1M` MACs) |
| Ring coefficient mismatches vs exact schoolbook | **`0 / 262,144` (100.0% bit-exact)** |
| End-to-end batch latency | **`62.18 ms`** (**`60.72 µs` / polynomial ring multiply**, `16,469` ring muls/sec) |

---

## Reproducing

```bash
# 1. Run formal Z3 + Bitwuzla QF_BV certificate (macOS or Linux)
./anc ane-check --preset mlkem-tiled --replay-bitwuzla

# 2. Run live Apple Silicon ANE hardware probes + verified ML-KEM matmul (macOS + coremltools)
python3 scripts/probe_ane_numerics.py --bench-iters 15
```
