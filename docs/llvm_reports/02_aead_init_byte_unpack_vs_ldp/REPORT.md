# Report 02: Missed Load/Store Coalescing on Portable Little-Endian Byte Packing (`-88.6%` to `-91.5%`, `5.90×–7.19×` M1 Speedup)

- **Component:** `llvm-project` (AArch64 `LoadStoreVectorizer` / `SLPVectorizer` / `DAGCombiner`)
- **Upstream Witness:** Unmodified `LoupVaillant/Monocypher 4.0.2` compiled with Apple Clang 16 `-O2`:
  - `_crypto_eddsa_trim_scalar`: **`280B → 32B` (`-88.6%`)**, **`5.90×`** faster on M1 (`95% CI [5.83, 6.60]`, 20-round paired AB/BA)
  - `_crypto_aead_init_djb`: **`328B → 28B` (`-91.5%`)**, **`7.17×`** faster on M1 (`95% CI [7.08, 7.47]`)
  - `_crypto_aead_init_ietf`: **`336B → 36B` (`-89.3%`)**, **`7.19×`** faster on M1 (`95% CI [7.16, 7.35]`)
- **Z3 + Bitwuzla Certificate:** `monocypher_eddsa_trim_scalar.smt2` (`z3=unsat`, `bitwuzla=unsat`, over all $2^{512}$ states).
- **Standalone C Pattern:** `trim_scalar32.c`

## Verified Replacement for Unmodified `Monocypher::_crypto_eddsa_trim_scalar` (`32B` vs Clang `-O2` `280B`)
```asm
  0x0000: ldp	x8, x9, [x1]
  0x0004: ldp	x10, x11, [x1, #0x10]
  0x0008: and	x8, x8, #0xfffffffffffffff8
  0x000c: and	x11, x11, #0x3fffffffffffffff
  0x0010: orr	x11, x11, #0x4000000000000000
  0x0014: stp	x8, x9, [x0]
  0x0018: stp	x10, x11, [x0, #0x10]
  0x001c: ret
```
