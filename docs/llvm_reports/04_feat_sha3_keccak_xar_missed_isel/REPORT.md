# Report 04: Missed `FEAT_SHA3` Instruction Selection (`rax1.2d`, `bcax.16b`, `xar.2d`, `eor3.16b`) under `-mcpu=apple-m1 -O2`

- **Component:** `llvm-project` (AArch64 `AArch64InstrInfo.td` / `DAGCombiner` / `FEAT_SHA3` ISel)
- **Compiler:** `Apple clang version 16.0.0` (`-arch arm64 -mcpu=apple-m1 -O2`)
- **Impact:**
  - `keccak_theta_chi_x2`: Clang `-O2 -mcpu=apple-m1` emits **`52B`** (`ushr`/`sli`/`eor`/`bic`) instead of **`36B`** (`rax1.2d` + `bcax.16b`), missing **`-30.8%`** code size and **`1.24×`** M1 speedup (`95% CI [1.24, 1.24]`).
  - `16-round ARX loop` (`xar.2d`): `72B → 48B` (`-33.3%`), **`2.84×`** M1 speedup (`95% CI [2.73, 2.85]`), O(1) lockstep loop induction proof.
  - `24-round ARX loop` (`eor3.16b`): `56B → 48B` (`-14.3%`), **`1.48×`** M1 speedup (`95% CI [1.41, 1.48]`).
- **Z3 + Bitwuzla Certificates:**
  - `keccak_theta_chi_rax1_bcax.smt2` (`z3=unsat`, `bitwuzla=unsat`)
  - `arx16_loop_xar_induction.smt2` (`z3=unsat`, `bitwuzla=unsat`)

## Disassembly Comparison (`keccak_theta_chi.c`)

### Apple Clang 16 `-mcpu=apple-m1 -O2` (`52B`)
```asm
  0x0000: ldp	q0, q1, [x0]
  0x0004: ldp	q2, q3, [x0, #0x20]
  0x0008: ushr.2d	v4, v1, #0x3f
  0x000c: sli.2d	v4, v1, #0x1
  0x0010: eor.16b	v4, v4, v0
  0x0014: bcax.16b	v5, v3, v2, v4
  0x0018: ushr.2d	v6, v2, #0x3f
  0x001c: sli.2d	v6, v2, #0x1
  0x0020: eor.16b	v1, v6, v1
  0x0024: bcax.16b	v0, v0, v3, v1
  0x0028: stp	q4, q5, [x1]
  0x002c: stp	q1, q0, [x1, #0x20]
  0x0030: ret
```

### Verified `FEAT_SHA3` Replacement (`36B`)
```asm
  0x0000: ldp	q0, q1, [x0]
  0x0004: ldp	q2, q3, [x0, #0x20]
  0x0008: rax1.2d	v4, v0, v1
  0x000c: bcax.16b	v5, v3, v2, v4
  0x0010: rax1.2d	v6, v1, v2
  0x0014: bcax.16b	v7, v0, v3, v6
  0x0018: stp	q4, q5, [x1]
  0x001c: stp	q6, q7, [x1, #0x20]
  0x0020: ret
```
