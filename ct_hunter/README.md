# `ct_hunter` — Self-Improving ARM64 Constant-Time Audit Harness

Built on top of FiniteLoop (`verifier/relational_ct.py`, `anc_opt/csel_load_repair.py`, `anc_opt/macho_rewriter.py`, `anc_opt/elf_rewriter.py`).

## What It Does
1. **Single-pass batch disassembly (`batch_disassemble_obj`)**: Scans thousands of ARM64 Mach-O or Linux ELF64 symbols in seconds (both leaf and non-leaf functions up to 64 KB).
2. **Multi-signal CT detection**:
   - `csel -> ldr*` secret-dependent pointer loads (adjacent & interleaved up to gap 8),
   - Upward differential optimization regressions (`-O1/-O2` branchless → `-O3/-Os` branched or `csel->ldr`),
   - Constant-time-named symbols containing in-body conditional branches,
   - Register-indexed table lookups (`ldr* [xBase, xIdx, ...]`),
   - Variable-latency division (`udiv`/`sdiv`) in crypto symbols,
   - Formal Z3 2-safety relational CT checks (`verifier/relational_ct.py`) + DWARF `-g` source-line mapping.
3. **Self-improving feedback loop (`knowledge.py`)**:
   - Persistent `knowledge/rules.json` + `knowledge/triage_history.jsonl`.
   - Record triage verdicts with `runner.py feedback ... --evolve` to recalibrate detector weights, mine true-positive opcode/motif boosts, suppress confirmed false-positive signatures, and register regression canaries.

## Quickstart (Local macOS Apple Silicon)
```bash
CLANG=/Library/Developer/CommandLineTools/usr/bin/clang \
OBJDUMP=/Library/Developer/CommandLineTools/usr/bin/objdump \
python3 ct_hunter/runner.py scan-objs \
  --target wolfssl \
  --opt-dir=-O1=/tmp/ct_build/wolfssl/O1 \
  --opt-dir=-O2=/tmp/ct_build/wolfssl/O2 \
  --opt-dir=-O3=/tmp/ct_build/wolfssl/O3 \
  --opt-dir=-Os=/tmp/ct_build/wolfssl/Os \
  --out /tmp/ct_build/wolfssl_report.json
```

## Optional Zword Enrichment (`--zword`, Non-TCB) & Stripped / `dyld_shared_cache` Scanning (`scan-binary`)
If [`sai2fast/zword`](https://github.com/sai2fast/zword) is installed on `PATH`, pointed to via `ZWORD_BIN`, or built at `../zword/target/{dist,release}/zword`, pass `--zword` (or `--zword-top-k N`) to `scan-objs` to attach decompiled C pseudocode and caller/callee reachability context to the top flagged findings:
```bash
python3 ct_hunter/runner.py scan-objs \
  --target monocypher \
  --opt-dir=-O2=studio/public/samples \
  --zword --zword-top-k 5
```

You can also scan **linked or stripped ARM64 Mach-O/ELF64 binaries** and **Apple `dyld_shared_cache` images** directly without `.o` files using `scan-binary`:
```bash
# Stripped or linked ARM64 binary (use --assume-crypto when scanning stripped crypto targets)
python3 ct_hunter/runner.py scan-binary \
  --target my_crypto_bin \
  --binary /path/to/stripped_arm64_bin \
  --assume-crypto --zword --zword-top-k 10

# Apple macOS dyld_shared_cache image (zero-copy __TEXT read + sparse Zword enrichment)
python3 ct_hunter/runner.py scan-binary \
  --target my_framework \
  --binary /path/to/dyld_shared_cache_arm64e \
  --image my_framework \
  --assume-crypto --zword --zword-top-k 5 --zword-store ~/zword/store

# Compare two builds of your own library for newly introduced CT regressions (CI gate exits 2 on regression)
python3 ct_hunter/runner.py diff-binary \
  --target my_crypto_ci \
  --old build/v1/libmycrypto.dylib \
  --new build/v2/libmycrypto.dylib \
  --zword --fail-on-regression

# Shorthand via FiniteLoop CLI (also exposed as MCP tool `anc_ct_diff_binary`)
./anc ct-diff --target mylib-v1-vs-v2 --old build-v1/libcrypto.dylib --new build-v2/libcrypto.dylib --fail-on-regression
```
- **TCB boundary (`SPEC_LIMITS.md`):** Zword output is strictly informational (`"tcb": false`, `"provenance": "inferred_decompilation"`). It never alters CT scores, detector signals, or Z3 2-safety verdicts, and `scan-objs` degrades cleanly if `zword` is absent.
- **Object-file handling:** ELF64 `.o` (`ET_REL`) files are laid out natively by Zword; relocatable Mach-O `.o` (`MH_OBJECT`) files are automatically linked into a throwaway temp dylib (`clang -nostdlib -shared -Wl,-undefined,dynamic_lookup`) inside the session's private `0700` temp directory.

## Scaling to a Multi-Compiler Matrix on Google Colab
Run `ct_hunter/colab_batch_audit.py` in a Colab runtime to cross-compile targets (`wolfssl`, `aws-lc`, etc.) across `clang-16..19`, `aarch64-linux-gnu-gcc`, and `rustc` with parallel Z3 verification:
```bash
!apt-get -qq update && apt-get -qq install -y clang-18 gcc-aarch64-linux-gnu llvm-18
!pip -q install z3-solver
!python3 ct_hunter/colab_batch_audit.py --targets wolfssl aws-lc --compilers clang-18 aarch64-linux-gnu-gcc
```
