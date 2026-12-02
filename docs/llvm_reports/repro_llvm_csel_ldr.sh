#!/usr/bin/env bash
# Self-contained upstream reproducer for AArch64 LLVM constant-time regressions:
#   -O2: DAGCombiner::SimplifySelectOps emits branchless secret-address `csel -> ldr q0`
#   -Os: DAGCombiner::SimplifySelectOps emits scalar secret-address `csel -> ldrb`
#   -O3: SimpleLoopUnswitchPass emits early-exit secret branch `tbz w2, #0`
#
# Works on macOS (Apple Clang / rustc) and Linux (Clang / rustc) with zero external deps.
set -euo pipefail

TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_WORK"' EXIT

CLANG="${CLANG:-clang}"
TARGET="${TARGET:-aarch64-unknown-linux-gnu}"
if [ "$(uname -s)" = "Darwin" ] && [ "${USE_ELF:-0}" != "1" ]; then
  TARGET="arm64-apple-darwin"
fi

cat > "$TMPDIR_WORK/repro.c" <<'EOF'
#include <stdint.h>

void ct_cmov_xor32(uint8_t *dst, const uint8_t *src, uint64_t choice) {
    uint8_t mask = (uint8_t)-(choice & 1ULL);
    for (int i = 0; i < 32; i++) {
        dst[i] ^= (uint8_t)(mask & (dst[i] ^ src[i]));
    }
}

void ct_cswap_u64x4(uint64_t *a, uint64_t *b, uint64_t choice) {
    uint64_t mask = -(choice & 1ULL);
    for (int i = 0; i < 4; i++) {
        uint64_t t = (a[i] ^ b[i]) & mask;
        a[i] ^= t;
        b[i] ^= t;
    }
}
EOF

echo "=== Toolchain ==="
"$CLANG" --version | head -n 2
echo "Target: $TARGET"
echo

for OPT in -O2 -Os -O3; do
  echo "=== $CLANG --target=$TARGET $OPT ==="
  "$CLANG" --target="$TARGET" -ffreestanding "$OPT" -S "$TMPDIR_WORK/repro.c" -o "$TMPDIR_WORK/repro_${OPT#-}.s"
  grep -nE "csel|ldr|tbz|tbnz" "$TMPDIR_WORK/repro_${OPT#-}.s" | head -n 24 || true
  echo
done

if command -v rustc >/dev/null 2>&1; then
  cat > "$TMPDIR_WORK/repro.rs" <<'EOF'
#![no_std]
#[no_mangle]
pub unsafe extern "C" fn rust_ct_cmov_xor32(dst: *mut u8, src: *const u8, choice: u64) {
    let m = (choice & 1).wrapping_neg() as u8;
    let mut i = 0usize;
    while i < 32 {
        let a = *dst.add(i);
        let b = *src.add(i);
        *dst.add(i) = a ^ (m & (a ^ b));
        i += 1;
    }
}
EOF
  echo "=== $(rustc --version) ==="
  for ROPT in 2 s 3; do
    echo "--- rustc -C opt-level=$ROPT ---"
    rustc --crate-type=lib -C "opt-level=$ROPT" --emit=asm -o "$TMPDIR_WORK/repro_rs_${ROPT}.s" "$TMPDIR_WORK/repro.rs"
    grep -nE "csel|ldr|tbz|tbnz" "$TMPDIR_WORK/repro_rs_${ROPT}.s" | head -n 18 || true
  done
fi
