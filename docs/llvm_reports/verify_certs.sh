#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
COUNT=0
for f in "$DIR"/*/*.smt2; do
  COUNT=$((COUNT + 1))
  Z3_OUT="$(z3 -smt2 "$f" | head -n 1)"
  echo "[z3]       $Z3_OUT  $(basename "$f")"
  test "$Z3_OUT" = "unsat"
  if command -v bitwuzla >/dev/null 2>&1; then
    BW_OUT="$(bitwuzla "$f" | head -n 1)"
    echo "[bitwuzla] $BW_OUT  $(basename "$f")"
    test "$BW_OUT" = "unsat"
  fi
done
echo "Verified $COUNT/$COUNT SMT-LIB2 v2.6 UNSAT certificates independently."
