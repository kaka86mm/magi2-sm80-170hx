#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$DIR/csrc/magi2_sm80_ext.cu"
OUT="$DIR/libmagi2_sm80.so"

echo "[build_sm80_ext] Compiling $SRC -> $OUT (sm_80, zero-spill gate)..."
LOG="$(nvcc -O3 -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC -Xptxas=-v "$SRC" -o "$OUT" -lcublas -lrt 2>&1)"
echo "$LOG"

# Strict zero-spill gate (from llm-inference-architecture-tuning / dsv41-pico-sm80):
if echo "$LOG" | grep -E "([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads)"; then
  echo "[build_sm80_ext] ERROR: Non-zero stack frame or register spill detected!" >&2
  rm -f "$OUT"
  exit 1
fi
echo "[build_sm80_ext] SUCCESS: All SM80 kernels compiled with 0 bytes stack, 0 bytes spill -> $OUT"
