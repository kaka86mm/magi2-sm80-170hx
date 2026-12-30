#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OBJ_DIR="$DIR/csrc/build_obj"
OUT="$DIR/libmagi2_sm80.so"
TMP_OUT=""
trap 'rm -f "${TMP_OUT:-}"' EXIT

mkdir -p "$OBJ_DIR"

SRCS=(
  "magi2_sm80_ext.cu"
  "magi2_moe_int8.cu"
  "magi2_sage_attn.cu"
)

echo "[build_sm80_ext] Compiling ${#SRCS[@]} TUs -> $OUT (sm_80, zero-spill gate)..."

PIDS=()
LOGS=()
OBJS=()
for src in "${SRCS[@]}"; do
  base="${src%.cu}"
  src_path="$DIR/csrc/$src"
  obj_path="$OBJ_DIR/$base.o"
  log_path="$OBJ_DIR/$base.log"
  OBJS+=("$obj_path")
  LOGS+=("$log_path")
  nvcc -O3 -std=c++20 -arch=sm_80 -Xcompiler -fPIC -Xptxas=-v -c "$src_path" -o "$obj_path" >"$log_path" 2>&1 &
  PIDS+=("$!")
done

FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    FAIL=1
  fi
done

for i in "${!LOGS[@]}"; do
  echo "===== ${SRCS[$i]} ====="
  cat "${LOGS[$i]}"
done

if [ "$FAIL" -ne 0 ]; then
  echo "[build_sm80_ext] ERROR: Compilation failed!" >&2
  rm -f "$OUT"
  exit 1
fi

# Strict zero-spill gate across ALL 3 compile logs:
if grep -EH "([1-9][0-9]* bytes stack frame|[1-9][0-9]* bytes spill stores|[1-9][0-9]* bytes spill loads|[1-9][0-9]* bytes lmem)" "${LOGS[@]}"; then
  echo "[build_sm80_ext] ERROR: Non-zero stack frame, register spill, or local memory detected!" >&2
  rm -f "$OUT"
  exit 1
fi

TMP_OUT="$OUT.tmp.$$"
echo "[build_sm80_ext] Linking ${#OBJS[@]} objects -> $TMP_OUT"
if ! nvcc -O3 -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC "${OBJS[@]}" -o "$TMP_OUT" -lcublas -lrt; then
  rm -f "$TMP_OUT" "$OUT"
  echo "[build_sm80_ext] ERROR: Link failed!" >&2
  exit 1
fi
mv -f "$TMP_OUT" "$OUT"

echo "[build_sm80_ext] SUCCESS: All SM80 kernels compiled with 0 bytes stack, 0 bytes spill -> $OUT"
