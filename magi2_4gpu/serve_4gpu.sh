#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MAGI2_ROOT:-$(dirname "$SCRIPT_DIR")}"
VENV="${MAGI2_VENV:-$ROOT/venv}"

if [[ -d "$VENV/bin" ]]; then
  export PATH="$VENV/bin:$PATH"
fi

export MAGI2_ROOT="$ROOT"
export MAGI2_MODELS_DIR="${MAGI2_MODELS_DIR:-$ROOT/models/magi2-w4a8}"
export MAGI2_SERVE_QUEUE="${MAGI2_SERVE_QUEUE:-$ROOT/magi2_queue}"
export MAGI2_PRESET="${MAGI2_PRESET:-balanced}"
export MAGI2_IDLE_UNLOAD_SEC="${MAGI2_IDLE_UNLOAD_SEC:-0}"
export MAGI2_HTTP_HOST="${MAGI2_HTTP_HOST:-127.0.0.1}"
export MAGI2_HTTP_PORT="${MAGI2_HTTP_PORT:-8765}"
export MAGI2_HTTP_API_KEY="${MAGI2_HTTP_API_KEY:-}"

# Align CUDA device IDs with physical PCI bus order and keep allocator/NCCL stable.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export NCCL_ALGO="${NCCL_ALGO:-^NVLS}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

if [[ -f "$SCRIPT_DIR/.pe.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.pe.env"
  set +a
fi

QUEUE_DIR="$MAGI2_SERVE_QUEUE"
OUT_DIR="${MAGI2_OUTPUT_DIR:-$QUEUE_DIR/out}"
HOST="$MAGI2_HTTP_HOST"
PORT="$MAGI2_HTTP_PORT"
API_KEY="$MAGI2_HTTP_API_KEY"
MAX_UPLOAD_MB="${MAGI2_MAX_UPLOAD_MB:-25}"
NPROC="${MAGI2_NPROC:-4}"
MODELS_DIR="$MAGI2_MODELS_DIR"

PYTHON_BIN="${MAGI2_PYTHON:-$(command -v python3 || true)}"
if [[ -z "$PYTHON_BIN" && -x "$VENV/bin/python3" ]]; then
  PYTHON_BIN="$VENV/bin/python3"
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "[magi2-serve] python3 not found" >&2
  exit 1
fi

TORCHRUN="${MAGI2_TORCHRUN:-$(command -v torchrun || true)}"
if [[ -z "$TORCHRUN" && -x "$VENV/bin/torchrun" ]]; then
  TORCHRUN="$VENV/bin/torchrun"
fi
if [[ -z "$TORCHRUN" ]]; then
  echo "[magi2-serve] torchrun not found" >&2
  exit 1
fi

mkdir -p "$QUEUE_DIR" "$OUT_DIR"
rm -f "$QUEUE_DIR/STOP"
rm -f /dev/shm/magi2_dec_*.bin* 2>/dev/null || true

HTTP_PID=""
TORCH_PID=""
CLEANED=0

_wait_pid() {
  local pid="$1" max_sec="$2" waited=0
  while kill -0 "$pid" 2>/dev/null && [[ "$waited" -lt "$max_sec" ]]; do
    sleep 1
    waited=$((waited + 1))
  done
  if kill -0 "$pid" 2>/dev/null; then
    return 1
  fi
  return 0
}

cleanup() {
  set +e
  local status="${1:-$?}"
  if [[ "$CLEANED" == "1" ]]; then
    return
  fi
  CLEANED=1
  trap - EXIT INT TERM

  # Stop HTTP first so no new jobs can be enqueued during worker drain.
  if [[ -n "$HTTP_PID" ]] && kill -0 "$HTTP_PID" 2>/dev/null; then
    kill -TERM "$HTTP_PID" 2>/dev/null || true
    if ! _wait_pid "$HTTP_PID" 5; then
      kill -KILL "$HTTP_PID" 2>/dev/null || true
      wait "$HTTP_PID" 2>/dev/null || true
    fi
  fi

  if [[ -n "$TORCH_PID" ]] && kill -0 "$TORCH_PID" 2>/dev/null; then
    printf 'STOP\n' > "$QUEUE_DIR/STOP" 2>/dev/null || true
    local timeout="${MAGI2_SHUTDOWN_TIMEOUT:-180}"
    if ! _wait_pid "$TORCH_PID" "$timeout"; then
      kill -TERM "$TORCH_PID" 2>/dev/null || true
      if ! _wait_pid "$TORCH_PID" 10; then
        kill -KILL "$TORCH_PID" 2>/dev/null || true
      fi
      wait "$TORCH_PID" 2>/dev/null || true
    fi
  fi

  rm -f "$QUEUE_DIR/STOP" 2>/dev/null || true
  rm -f /dev/shm/magi2_dec_*.bin* 2>/dev/null || true
  exit "$status"
}

trap 'cleanup $?' EXIT
trap 'cleanup 130' INT
trap 'cleanup 143' TERM

HTTP_ARGS=(
  --queue-dir "$QUEUE_DIR"
  --output-dir "$OUT_DIR"
  --host "$HOST"
  --port "$PORT"
  --max-upload-mb "$MAX_UPLOAD_MB"
  --default-preset "$MAGI2_PRESET"
  --compat-resolution "${MAGI2_COMPAT_RESOLUTION:-720p}"
  --compat-max-seconds "${MAGI2_COMPAT_MAX_SECONDS:-8}"
)
if [[ -n "${MAGI2_PUBLIC_BASE_URL:-}" ]]; then
  HTTP_ARGS+=(--public-base-url "$MAGI2_PUBLIC_BASE_URL")
fi
if [[ "${MAGI2_TRUST_PROXY:-0}" == "1" ]]; then
  HTTP_ARGS+=(--trust-proxy)
fi
if [[ "${MAGI2_ALLOW_REMOTE_MEDIA:-0}" == "1" ]]; then
  HTTP_ARGS+=(--allow-remote-media)
fi
if [[ "${MAGI2_ALLOW_PRIVATE_REMOTE_MEDIA:-0}" == "1" ]]; then
  HTTP_ARGS+=(--allow-private-remote-media)
fi
if [[ "${MAGI2_COMPAT_ENHANCE:-0}" == "1" ]]; then
  HTTP_ARGS+=(--compat-enhance)
fi
if [[ -n "$API_KEY" ]]; then
  # Pass the secret via env only (never on the command line / ps aux).
  export MAGI2_HTTP_API_KEY="$API_KEY"
fi
if [[ "${MAGI2_ALLOW_LOCAL_PATHS:-0}" == "1" ]]; then
  HTTP_ARGS+=(--allow-local-paths)
fi

"$PYTHON_BIN" "$SCRIPT_DIR/serve_http.py" "${HTTP_ARGS[@]}" &
HTTP_PID=$!

RUN_ARGS=(
  --serve-queue "$QUEUE_DIR"
  --output "$OUT_DIR"
  --models-root "$MODELS_DIR"
  --preset "$MAGI2_PRESET"
  --idle-unload-sec "$MAGI2_IDLE_UNLOAD_SEC"
)
if [[ -n "${MAGI2_IDLE_EXIT_SEC:-}" && "$MAGI2_IDLE_EXIT_SEC" =~ ^[0-9]+$ ]] && (( MAGI2_IDLE_EXIT_SEC > 0 )); then
  RUN_ARGS+=(--idle-exit-sec "$MAGI2_IDLE_EXIT_SEC")
fi

env -u MAGI2_HTTP_API_KEY "$TORCHRUN" --standalone --nproc_per_node="$NPROC" \
  "$SCRIPT_DIR/run_4gpu.py" \
  "${RUN_ARGS[@]}" \
  "$@" &
TORCH_PID=$!

RC=0
set +e
while kill -0 "$HTTP_PID" 2>/dev/null && kill -0 "$TORCH_PID" 2>/dev/null; do
  sleep 1
done
if ! kill -0 "$TORCH_PID" 2>/dev/null; then
  wait "$TORCH_PID"
  RC=$?
elif ! kill -0 "$HTTP_PID" 2>/dev/null; then
  wait "$HTTP_PID"
  RC=$?
  if [[ "$RC" -eq 0 ]]; then
    RC=1
  fi
fi
set -e
exit "$RC"
