#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${MAGI2_ROOT:-$(dirname "$SCRIPT_DIR")}"
VENV="${MAGI2_VENV:-$ROOT/venv}"

if [[ -d "$VENV/bin" ]]; then
  export PATH="$VENV/bin:$PATH"
fi

# Align CUDA device IDs with physical PCI bus order (Dual-NV12 islands {0,1} on NUMA 0 & {2,3} on NUMA 1)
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

TORCHRUN="$(command -v torchrun || echo "$VENV/bin/torchrun")"
exec "$TORCHRUN" --standalone --nproc_per_node="${MAGI2_NPROC:-4}" \
  "$SCRIPT_DIR/run_4gpu.py" "$@"
