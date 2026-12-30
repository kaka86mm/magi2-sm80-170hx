#!/usr/bin/env bash
# Remote v0.2 Tier-1 + 4-GPU same-boot parity matrix (zero-leak, env-driven).
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${MAGI2_REMOTE_HOST:?Set MAGI2_REMOTE_HOST=user@host}"
REMOTE_DIR="${MAGI2_REMOTE_DIR:?Set MAGI2_REMOTE_DIR=/path/to/magi2-workspace}"
VENV_ACTIVATE="${MAGI2_VENV_ACTIVATE:-$REMOTE_DIR/venv/bin/activate}"
PARITY_REF="$REMOTE_DIR/v02_parity_ref.pt"

SYNC_AND_BUILD_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --sync-and-build-only) SYNC_AND_BUILD_ONLY=1 ;;
    *) echo "[deploy_v02_test] Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

echo "[deploy_v02_test] host=$REMOTE_HOST dir=$REMOTE_DIR parity_ref=$PARITY_REF"

# 1. Sync source (exclude build artifacts, compiled shared objects & local API credentials)
rsync -avz --exclude='__pycache__' --exclude='csrc/build_obj' --exclude='*.so' --exclude='.pe.env' \
  "$DIR/" "$REMOTE_HOST:$REMOTE_DIR/magi2_4gpu/"

_remote() {
  ssh "$REMOTE_HOST" "set -eo pipefail; source '$VENV_ACTIVATE'; cd '$REMOTE_DIR'; \
    export MAGI2_ROOT='$REMOTE_DIR'; \
    export MAGI2_MODELS_DIR=\"\${MAGI2_MODELS_DIR:-$REMOTE_DIR/models/magi2-w4a8}\"; \
    export PYTHONPATH='$REMOTE_DIR'; \
    export CUDA_DEVICE_ORDER=PCI_BUS_ID; \
    export PYTORCH_ALLOC_CONF=expandable_segments:True; \
    export NCCL_ALGO=^NVLS NCCL_NVLS_ENABLE=0 NCCL_CUMEM_ENABLE=0 NCCL_P2P_LEVEL=SYS; \
    $*"
}

# 2. Remote compile (strict zero-spill gate across all 3 .cu files)
echo "[deploy_v02_test] Step 2: compile libmagi2_sm80.so (zero-spill gate)"
_remote 'bash magi2_4gpu/build_sm80_ext.sh'

# 3. Remote Tier-1 bit-exactness & microbenchmark gate
echo "[deploy_v02_test] Step 3: Tier-1 SM80 C++ kernel gate"
_remote 'python magi2_4gpu/test_sm80_ext.py'

if [ "$SYNC_AND_BUILD_ONLY" -eq 1 ]; then
  echo "[deploy_v02_test] --sync-and-build-only: stopping after Tier-1 gate."
  exit 0
fi

# 4. Remote 4-GPU same-boot ABBA parity matrix
echo "[deploy_v02_test] Step 4A: v0.1 reference (MAGI2_PIPE_A2A=0 MAGI2_MOE_INT8=0)"
_remote "MAGI2_SAGE_ATTN=0 MAGI2_PIPE_A2A=0 MAGI2_MOE_INT8=0 MAGI2_SAGE_V4=0 MAGI2_ATTN_4CHUNK=0 MAGI2_W4A16_CPP=0 MAGI2_MOE_V2=0 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --save-out '$PARITY_REF'"

echo "[deploy_v02_test] Step 4B: +Track A lossless pipeline"
_remote "MAGI2_SAGE_ATTN=0 MAGI2_PIPE_A2A=1 MAGI2_MOE_INT8=0 MAGI2_SAGE_V4=0 MAGI2_ATTN_4CHUNK=0 MAGI2_W4A16_CPP=0 MAGI2_MOE_V2=0 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --compare-out '$PARITY_REF' --min-cosine 0.998"

echo "[deploy_v02_test] Step 4C: +Track A + B1 W4A8 INT8 MoE"
_remote "MAGI2_SAGE_ATTN=0 MAGI2_PIPE_A2A=1 MAGI2_MOE_INT8=1 MAGI2_SAGE_V4=0 MAGI2_ATTN_4CHUNK=0 MAGI2_W4A16_CPP=0 MAGI2_MOE_V2=0 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --moe-int8 --compare-out '$PARITY_REF' --min-cosine 0.995"

echo "[deploy_v02_test] Step 4D: +Track A + B1 + B2 Full Stack (v0.2 default 4D)"
_remote "MAGI2_SAGE_ATTN=1 MAGI2_PIPE_A2A=1 MAGI2_MOE_INT8=1 MAGI2_SAGE_V4=0 MAGI2_ATTN_4CHUNK=0 MAGI2_W4A16_CPP=0 MAGI2_MOE_V2=0 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --moe-int8 --sage-attn --compare-out '$PARITY_REF' --min-cosine 0.995"

echo "[deploy_v02_test] ALL v0.2 GATES PASSED!"
