#!/usr/bin/env bash
# Remote v0.7 Tier-1 (50/50) + 4-GPU same-boot ABBA isolation matrix (zero-leak, env-driven).
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${MAGI2_REMOTE_HOST:?Set MAGI2_REMOTE_HOST=user@host}"
REMOTE_DIR="${MAGI2_REMOTE_DIR:?Set MAGI2_REMOTE_DIR=/path/to/magi2-workspace}"
if [[ "$REMOTE_DIR" =~ [[:space:]] ]]; then
  echo "[deploy_v07_test] MAGI2_REMOTE_DIR must not contain whitespace: $REMOTE_DIR" >&2
  exit 2
fi
VENV_ACTIVATE="${MAGI2_VENV_ACTIVATE:-$REMOTE_DIR/venv/bin/activate}"
MODELS_DIR="${MAGI2_MODELS_DIR:-$REMOTE_DIR/models/magi2-w4a8}"
PARITY_REF="${MAGI2_V07_PARITY_REF:-$REMOTE_DIR/v07_parity_ref.pt}"

SYNC_AND_BUILD_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --sync-and-build-only) SYNC_AND_BUILD_ONLY=1 ;;
    *) echo "[deploy_v07_test] Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

echo "[deploy_v07_test] host=$REMOTE_HOST dir=$REMOTE_DIR models=$MODELS_DIR parity_ref=$PARITY_REF"
printf -v Q_PARITY_REF '%q' "$PARITY_REF"

# Step 1: Sync source (exclude build artifacts, compiled shared objects & local credentials)
# rsync flags compatible with both macOS openrsync and Linux rsync.
rsync -avz --exclude='__pycache__' --exclude='csrc/build_obj' --exclude='*.so' --exclude='*.o' \
  --exclude='.pe.env' --exclude='*.env' --exclude='magi2_queue/' --exclude='*.mp4' --exclude='*.pt' \
  --exclude='.git' --exclude='.gitignore' --exclude='run_1gpu_baseline.sh' \
  "$DIR/" "$REMOTE_HOST:$REMOTE_DIR/magi2_4gpu/"

_remote() {
  local cmd
  printf -v cmd \
    'set -eo pipefail; source %q; cd %q; export MAGI2_ROOT=%q; export MAGI2_MODELS_DIR=%q; export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"; export CUDA_DEVICE_ORDER=PCI_BUS_ID; export PYTORCH_ALLOC_CONF=expandable_segments:True; export "NCCL_ALGO=^NVLS" NCCL_NVLS_ENABLE=0 NCCL_CUMEM_ENABLE=0 NCCL_P2P_LEVEL=SYS; %s' \
    "$VENV_ACTIVATE" "$REMOTE_DIR" "$REMOTE_DIR" "$MODELS_DIR" "$REMOTE_DIR" "$*"
  printf -v qcmd '%q' "$cmd"
  ssh -- "$REMOTE_HOST" "bash -lc $qcmd"
}

# Step 2: Remote compile (strict zero-spill gate across all .cu files)
echo "[deploy_v07_test] Step 2: compile libmagi2_sm80.so (zero-spill gate)"
_remote 'bash magi2_4gpu/build_sm80_ext.sh'

# Step 3: Remote Tier-1 bit-exactness & microbenchmark gate (50/50 tests)
echo "[deploy_v07_test] Step 3: Tier-1 SM80 C++ kernel gate (tests [1]-[50], 50/50)"
_remote 'python magi2_4gpu/test_sm80_ext.py'

if [ "$SYNC_AND_BUILD_ONLY" -eq 1 ]; then
  echo "[deploy_v07_test] --sync-and-build-only: stopping after Tier-1 gate."
  exit 0
fi

# Step 4: Same-boot 4-GPU 540p ABBA isolation matrix (v0.7 sequence 10A-10C)
# Every run pins ALL v0.5 + v0.6 + v0.7 env toggles explicitly for clean isolation.
COMMON_V07_BASE="MAGI2_SM80_CPP=1 MAGI2_PIPE_A2A=1 MAGI2_SAGE_V4=1 MAGI2_SAGE_LOCAL_RADIUS=16 MAGI2_SAGE_SPARSE_BN64=0 MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=1 MAGI2_SPLIT_OUT=1 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_STEP_SCHEDULE=0 MAGI2_MOE_W4_FUSED=0 MAGI2_W4A8_CPP=0 MAGI2_SINGLE_SLOT_OFFLOAD=1 MAGI2_MOE_ASYNC_UNPACK=1"

echo "[deploy_v07_test] Step 4/10A_v06_t1_ref: exact v0.6 Tier-1 default (Ping-Pong ON, SAGE_SPARSE=0; saves PARITY_REF)"
_remote "$COMMON_V07_BASE MAGI2_SAGE_SPARSE=0 MAGI2_A2A_FP8_MIXED=0 MAGI2_SAGE_MASK_REUSE=0 MAGI2_SAGE_LAYER_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --save-out $Q_PARITY_REF"

echo "[deploy_v07_test] Step 4/10B_v06_t2_rec: v0.6 Tier-2 Recommended (Sparse 0.92 + F1 h2s + F5b mask reuse START=0 INTERVAL=2 + Ping-Pong ON)"
_remote "$COMMON_V07_BASE MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_A2A_FP8_MIXED=h2s MAGI2_SAGE_MASK_REUSE=1 MAGI2_SAGE_MASK_REUSE_START=0 MAGI2_SAGE_MASK_REUSE_INTERVAL=2 MAGI2_SAGE_LAYER_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --sage-sparse --sage-top-p 0.92 --compare-out $Q_PARITY_REF --min-cosine 0.985"

echo "[deploy_v07_test] Step 4/10C_v07_t2_layer_sched: 10B + Track G2 --sage-layer-schedule (MAGI2_SAGE_LAYER_SCHEDULE=1)"
_remote "$COMMON_V07_BASE MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_A2A_FP8_MIXED=h2s MAGI2_SAGE_MASK_REUSE=1 MAGI2_SAGE_MASK_REUSE_START=0 MAGI2_SAGE_MASK_REUSE_INTERVAL=2 MAGI2_SAGE_LAYER_SCHEDULE=1 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --sage-sparse --sage-top-p 0.92 --sage-layer-schedule --compare-out $Q_PARITY_REF --min-cosine 0.980"

echo "[deploy_v07_test] ALL v0.7 GATES PASSED!"
