#!/usr/bin/env bash
# Remote v0.3 Tier-1 (29/29) + 4-GPU same-boot ABBA parity matrix (zero-leak, env-driven).
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${MAGI2_REMOTE_HOST:?Set MAGI2_REMOTE_HOST=user@host}"
REMOTE_DIR="${MAGI2_REMOTE_DIR:?Set MAGI2_REMOTE_DIR=/path/to/magi2-workspace}"
VENV_ACTIVATE="${MAGI2_VENV_ACTIVATE:-$REMOTE_DIR/venv/bin/activate}"
MODELS_DIR="${MAGI2_MODELS_DIR:-$REMOTE_DIR/models/magi2-w4a8}"
PARITY_REF="$REMOTE_DIR/v03_parity_ref.pt"

SYNC_AND_BUILD_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --sync-and-build-only) SYNC_AND_BUILD_ONLY=1 ;;
    *) echo "[deploy_v03_test] Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

echo "[deploy_v03_test] host=$REMOTE_HOST dir=$REMOTE_DIR models=$MODELS_DIR parity_ref=$PARITY_REF"

# Step 1: Sync source (exclude build artifacts, compiled shared objects & local credentials)
rsync -avz --exclude='__pycache__' --exclude='csrc/build_obj' --exclude='*.so' \
  --exclude='.pe.env' --exclude='.git' --exclude='.gitignore' --exclude='run_1gpu_baseline.sh' \
  "$DIR/" "$REMOTE_HOST:$REMOTE_DIR/magi2_4gpu/"

_remote() {
  local cmd
  printf -v cmd \
    'set -eo pipefail; source %q; cd %q; export MAGI2_ROOT=%q; export MAGI2_MODELS_DIR=%q; export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}; export CUDA_DEVICE_ORDER=PCI_BUS_ID; export PYTORCH_ALLOC_CONF=expandable_segments:True; export "NCCL_ALGO=^NVLS" NCCL_NVLS_ENABLE=0 NCCL_CUMEM_ENABLE=0 NCCL_P2P_LEVEL=SYS; %s' \
    "$VENV_ACTIVATE" "$REMOTE_DIR" "$REMOTE_DIR" "$MODELS_DIR" "$REMOTE_DIR" "$*"
  ssh "$REMOTE_HOST" bash -lc "$cmd"
}

# Step 1 (cont.): Remote compile (strict zero-spill gate across all 3 .cu files)
echo "[deploy_v03_test] Step 1: compile libmagi2_sm80.so (zero-spill gate)"
_remote 'bash magi2_4gpu/build_sm80_ext.sh'

# Step 2: Remote Tier-1 bit-exactness & microbenchmark gate (29/29 tests)
echo "[deploy_v03_test] Step 2: Tier-1 SM80 C++ kernel gate (tests [1]-[26])"
_remote 'python magi2_4gpu/test_sm80_ext.py'

if [ "$SYNC_AND_BUILD_ONLY" -eq 1 ]; then
  echo "[deploy_v03_test] --sync-and-build-only: stopping after Tier-1 gate."
  exit 0
fi

# Step 5: Incremental 4-GPU same-boot ABBA parity matrix (v0.3 Tier 1 -> Tier 2)
echo "[deploy_v03_test] Step 5A: v0.2 4D reference"
_remote "MAGI2_SAGE_V4=0 MAGI2_MOE_V2=0 MAGI2_ATTN_4CHUNK=0 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 MAGI2_W4A16_CPP=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --save-out '$PARITY_REF'"

echo "[deploy_v03_test] Step 5B: +2-CTA Sage-2 v4"
_remote "MAGI2_SAGE_V4=1 MAGI2_MOE_V2=0 MAGI2_ATTN_4CHUNK=0 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 MAGI2_W4A16_CPP=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out '$PARITY_REF' --min-cosine 0.995"

echo "[deploy_v03_test] Step 5C: +Fused MoE v2.1 (opt-in MAGI2_MOE_V2=1 ablation, BM=128xBN=256, epb=32)"
_remote "MAGI2_SAGE_V4=1 MAGI2_MOE_V2=1 MAGI2_ATTN_4CHUNK=0 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 MAGI2_W4A16_CPP=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out '$PARITY_REF' --min-cosine 0.995"

echo "[deploy_v03_test] Step 5D: +4-Chunk Attn + Fast W4A16 (full lossless v0.3 Tier 1)"
_remote "MAGI2_SAGE_V4=1 MAGI2_MOE_V2=0 MAGI2_ATTN_4CHUNK=1 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=0 MAGI2_W4A16_CPP=1 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out '$PARITY_REF' --min-cosine 0.995"

echo "[deploy_v03_test] Step 5E: +Cross-Island FP8 H2S A2A"
_remote "MAGI2_SAGE_V4=1 MAGI2_MOE_V2=0 MAGI2_ATTN_4CHUNK=1 MAGI2_A2A_FP8=h2s MAGI2_SAGE_SPARSE=0 MAGI2_W4A16_CPP=1 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out '$PARITY_REF' --min-cosine 0.995"

echo "[deploy_v03_test] Step 5F: +Native Block-Sparse Sage-2 (top_p=0.92)"
_remote "MAGI2_SAGE_V4=1 MAGI2_MOE_V2=0 MAGI2_ATTN_4CHUNK=1 MAGI2_A2A_FP8=0 MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_W4A16_CPP=1 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out '$PARITY_REF' --min-cosine 0.985"

echo "[deploy_v03_test] ALL v0.3 GATES PASSED!"
