#!/usr/bin/env bash
# Remote v0.5 Tier-1 (39/39) + 4-GPU same-boot ABBA parity matrix (zero-leak, env-driven).
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${MAGI2_REMOTE_HOST:?Set MAGI2_REMOTE_HOST=user@host}"
REMOTE_DIR="${MAGI2_REMOTE_DIR:?Set MAGI2_REMOTE_DIR=/path/to/magi2-workspace}"
VENV_ACTIVATE="${MAGI2_VENV_ACTIVATE:-$REMOTE_DIR/venv/bin/activate}"
MODELS_DIR="${MAGI2_MODELS_DIR:-$REMOTE_DIR/models/magi2-w4a8}"
PARITY_REF="${MAGI2_V05_PARITY_REF:-$REMOTE_DIR/v05_parity_ref.pt}"

SYNC_AND_BUILD_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --sync-and-build-only) SYNC_AND_BUILD_ONLY=1 ;;
    *) echo "[deploy_v05_test] Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

echo "[deploy_v05_test] host=$REMOTE_HOST dir=$REMOTE_DIR models=$MODELS_DIR parity_ref=$PARITY_REF"
printf -v Q_PARITY_REF '%q' "$PARITY_REF"

# Step 1: Sync source (exclude build artifacts, compiled shared objects & local credentials)
rsync -avz --exclude='__pycache__' --exclude='csrc/build_obj' --exclude='*.so' --exclude='*.o' \
  --exclude='.pe.env' --exclude='.git' --exclude='.gitignore' --exclude='run_1gpu_baseline.sh' \
  "$DIR/" "$REMOTE_HOST:$REMOTE_DIR/magi2_4gpu/"

_remote() {
  local cmd
  printf -v cmd \
    'set -eo pipefail; source %q; cd %q; export MAGI2_ROOT=%q; export MAGI2_MODELS_DIR=%q; export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}; export CUDA_DEVICE_ORDER=PCI_BUS_ID; export PYTORCH_ALLOC_CONF=expandable_segments:True; export "NCCL_ALGO=^NVLS" NCCL_NVLS_ENABLE=0 NCCL_CUMEM_ENABLE=0 NCCL_P2P_LEVEL=SYS; %s' \
    "$VENV_ACTIVATE" "$REMOTE_DIR" "$REMOTE_DIR" "$MODELS_DIR" "$REMOTE_DIR" "$*"
  printf -v qcmd '%q' "$cmd"
  ssh "$REMOTE_HOST" "bash -lc $qcmd"
}

# Step 2: Remote compile (strict zero-spill gate across all .cu files)
echo "[deploy_v05_test] Step 2: compile libmagi2_sm80.so (zero-spill gate)"
_remote 'bash magi2_4gpu/build_sm80_ext.sh'

# Step 3: Remote Tier-1 bit-exactness & microbenchmark gate (39/39 tests)
echo "[deploy_v05_test] Step 3: Tier-1 SM80 C++ kernel gate (tests [1]-[39])"
_remote 'python magi2_4gpu/test_sm80_ext.py'

if [ "$SYNC_AND_BUILD_ONLY" -eq 1 ]; then
  echo "[deploy_v05_test] --sync-and-build-only: stopping after Tier-1 gate."
  exit 0
fi

# Step 4: Same-boot 4-GPU 540p ABBA parity matrix (v0.5 ablation sequence 8A-8G)
echo "[deploy_v05_test] Step 4/8A_v04_ref: true v0.4.0 Tier-1 baseline reference (MOE_V31=1, v0.5 off)"
_remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=0 MAGI2_SPLIT_OUT=0 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=0 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --save-out $Q_PARITY_REF"

echo "[deploy_v05_test] Step 4/8D_split_out: v3.1 + Split-Out (MOE_GU_SIM64=0, BF16 A2A)"
_remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=0 MAGI2_SPLIT_OUT=1 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=0 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out $Q_PARITY_REF --min-cosine 0.995"

echo "[deploy_v05_test] Step 4/8C_v05_t1_default: v0.5.0 Tier-1 default (MOE_V31=1 MOE_V32=0 MOE_GU_SIM64=1 SPLIT_OUT=1 A2A_I8=0 A2A_FP8=0)"
_remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=1 MAGI2_SPLIT_OUT=1 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=0 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out $Q_PARITY_REF --min-cosine 0.995"

echo "[deploy_v05_test] Step 4/8K_v05_t1_async: 8C + async W_down unpack overlap (MOE_ASYNC_UNPACK=1)"
_remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=1 MAGI2_SPLIT_OUT=1 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_MOE_ASYNC_UNPACK=1 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=0 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out $Q_PARITY_REF --min-cosine 0.995"

echo "[deploy_v05_test] Step 4/8B0_optin_v32: opt-in MoE v3.2 2-pass INT8 Tmp_h (MOE_V32=1 MOE_GU_SIM64=0 SPLIT_OUT=1)"
_remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=1 MAGI2_MOE_GU_SIM64=0 MAGI2_SPLIT_OUT=1 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=0 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --compare-out $Q_PARITY_REF --min-cosine 0.995"

echo "[deploy_v05_test] Step 4/8G0_v04_t2_ref: v0.4.0 Tier-2 Sparse 0.92 baseline (SPLIT_OUT=0 MOE_GU_SIM64=0)"
_remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=0 MAGI2_SPLIT_OUT=0 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --sage-sparse --sage-top-p 0.92 --compare-out $Q_PARITY_REF --min-cosine 0.985"

echo "[deploy_v05_test] Step 4/8G1_v05_t2_default: v0.5.0 Tier-2 Sparse 0.92 (sim64_bf16 + Split-Out, exact BF16 A2A)"
_remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=1 MAGI2_SPLIT_OUT=1 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=0 MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --sage-sparse --sage-top-p 0.92 --compare-out $Q_PARITY_REF --min-cosine 0.985"

if [ "${RUN_OPTIN_A2A:-0}" = "1" ]; then
  echo "[deploy_v05_test] Step 4/8G2_optin_fp8: v0.5 Tier-2 Sparse 0.92 + cross-island FP8 A2A h2s (MAGI2_A2A_FP8=h2s, opt-in)"
  _remote "MAGI2_MOE_V2=0 MAGI2_MOE_V3=0 MAGI2_MOE_V31=1 MAGI2_MOE_V32=0 MAGI2_MOE_GU_SIM64=1 MAGI2_SPLIT_OUT=1 MAGI2_A2A_I8=0 MAGI2_A2A_FP8=h2s MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_SPLIT_PROJ=qkv MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_SAGE_STEP_SCHEDULE=0 torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py --models-root \"\$MAGI2_MODELS_DIR\" --epb 32 --sage-sparse --sage-top-p 0.92 --compare-out $Q_PARITY_REF --min-cosine 0.985"
fi

echo "[deploy_v05_test] ALL v0.5 GATES PASSED!"
