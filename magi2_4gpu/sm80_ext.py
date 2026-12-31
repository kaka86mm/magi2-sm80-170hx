"""Python ctypes wrapper for libmagi2_sm80.so (Zero-Spill SM80 CUDA C++ Kernels & Dual-Island A2A)."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor

_LIB: Optional[ctypes.CDLL] = None
_LUT_INIT_DEVS: set[int] = set()
_POOL_BY_DEV: dict[int, int] = {}
_A2A_HANDLE: Optional[int] = None


def sm80_cpp_enabled() -> bool:
    """Runtime A/B switch: set MAGI2_SM80_CPP=0 to compare cleanly against pure Triton/NCCL."""
    val = os.environ.get("MAGI2_SM80_CPP", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def sm80_a2a_enabled() -> bool:
    """Runtime switch for Dual-Island DMA all_to_all (default on when SM80 C++ is on)."""
    if not sm80_cpp_enabled():
        return False
    val = os.environ.get("MAGI2_SM80_A2A", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _env_flag(name: str, default: str) -> bool:
    if not sm80_cpp_enabled():
        return False
    raw = os.environ.get(name)
    val = (raw if (raw is not None and raw.strip() != "") else default).strip().lower()
    return val not in ("0", "false", "no", "off")


def sm80_pipe_a2a_enabled() -> bool:
    """Runtime switch: Track A 2-chunk Attention + 4-head MoE compute-comm overlap pipeline."""
    return _env_flag("MAGI2_PIPE_A2A", "1")


def sm80_moe_int8_enabled() -> bool:
    """Runtime switch: Track B1 fused W4A8 INT8 MoE engine (default ON in v0.2; set MAGI2_MOE_INT8=0 for BF16 MoE)."""
    return _env_flag("MAGI2_MOE_INT8", "1")


def sm80_sage_attn_enabled() -> bool:
    """Runtime switch: Track B2 SM80 u8xs8 SageAttention-2 H8 backend (default ON in v0.2; set MAGI2_SAGE_ATTN=0 for Flash H8)."""
    return _env_flag("MAGI2_SAGE_ATTN", "1")


def sm80_vram_cache_enabled() -> bool:
    """Runtime switch: VRAM-resident First-Block Cache requiring conservative headroom (3x block + 3.5 GiB free)."""
    return _env_flag("MAGI2_VRAM_CACHE", "1")


# --- v0.3 runtime toggles ---

def sm80_sage_v4_enabled() -> bool:
    """Runtime switch: v0.3 SageAttention-2 v4 (2-CTA BM=64xBN=128 dense / 3-CTA BN=64 sparse + packed-QKV)."""
    return _env_flag("MAGI2_SAGE_V4", "1")


def sm80_sage_sparse_enabled() -> bool:
    """Runtime switch: native block-sparse SpargeAttn mask inside SageAttention v4."""
    return _env_flag("MAGI2_SAGE_SPARSE", "0")


def sm80_sage_top_p() -> float:
    """SpargeAttn top-p probability mass (clamped to (0.0, 1.0], fallback 0.92)."""
    try:
        val = float(os.environ.get("MAGI2_SAGE_TOP_P", "0.92").strip())
    except (TypeError, ValueError):
        return 0.92
    if not math.isfinite(val):
        return 0.92
    return min(1.0, max(1e-6, val))


def sm80_sage_local_radius() -> int:
    """Number of always-attended local KV blocks in block-sparse SageAttention v4 (>= 0)."""
    try:
        val = int(os.environ.get("MAGI2_SAGE_LOCAL_RADIUS", "16").strip())
    except (TypeError, ValueError):
        return 16
    return max(0, val)


def sm80_moe_v2_enabled() -> bool:
    """Runtime switch: v0.3 single-pass fused INT8 v2 MoE (opt-in; default OFF).
    Hardware ABBA on 4x 170HX proves v0.2's 2-CTA/SM 64x256 W_down (334 TOPS, 126 regs) +
    128x128 W_gate_up strictly beats per-256-group INT8 v2."""
    return _env_flag("MAGI2_MOE_V2", "0")


def sm80_attn_4chunk_enabled() -> bool:
    """Runtime switch: v0.3 4-chunk attention compute-comm pipeline."""
    return _env_flag("MAGI2_ATTN_4CHUNK", "1")


def sm80_a2a_fp8_mode() -> str:
    """v0.3 cross-island FP8 E4M3 DualIslandA2A mode: 'off' (default), 'h2s' (linear outputs only), or 'all'."""
    if not sm80_a2a_enabled():
        return "off"
    val = os.environ.get("MAGI2_A2A_FP8", "0").strip().lower()
    if val in ("0", "", "false", "no", "off"):
        return "off"
    if val in ("all", "both", "full"):
        return "all"
    # Default when MAGI2_A2A_FP8=1 or 'h2s': compress H2S linear outputs only so Top-8 MoE routing
    # and QK softmax inputs remain exact BF16.
    return "h2s"


def sm80_a2a_fp8_enabled() -> bool:
    """Runtime switch: True when MAGI2_A2A_FP8 is 'h2s'/'1' or 'all'."""
    return sm80_a2a_fp8_mode() != "off"


def sm80_cache_i8_vram_enabled() -> bool:
    """Runtime switch: v0.3 INT8 VRAM First-Block Cache + TaylorSeer residuals."""
    return _env_flag("MAGI2_CACHE_I8_VRAM", "1")


def sm80_w4a16_cpp_enabled() -> bool:
    """Runtime switch: v0.3 zero-copy C++ W4A16 rotated BF16 linear."""
    return _env_flag("MAGI2_W4A16_CPP", "1")


# --- v0.4 runtime toggles ---

def sm80_moe_v3_enabled() -> bool:
    """Runtime switch: experimental v0.4 Track D1 BM=64 2-stage grp256 INT8 MoE v3 (opt-in; default OFF)."""
    return _env_flag("MAGI2_MOE_V3", "0")


def sm80_moe_v31_enabled() -> bool:
    """Runtime switch: v0.4.0 default ON 3-stage 2-CTA/SM champion-tile fused gather + coalesced uint4
    writeback + coalesced FP32 scatter (MAGI2_MOE_V31=0 -> classic v0.2)."""
    return _env_flag("MAGI2_MOE_V31", "1")


def sm80_moe_v3_gpu_plan_enabled() -> bool:
    """Runtime switch: v0.4 Track D1 zero-host-sync GPU batch-plan slicing for MoE v3 (default ON)."""
    return _env_flag("MAGI2_MOE_V3_GPU_PLAN", "1")


def sm80_moe_v3_down_tile_mode() -> int:
    """Runtime switch: v0.4 Track D1 W_down tile mode for MoE v3: 0=auto/32x256, 1=force 32x256, 2=force 64x128."""
    if not sm80_cpp_enabled():
        return 0
    raw = os.environ.get("MAGI2_MOE_V3_DOWN_TILE", "0").strip()
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return 0
    return val if val in (0, 1, 2) else 0


def sm80_split_proj_mode() -> str:
    """v0.4 Track D3 split-projection mode: 'qkv' (default: attention.linear_qkv only), 'all' (+ mlp.split_linear), or 'off'."""
    if not sm80_cpp_enabled():
        return "off"
    val = os.environ.get("MAGI2_SPLIT_PROJ", "qkv").strip().lower()
    if val in ("0", "", "false", "no", "off"):
        return "off"
    if val in ("all", "both", "full"):
        return "all"
    # '1', 'true', 'qkv': split W_qkv only (keeps W_split fused so aux_s shared FFN overlaps Head 0 DMA without fighting moe_route).
    return "qkv"


def sm80_split_proj_enabled() -> bool:
    """Runtime switch: True when MAGI2_SPLIT_PROJ is active ('qkv' or 'all')."""
    return sm80_split_proj_mode() != "off"


# --- v0.5 runtime toggles ---

def sm80_a2a_i8_mode() -> str:
    """v0.5 cross-island INT8 grp128 DualIslandA2A mode: 'off' (default), 'h2s', or 'all'."""
    if not sm80_a2a_enabled():
        return "off"
    val = os.environ.get("MAGI2_A2A_I8", "off").strip().lower()
    if val in ("0", "", "false", "no", "off"):
        return "off"
    if val in ("all", "both", "full"):
        return "all"
    return "h2s"


def sm80_split_out_enabled() -> bool:
    """Runtime switch: v0.5 zero-extra-VRAM tail-split linear_proj / merge_linear (default ON)."""
    return _env_flag("MAGI2_SPLIT_OUT", "1")


def sm80_moe_v32_enabled() -> bool:
    """Runtime switch: v0.5 INT8-staged MoE v3.2 gate/up+FWHT (default OFF: opt-in -96 MiB VRAM)."""
    return _env_flag("MAGI2_MOE_V32", "0")


def sm80_moe_gu_sim64_enabled() -> bool:
    """Runtime switch: v0.5 1-pass simultaneous Gate+Up BN=64+64 (v3.1 mode=2 BF16 / v3.2 mode=1 INT8; default ON)."""
    return _env_flag("MAGI2_MOE_GU_SIM64", "1")


def sm80_moe_async_unpack_enabled() -> bool:
    """Runtime switch: v0.6 Ping-Pong Async W_gu/W_dn Unpack on dedicated _unpack_stream (default ON)."""
    return _env_flag("MAGI2_MOE_ASYNC_UNPACK", "1")


def sm80_sage_step_schedule_enabled() -> bool:
    """Runtime switch: v0.5 opt-in step-adaptive sparse schedule after warmup (default OFF)."""
    return _env_flag("MAGI2_SAGE_STEP_SCHEDULE", "0")


# --- v0.6 runtime toggles ---

def sm80_a2a_fp8_mixed_mode() -> str:
    """v0.6 Track F1 modality-aware mixed-precision cross-island A2A: 'off', 'h2s', or 'all'."""
    if not sm80_a2a_enabled():
        return "off"
    val = os.environ.get("MAGI2_A2A_FP8_MIXED", "off").strip().lower()
    if val in ("0", "", "false", "no", "off"):
        return "off"
    if val in ("all", "both", "full"):
        return "all"
    return "h2s"


def sm80_single_slot_offload_enabled() -> bool:
    """v0.6 Track F2 pure-PyTorch single-slot persistent offload buffer toggle (NOT gated on SM80_CPP)."""
    raw = os.environ.get("MAGI2_SINGLE_SLOT_OFFLOAD", "1")
    val = (raw if (raw is not None and raw.strip() != "") else "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def sm80_moe_w4_fused_enabled() -> bool:
    """v0.6 Track F3 fused on-the-fly W4A8 MoE engine toggle (default OFF)."""
    return _env_flag("MAGI2_MOE_W4_FUSED", "0")


def sm80_w4a8_cpp_enabled() -> bool:
    """v0.6 Track F4 native SM80 W4A8 INT8 dense linear toggle (default OFF)."""
    return _env_flag("MAGI2_W4A8_CPP", "0")


def sm80_sage_mask_reuse_enabled() -> bool:
    """v0.6 Track F5b cross-step sparse block-mask reuse toggle (default OFF)."""
    return _env_flag("MAGI2_SAGE_MASK_REUSE", "0")


def sm80_sage_mask_reuse_interval() -> int:
    """v0.6 Track F5b mask refresh interval in denoise steps (default 2, clamped >= 1)."""
    try:
        val = int(os.environ.get("MAGI2_SAGE_MASK_REUSE_INTERVAL", "2").strip())
    except (TypeError, ValueError):
        return 2
    return max(1, val)


def sm80_sage_mask_reuse_start() -> int:
    """v0.6 Track F5b first denoise step to start saving block masks (default 2, clamped >= 0)."""
    try:
        val = int(os.environ.get("MAGI2_SAGE_MASK_REUSE_START", "2").strip())
    except (TypeError, ValueError):
        return 2
    return max(0, val)


# --- v0.7 runtime toggles ---

def sm80_sage_layer_schedule_enabled() -> bool:
    """v0.7 Track G2 layer-adaptive 2D block-sparse schedule toggle (default OFF)."""
    return _env_flag("MAGI2_SAGE_LAYER_SCHEDULE", "0")


def sm80_cache_consec_scale() -> float:
    """v0.7 Track G1 env override for consecutive-skip drift threshold multiplier (default 0.0 = preset)."""
    try:
        val = float(os.environ.get("MAGI2_CACHE_CONSEC_SCALE", "0.0").strip())
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(val, 4.0)


def sm80_cache_audio_ratio() -> float:
    """v0.7 Track G1 env override for audio drift threshold as v_thr ratio (default 0.0 = preset)."""
    try:
        val = float(os.environ.get("MAGI2_CACHE_AUDIO_RATIO", "0.0").strip())
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(val, 3.0)


def get_lib() -> Optional[ctypes.CDLL]:
    global _LIB
    if not sm80_cpp_enabled():
        return None
    if _LIB is not None:
        return _LIB
    so_path = Path(__file__).resolve().parent / "libmagi2_sm80.so"
    if not so_path.is_file():
        return None
    lib = ctypes.CDLL(str(so_path))

    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_sz = ctypes.c_size_t
    c_f = ctypes.c_float

    lib.magi2_sm80_init_lut.argtypes = [c_i]

    lib.magi2_a2a_create.argtypes = [c_i, c_i, ctypes.c_char_p]
    lib.magi2_a2a_create.restype = c_vp
    lib.magi2_a2a_run.argtypes = [c_vp, c_vp, c_vp, c_sz, c_vp]
    lib.magi2_a2a_destroy.argtypes = [c_vp]

    lib.magi2_cublas_pool_create.argtypes = [c_i]
    lib.magi2_cublas_pool_create.restype = c_vp
    lib.magi2_cublas_pool_destroy.argtypes = [c_vp]
    lib.magi2_moe_gemm_4stream.argtypes = [c_vp, c_vp, c_vp, c_vp, ctypes.POINTER(ctypes.c_int32), c_i, c_i, c_i, c_vp]

    lib.magi2_unpack_w4a8_indexed.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib.magi2_swiglu7_fwht256.argtypes = [c_vp, c_vp, c_i, c_i, c_vp]
    lib.magi2_fwht256_strided.argtypes = [c_vp, c_vp, c_i, c_i, c_i64, c_vp]
    lib.magi2_gather_rows_u4.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_vp]
    lib.magi2_weighted_scatter_add_u4.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i64, c_vp]
    lib.magi2_mhc_rmsnorm_proj.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp]
    lib.magi2_rms_norm_modality.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_f, c_vp]
    lib.magi2_qk_norm_invperm_rope_d128.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_f, c_vp
    ]
    lib.magi2_pack_qkv_s2h.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib.magi2_unpack_qkv_hnd.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib.magi2_unpack_qkv_shd.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib.magi2_flash_sink_rescale.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.magi2_h2s_perm_sigmoid_gate.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
    lib.magi2_moe_route_exact.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_f, c_vp
    ]

    # --- v0.2 Track A/B bindings ---
    try:
        lib.magi2_moe_int8_init_lut.argtypes = [c_i]
        lib.magi2_a2a_run_async.argtypes = [c_vp, c_vp, c_vp, c_sz, c_vp, c_i]
        lib.magi2_a2a_wait.argtypes = [c_vp, c_vp, c_i]
        lib.magi2_linear_2part_bf16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp
        ]
        lib.magi2_gather_rows_i32.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_vp]
        lib.magi2_weighted_scatter_add_i32.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i64, c_vp]
        lib.magi2_f32_to_bf16_u4.argtypes = [c_vp, c_vp, c_i64, c_vp]
        lib.magi2_moe_count_and_perm_e256.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp
        ]
        lib.magi2_moe_extract_head_s2h.argtypes = [c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
        lib.magi2_moe_insert_head_h2s.argtypes = [c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
        lib.magi2_transpose_s2h_u4.argtypes = [c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
        lib.magi2_transpose_h2s_u4.argtypes = [c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
        lib.magi2_mhc_sinkhorn20_n4.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_f, c_vp]
        lib.magi2_mhc_pre_mix_n4.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_vp]
        lib.magi2_mhc_pre_mix_rmsnorm_n4.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_f, c_vp
        ]
        lib.magi2_mhc_post_n4_inplace.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp]
        lib.magi2_qkv_norm_rope_pack_s2h_chunk.argtypes = (
            [c_vp] * 6 + [c_i] * 11 + [c_f] * 2 + [c_vp]
        )
        lib.magi2_h2s_perm_sigmoid_gate_chunk.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp
        ]
        lib.magi2_moe_route_exact_1head.argtypes = [c_vp] * 9 + [c_i] * 3 + [c_f, c_vp]
        lib.magi2_unpack_w4a8_to_i8.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp
        ]
        lib.magi2_fwht256_to_i8_blk256.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i64, c_vp]
        lib.magi2_gather_rows_i8_blk256.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp]
        lib.magi2_moe_gate_up_swiglu_fwht_i8.argtypes = (
            [c_vp] * 6 + [c_i] + [c_vp] * 3 + [c_i] * 3 + [c_vp]
        )
        lib.magi2_moe_down_i8_blk256.argtypes = (
            [c_vp] * 6 + [c_i] + [c_vp] + [c_i] * 3 + [c_vp]
        )
        lib.magi2_sage_attn_ws_bytes.argtypes = [c_i, c_i, c_i]
        lib.magi2_sage_attn_ws_bytes.restype = c_sz
        lib.magi2_sage_attn_d128.argtypes = (
            [c_vp] * 6 + [c_sz] + [c_i] * 5 + [c_f, c_vp]
        )
    except AttributeError as exc:
        raise RuntimeError(
            "Stale libmagi2_sm80.so missing v0.2 symbols; "
            "rebuild with bash magi2_4gpu/build_sm80_ext.sh"
        ) from exc

    # --- v0.3 Track C1/C2/C3/C4 bindings ---
    try:
        lib.magi2_a2a_run_fp8.argtypes = [c_vp, c_vp, c_vp, c_sz, c_vp]
        lib.magi2_a2a_run_async_fp8.argtypes = [c_vp, c_vp, c_vp, c_sz, c_vp, c_i]
        lib.magi2_bf16_to_fp8_grp128.argtypes = [c_vp, c_vp, c_vp, c_i64, c_vp]
        lib.magi2_fp8_to_bf16_grp128.argtypes = [c_vp, c_vp, c_vp, c_i64, c_vp]
        lib.magi2_w4a16_linear_bf16.argtypes = [c_vp] * 9 + [c_i] * 4 + [c_vp]
        lib.magi2_moe_build_batch_plan_gpu.argtypes = (
            [c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_vp, c_vp, c_vp, c_vp]
        )
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v2.argtypes = (
            [c_vp] * 6 + [c_i, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp]
        )
        lib.magi2_moe_down_i8_grp256.argtypes = (
            [c_vp] * 6 + [c_i, c_vp, c_vp, c_i, c_i, c_i, c_vp]
        )
        lib.magi2_sage_attn_v4_ws_bytes.argtypes = [c_i, c_i, c_i, c_i]
        lib.magi2_sage_attn_v4_ws_bytes.restype = c_sz
        lib.magi2_sage_attn_v4_d128.argtypes = (
            [c_vp] * 6 + [c_sz] + [c_i] * 5 + [c_f, c_f, c_i, c_i, c_vp]
        )
        lib.magi2_sage_attn_from_packed_qkv_d128.argtypes = (
            [c_vp] * 4 + [c_sz] + [c_i] * 6 + [c_f, c_f, c_i, c_i, c_vp]
        )
        lib.magi2_cache_quant_bf16_to_i8.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_vp]
        lib.magi2_cache_rel_l1_i8.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp]
        lib.magi2_cache_sub_to_i8.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp]
        lib.magi2_cache_taylor_add_i8_inplace.argtypes = (
            [c_vp, c_vp, c_vp, c_f, c_vp, c_vp, c_f, c_vp, c_vp, c_f, c_i, c_i, c_vp]
        )
    except AttributeError as exc:
        raise RuntimeError(
            "Stale libmagi2_sm80.so missing v0.3 symbols; "
            "rebuild with bash magi2_4gpu/build_sm80_ext.sh"
        ) from exc

    # --- v0.4 Track D1 bindings (GPU batch plan v2 + 2-CTA fused MoE v3) ---
    try:
        lib.magi2_moe_build_batch_plan_gpu_v2.argtypes = (
            [c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_vp, c_vp, c_vp, c_vp, c_vp]
        )
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v3.argtypes = (
            [c_vp] * 8 + [c_i] + [c_vp] * 3 + [c_i] * 3 + [c_vp]
        )
        lib.magi2_moe_down_scatter_i8_v3.argtypes = (
            [c_vp] * 6 + [c_i] + [c_vp] * 5 + [c_i64] + [c_i] * 4 + [c_vp]
        )
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v31.argtypes = (
            [c_vp] * 7 + [c_i] + [c_vp] * 3 + [c_i] * 3 + [c_vp]
        )
        lib.magi2_moe_down_scatter_i8_64x256_pertok.argtypes = (
            [c_vp] * 6 + [c_i] + [c_vp] * 3 + [c_i64] + [c_i] * 3 + [c_vp]
        )
    except AttributeError as exc:
        raise RuntimeError(
            "Stale libmagi2_sm80.so missing v0.4 symbols; "
            "rebuild with bash magi2_4gpu/build_sm80_ext.sh"
        ) from exc

    # --- v0.5 Track E1/E2 bindings (INT8 A2A, strided H2S gate, MoE v3.2) ---
    try:
        lib.magi2_a2a_run_i8.argtypes = [c_vp, c_vp, c_vp, c_sz, c_vp]
        lib.magi2_a2a_run_async_i8.argtypes = [c_vp, c_vp, c_vp, c_sz, c_vp, c_i]
        lib.magi2_bf16_to_i8_grp128.argtypes = [c_vp, c_vp, c_vp, c_i64, c_vp]
        lib.magi2_i8_to_bf16_grp128.argtypes = [c_vp, c_vp, c_vp, c_i64, c_vp]
        lib.magi2_h2s_perm_sigmoid_gate_chunk_strided.argtypes = (
            [c_vp] * 4 + [c_i] * 8 + [c_vp]
        )
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v32.argtypes = (
            [c_vp] * 7 + [c_i] + [c_vp] * 4 + [c_i] * 4 + [c_vp]
        )
    except AttributeError as exc:
        raise RuntimeError(
            "Stale libmagi2_sm80.so missing v0.5 symbols; "
            "rebuild with bash magi2_4gpu/build_sm80_ext.sh"
        ) from exc

    # --- v0.6 Track F1/F3/F4/F5b bindings ---
    try:
        lib.magi2_a2a_run_fp8_mixed.argtypes = [c_vp, c_vp, c_vp, c_sz] + [c_sz] * 8 + [c_i, c_vp]
        lib.magi2_a2a_run_async_fp8_mixed.argtypes = [c_vp, c_vp, c_vp, c_sz] + [c_sz] * 8 + [c_i, c_vp, c_i]
        lib.magi2_moe_gate_up_swiglu_fwht_w4_sim64.argtypes = [c_vp] * 9 + [c_i] + [c_vp] * 3 + [c_i] * 3 + [c_vp]
        lib.magi2_moe_down_scatter_w4_64x256_pertok.argtypes = [c_vp] * 8 + [c_i] + [c_vp] * 3 + [c_i64] + [c_i] * 3 + [c_vp]
        lib.magi2_w4a8_linear_i8_bf16.argtypes = [c_vp] * 8 + [c_i] * 5 + [c_f, c_vp]
        lib.magi2_sage_attn_v4_mask_bytes.argtypes = [c_i, c_i]
        lib.magi2_sage_attn_v4_mask_bytes.restype = c_sz
        lib.magi2_sage_attn_from_packed_qkv_d128_v2.argtypes = [c_vp] * 4 + [c_sz, c_vp, c_sz] + [c_i] * 7 + [c_f, c_f, c_i, c_i, c_vp]
    except AttributeError as exc:
        raise RuntimeError(
            "Stale libmagi2_sm80.so missing v0.6 symbols; "
            "rebuild with bash magi2_4gpu/build_sm80_ext.sh"
        ) from exc

    _LIB = lib
    return _LIB


def _stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def ensure_lut_init(device: torch.device) -> bool:
    lib = get_lib()
    if lib is None or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _LUT_INIT_DEVS:
        # magi2_sm80_init_lut already initializes the MoE INT8 LUT in its TU.
        lib.magi2_sm80_init_lut(int(idx))
        _LUT_INIT_DEVS.add(idx)
    return True


def get_cublas_pool(device: torch.device) -> Optional[int]:
    lib = get_lib()
    if lib is None or device.type != "cuda":
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _POOL_BY_DEV.get(idx)
    if pool is None:
        pool = lib.magi2_cublas_pool_create(int(idx))
        _POOL_BY_DEV[idx] = pool
    return pool


def init_dual_island_a2a(rank: int, world_size: int, device: torch.device, session_id: str) -> bool:
    global _A2A_HANDLE
    if _A2A_HANDLE is not None:
        return True
    if world_size != 4 or not sm80_a2a_enabled():
        return False
    lib = get_lib()
    if lib is None or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    h = lib.magi2_a2a_create(int(rank), int(idx), session_id.encode("utf-8"))
    if h:
        _A2A_HANDLE = int(h)
        return True
    return False


def get_a2a_handle() -> Optional[int]:
    return _A2A_HANDLE


def _validate_a2a_tensors(send: Tensor, recv: Tensor) -> None:
    if not (send.is_cuda and recv.is_cuda):
        raise ValueError("dual_island_all_to_all requires CUDA send and recv tensors")
    if send.device != recv.device:
        raise ValueError(
            f"dual_island_all_to_all device mismatch: send={send.device} recv={recv.device}"
        )
    if not (send.is_contiguous() and recv.is_contiguous()):
        raise ValueError("dual_island_all_to_all requires contiguous send and recv tensors")
    if send.nbytes != recv.nbytes:
        raise ValueError(
            f"dual_island_all_to_all size mismatch: send={send.nbytes} recv={recv.nbytes}"
        )


def dual_island_all_to_all(recv: Tensor, send: Tensor) -> bool:
    _validate_a2a_tensors(send, recv)
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    if q_bytes == 0:
        return True
    lib.magi2_a2a_run(h, send.data_ptr(), recv.data_ptr(), q_bytes, _stream_ptr(send.device))
    return True


def dual_island_all_to_all_async(recv: Tensor, send: Tensor, slot_id: int) -> bool:
    """Enqueue async Dual-Island A2A on internal high-priority s_comm stream (slot_id in 0..7)."""
    _validate_a2a_tensors(send, recv)
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    # Always enqueue (even q_bytes == 0) so C++ records ev_done[slot_id] and waiters never see a stale event.
    lib.magi2_a2a_run_async(
        h, send.data_ptr(), recv.data_ptr(), q_bytes, _stream_ptr(send.device), int(slot_id)
    )
    return True


def dual_island_all_to_all_fp8(recv: Tensor, send: Tensor) -> bool:
    """v0.3 cross-island FP8 E4M3 compressed Dual-Island A2A (q_bytes must be a multiple of 256)."""
    _validate_a2a_tensors(send, recv)
    if send.dtype != torch.bfloat16 or recv.dtype != torch.bfloat16:
        return False
    ensure_lut_init(send.device)
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    if q_bytes % 256 != 0:
        return False
    if q_bytes == 0:
        return True
    lib.magi2_a2a_run_fp8(h, send.data_ptr(), recv.data_ptr(), q_bytes, _stream_ptr(send.device))
    return True


def dual_island_all_to_all_async_fp8(recv: Tensor, send: Tensor, slot_id: int) -> bool:
    """v0.3 async cross-island FP8 E4M3 compressed Dual-Island A2A (slot_id in 0..7)."""
    _validate_a2a_tensors(send, recv)
    if not (0 <= int(slot_id) < 8):
        raise ValueError(f"dual_island_all_to_all_async_fp8 slot_id {slot_id} out of range 0..7")
    if send.dtype != torch.bfloat16 or recv.dtype != torch.bfloat16:
        return False
    ensure_lut_init(send.device)
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    if q_bytes % 256 != 0:
        return False
    # Always enqueue (even q_bytes == 0) so C++ records ev_done[slot_id] and waiters never see a stale event.
    lib.magi2_a2a_run_async_fp8(
        h, send.data_ptr(), recv.data_ptr(), q_bytes, _stream_ptr(send.device), int(slot_id)
    )
    return True


def dual_island_all_to_all_i8(recv: Tensor, send: Tensor) -> bool:
    """v0.5 cross-island INT8 grp128 compressed Dual-Island A2A (q_bytes must be a multiple of 256)."""
    _validate_a2a_tensors(send, recv)
    if send.dtype != torch.bfloat16 or recv.dtype != torch.bfloat16:
        return False
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    if q_bytes % 256 != 0:
        return False
    if q_bytes == 0:
        return True
    lib.magi2_a2a_run_i8(h, send.data_ptr(), recv.data_ptr(), q_bytes, _stream_ptr(send.device))
    return True


def dual_island_all_to_all_async_i8(recv: Tensor, send: Tensor, slot_id: int) -> bool:
    """v0.5 async cross-island INT8 grp128 compressed Dual-Island A2A (slot_id in 0..7)."""
    _validate_a2a_tensors(send, recv)
    if not (0 <= int(slot_id) < 8):
        raise ValueError(f"dual_island_all_to_all_async_i8 slot_id {slot_id} out of range 0..7")
    if send.dtype != torch.bfloat16 or recv.dtype != torch.bfloat16:
        return False
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    if q_bytes % 256 != 0:
        return False
    # Always enqueue (even q_bytes == 0) so C++ records ev_done[slot_id] and waiters never see a stale event.
    lib.magi2_a2a_run_async_i8(
        h, send.data_ptr(), recv.data_ptr(), q_bytes, _stream_ptr(send.device), int(slot_id)
    )
    return True


def dual_island_all_to_all_wait(slot_id: int, device: torch.device) -> None:
    """Make the current stream wait for an async Dual-Island A2A slot."""
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None or device.type != "cuda":
        return
    lib.magi2_a2a_wait(h, _stream_ptr(device), int(slot_id))


def shutdown_sm80_ext() -> None:
    global _A2A_HANDLE
    lib = _LIB
    if lib is None:
        return
    if _A2A_HANDLE:
        lib.magi2_a2a_destroy(_A2A_HANDLE)
        _A2A_HANDLE = None
    for idx, pool in list(_POOL_BY_DEV.items()):
        if pool:
            lib.magi2_cublas_pool_destroy(pool)
    _POOL_BY_DEV.clear()


# --- High-level typed kernel wrappers ---

def _require_buf(
    buf: Tensor, min_numel: int, dtype: torch.dtype, name: str, *, device: Optional[torch.device] = None
) -> None:
    assert buf.numel() >= min_numel, f"{name} numel {buf.numel()} < required {min_numel}"
    assert buf.dtype == dtype, f"{name} dtype {buf.dtype} != {dtype}"
    assert buf.is_contiguous(), f"{name} must be contiguous"
    if device is not None:
        assert buf.device == device, f"{name} device {buf.device} != {device}"


def unpack_w4a8_indexed_cpp(
    q_bank: Tensor,
    sr_bank: Tensor,
    sc_bank: Tensor,
    cb: Tensor,
    expert_ids: Tensor,
    *,
    out_buf: Optional[Tensor] = None,
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    ensure_lut_init(q_bank.device)
    if expert_ids.dtype != torch.int32 or not expert_ids.is_contiguous():
        expert_ids = expert_ids.to(torch.int32).contiguous()
    b_act = int(expert_ids.numel())
    n_dim = int(q_bank.shape[1])
    k_half = int(q_bank.shape[2])
    n_groups = int(sr_bank.shape[2])
    k_dim = k_half * 2
    if out_buf is not None:
        _require_buf(out_buf, b_act * n_dim * k_dim, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: b_act * n_dim * k_dim].view(b_act, n_dim, k_dim)
    else:
        out = torch.empty((b_act, n_dim, k_dim), dtype=torch.bfloat16, device=q_bank.device)
    if b_act > 0:
        lib.magi2_unpack_w4a8_indexed(
            q_bank.data_ptr(),
            sr_bank.data_ptr(),
            sc_bank.data_ptr(),
            cb.data_ptr(),
            expert_ids.data_ptr(),
            out.data_ptr(),
            b_act,
            n_dim,
            k_half,
            n_groups,
            _stream_ptr(q_bank.device),
        )
    return out


def swiglu7_fwht256_cpp(gu_out: Tensor, out_buf: Optional[Tensor] = None) -> Tensor:
    lib = get_lib()
    assert lib is not None
    m, two_d = int(gu_out.shape[0]), int(gu_out.shape[1])
    d = two_d // 2
    if out_buf is not None:
        _require_buf(out_buf, m * d, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: m * d].view(m, d)
    else:
        out = torch.empty((m, d), dtype=torch.bfloat16, device=gu_out.device)
    if m > 0:
        lib.magi2_swiglu7_fwht256(gu_out.data_ptr(), out.data_ptr(), m, d, _stream_ptr(gu_out.device))
    return out


def fwht256_cpp(x: Tensor, out_buf: Optional[Tensor] = None) -> Tensor:
    """Zero-SMEM Kronecker H4^4 rotation on [M, D] BF16 (supports strided rows like x[:, h]!)."""
    lib = get_lib()
    assert lib is not None
    m, d = int(x.shape[0]), int(x.shape[1])
    assert x.stride(1) == 1 and (d % 256 == 0) and (x.stride(0) % 8 == 0), (
        f"fwht256_cpp requires stride(1)==1, d%256==0 and stride(0)%8==0; got strides {x.stride()}, d={d}"
    )
    if out_buf is not None:
        _require_buf(out_buf, m * d, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: m * d].view(m, d)
    else:
        out = torch.empty((m, d), dtype=torch.bfloat16, device=x.device)
    if m > 0:
        lib.magi2_fwht256_strided(x.data_ptr(), out.data_ptr(), m, d, int(x.stride(0)), _stream_ptr(x.device))
    return out


def moe_gemm_4stream_cpp(
    x: Tensor, w: Tensor, active_counts: list[int], out_buf: Optional[Tensor] = None
) -> Tensor:
    lib = get_lib()
    pool = get_cublas_pool(x.device)
    assert lib is not None and pool is not None
    rows, k = int(x.shape[0]), int(x.shape[1])
    n = int(w.shape[1])
    if out_buf is not None:
        _require_buf(out_buf, rows * n, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: rows * n].view(rows, n)
    else:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    if rows == 0 or not active_counts:
        return out
    arr = (ctypes.c_int32 * len(active_counts))(*active_counts)
    lib.magi2_moe_gemm_4stream(
        pool, x.data_ptr(), w.data_ptr(), out.data_ptr(), arr, len(active_counts), n, k, _stream_ptr(x.device)
    )
    return out


def gather_rows_cpp(src: Tensor, idx: Tensor, out_buf: Optional[Tensor] = None) -> Tensor:
    lib = get_lib()
    assert lib is not None
    m = int(idx.numel())
    d = int(src.shape[1])
    if out_buf is not None:
        _require_buf(out_buf, m * d, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: m * d].view(m, d)
    else:
        out = torch.empty((m, d), dtype=torch.bfloat16, device=src.device)
    if m > 0:
        lib.magi2_gather_rows_u4(src.data_ptr(), idx.data_ptr(), out.data_ptr(), m, d, _stream_ptr(src.device))
    return out


def weighted_scatter_add_cpp(src_bf16: Tensor, toks: Tensor, wts: Tensor, dst_fp32_head_view: Tensor) -> None:
    lib = get_lib()
    assert lib is not None
    m, d = int(src_bf16.shape[0]), int(src_bf16.shape[1])
    if m == 0:
        return
    lib.magi2_weighted_scatter_add_u4(
        src_bf16.data_ptr(),
        toks.data_ptr(),
        wts.data_ptr(),
        dst_fp32_head_view.data_ptr(),
        m,
        d,
        int(dst_fp32_head_view.stride(0)),
        _stream_ptr(src_bf16.device),
    )


def split_fp32_to_bf16_2part(w_fp32: Tensor) -> tuple[Tensor, Tensor]:
    w_hi = w_fp32.to(torch.bfloat16)
    w_lo = (w_fp32 - w_hi.float()).to(torch.bfloat16)
    return w_hi.contiguous(), w_lo.contiguous()


def split_fp32_to_bf16_3part(w_fp32: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    w_hi = w_fp32.to(torch.bfloat16)
    r0 = w_fp32 - w_hi.float()
    w_mid = r0.to(torch.bfloat16)
    w_lo = (r0 - w_mid.float()).to(torch.bfloat16)
    return w_hi.contiguous(), w_mid.contiguous(), w_lo.contiguous()


def mhc_rmsnorm_proj_cpp(s_bf16: Tensor, w_hi: Tensor, w_lo: Tensor, bias: Tensor, h_out: Tensor) -> None:
    lib = get_lib()
    assert lib is not None
    t_len, k = int(s_bf16.shape[0]), int(w_hi.shape[1])
    if t_len == 0:
        return
    lib.magi2_mhc_rmsnorm_proj(
        s_bf16.data_ptr(), w_hi.data_ptr(), w_lo.data_ptr(), bias.data_ptr(), h_out.data_ptr(),
        t_len, k, _stream_ptr(s_bf16.device),
    )


def rms_norm_modality_cpp(x: Tensor, w: Tensor, sizes: list[int], eps: float = 1e-6) -> Tensor:
    lib = get_lib()
    assert lib is not None
    t_len, d = int(x.shape[0]), int(x.shape[1])
    out = torch.empty_like(x)
    if t_len == 0:
        return out
    num_mod = int(w.numel()) // d
    s0 = int(sizes[0]) if len(sizes) >= 1 else t_len
    s1 = int(sizes[1]) if len(sizes) >= 2 else 0
    lib.magi2_rms_norm_modality(
        x.data_ptr(), w.data_ptr(), out.data_ptr(), t_len, d, s0, s1, num_mod, float(eps), _stream_ptr(x.device)
    )
    return out


def qk_norm_invperm_rope_cpp(
    x: Tensor, w: Tensor, inv_perm: Tensor, rope: Tensor, sizes: list[int], eps: float = 1e-6
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    rows, h, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    assert d == 128
    out = torch.empty_like(x)
    if rows == 0:
        return out
    num_mod = int(w.numel()) // d
    s0 = int(sizes[0]) if len(sizes) >= 1 else rows
    s1 = int(sizes[1]) if len(sizes) >= 2 else 0
    lib.magi2_qk_norm_invperm_rope_d128(
        x.data_ptr(), w.data_ptr(), inv_perm.data_ptr(), rope.data_ptr(), out.data_ptr(),
        rows, h, int(rope.shape[-1]), s0, s1, num_mod, float(eps), _stream_ptr(x.device),
    )
    return out


def pack_qkv_s2h_cpp(q: Tensor, k: Tensor, v_mod: Tensor, inv_perm: Tensor, send: Tensor) -> None:
    lib = get_lib()
    assert lib is not None
    s, hq4, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv4 = int(k.shape[1])
    lib.magi2_pack_qkv_s2h(
        q.data_ptr(), k.data_ptr(), v_mod.data_ptr(), inv_perm.data_ptr(), send.data_ptr(),
        s, hq4 // 4, hkv4 // 4, d, _stream_ptr(q.device),
    )


def unpack_qkv_hnd_cpp(recv: Tensor, valid: int, hq: int, hkv: int, d: int) -> tuple[Tensor, Tensor, Tensor]:
    lib = get_lib()
    assert lib is not None
    dev = recv.device
    q_hnd = torch.empty((hq, valid, d), dtype=torch.bfloat16, device=dev)
    k_hnd = torch.empty((hkv, valid, d), dtype=torch.bfloat16, device=dev)
    v_hnd = torch.empty((hkv, valid, d), dtype=torch.bfloat16, device=dev)
    lib.magi2_unpack_qkv_hnd(
        recv.data_ptr(), q_hnd.data_ptr(), k_hnd.data_ptr(), v_hnd.data_ptr(),
        valid, hq, hkv, d, _stream_ptr(dev),
    )
    return q_hnd, k_hnd, v_hnd


def unpack_qkv_shd_cpp(recv: Tensor, s_tot: int, hq: int, hkv: int, d: int) -> tuple[Tensor, Tensor, Tensor]:
    lib = get_lib()
    assert lib is not None
    dev = recv.device
    q_shd = torch.empty((s_tot, hq, d), dtype=torch.bfloat16, device=dev)
    k_shd = torch.empty((s_tot, hkv, d), dtype=torch.bfloat16, device=dev)
    v_shd = torch.empty((s_tot, hkv, d), dtype=torch.bfloat16, device=dev)
    lib.magi2_unpack_qkv_shd(
        recv.data_ptr(), q_shd.data_ptr(), k_shd.data_ptr(), v_shd.data_ptr(),
        s_tot, hq, hkv, d, _stream_ptr(dev),
    )
    return q_shd, k_shd, v_shd


def flash_sink_rescale_cpp(y_hnd: Tensor, lse: Tensor, sinks: Tensor, out_shd: Tensor, lo: int) -> None:
    lib = get_lib()
    assert lib is not None
    h_cnt, valid, d = int(y_hnd.shape[0]), int(y_hnd.shape[1]), int(y_hnd.shape[2])
    h_tot = int(out_shd.shape[1])
    lib.magi2_flash_sink_rescale(
        y_hnd.data_ptr(), lse.data_ptr(), sinks.data_ptr(), out_shd.data_ptr(),
        valid, h_cnt, lo, h_tot, d, _stream_ptr(y_hnd.device),
    )


def h2s_perm_sigmoid_gate_cpp(recv: Tensor, perm: Tensor, gate: Tensor) -> Tensor:
    lib = get_lib()
    assert lib is not None
    ws, s, h_loc, d = int(recv.shape[0]), int(recv.shape[1]), int(recv.shape[2]), int(recv.shape[3])
    out = torch.empty((s, ws * h_loc * d), dtype=torch.bfloat16, device=recv.device)
    lib.magi2_h2s_perm_sigmoid_gate(
        recv.data_ptr(), perm.data_ptr(), gate.data_ptr(), out.data_ptr(),
        s, ws, h_loc, d, _stream_ptr(recv.device),
    )
    return out


def moe_route_exact_cpp(
    x_shd: Tensor,
    w_hi: Tensor,
    w_mid: Tensor,
    w_lo: Tensor,
    bias: Tensor,
    route_scale: float,
    x_hsd_buf: Tensor,
    logits_buf: Tensor,
) -> tuple[Tensor, Tensor]:
    lib = get_lib()
    pool = get_cublas_pool(x_shd.device)
    assert lib is not None and pool is not None
    s, lh, d = int(x_shd.shape[0]), int(x_shd.shape[1]), int(x_shd.shape[2])
    e = int(w_hi.shape[1])
    dev = x_shd.device
    probs = torch.empty((lh, s, 8), dtype=torch.float32, device=dev)
    ids = torch.empty((lh, s, 8), dtype=torch.int64, device=dev)
    lib.magi2_moe_route_exact(
        pool,
        x_shd.data_ptr(),
        x_hsd_buf.data_ptr(),
        w_hi.data_ptr(),
        w_mid.data_ptr(),
        w_lo.data_ptr(),
        bias.data_ptr(),
        logits_buf.data_ptr(),
        probs.data_ptr(),
        ids.data_ptr(),
        s, lh, e, d, float(route_scale), _stream_ptr(dev),
    )
    return probs, ids


# =========================================================================
# v0.2 Track A / B1 / B2 typed wrappers
# =========================================================================

def linear_2part_bf16_cpp(
    x_bf16: Tensor,
    w_hi: Tensor,
    w_lo: Tensor,
    bias: Optional[Tensor] = None,
    out_buf: Optional[Tensor] = None,
) -> Tensor:
    """2-part BF16-TC exact FP32 linear: [T, K] bf16 @ [N, K]^T -> [T, N] fp32."""
    lib = get_lib()
    assert lib is not None
    pool = get_cublas_pool(x_bf16.device)
    assert pool is not None
    x_c = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    w_hi_c = w_hi if w_hi.is_contiguous() else w_hi.contiguous()
    w_lo_c = w_lo if w_lo.is_contiguous() else w_lo.contiguous()
    t_len, k = int(x_c.shape[0]), int(x_c.shape[1])
    n_dim = int(w_hi_c.shape[0])
    if out_buf is not None:
        _require_buf(out_buf, t_len * n_dim, torch.float32, "out_buf")
        out = out_buf.view(-1)[: t_len * n_dim].view(t_len, n_dim)
    else:
        out = torch.empty((t_len, n_dim), dtype=torch.float32, device=x_c.device)
    if t_len == 0 or n_dim == 0:
        return out
    bias_ptr = 0
    if bias is not None:
        b = bias if bias.dtype == torch.float32 else bias.float()
        b = b if b.is_contiguous() else b.contiguous()
        bias_ptr = b.data_ptr()
    lib.magi2_linear_2part_bf16(
        pool,
        x_c.data_ptr(),
        w_hi_c.data_ptr(),
        w_lo_c.data_ptr(),
        bias_ptr,
        out.data_ptr(),
        t_len,
        n_dim,
        k,
        _stream_ptr(x_c.device),
    )
    return out


def qkv_norm_rope_pack_s2h_chunk_cpp(
    qkv: Tensor,
    qw: Tensor,
    kw: Tensor,
    inv_perm: Tensor,
    rope: Tensor,
    send: Tensor,
    hq: int,
    hkv: int,
    q_lo: int,
    q_cnt: int,
    kv_lo: int,
    kv_cnt: int,
    sizes: list[int],
    q_eps: float = 1e-6,
    k_eps: float = 1e-6,
) -> None:
    """Fused strided QKV [rows, (4*hq+8*hkv)*128] -> Send [4, rows, q_cnt+2*kv_cnt, 128]."""
    lib = get_lib()
    assert lib is not None
    rows = int(qkv.shape[0])
    d = 128
    rope_dim = int(rope.shape[-1])
    num_mod = int(qw.numel()) // d
    s0 = int(sizes[0]) if len(sizes) >= 1 else rows
    s1 = int(sizes[1]) if len(sizes) >= 2 else 0
    if rows == 0:
        return
    lib.magi2_qkv_norm_rope_pack_s2h_chunk(
        qkv.data_ptr(),
        qw.data_ptr(),
        kw.data_ptr(),
        inv_perm.data_ptr(),
        rope.data_ptr(),
        send.data_ptr(),
        rows,
        int(hq),
        int(hkv),
        int(q_lo),
        int(q_cnt),
        int(kv_lo),
        int(kv_cnt),
        rope_dim,
        s0,
        s1,
        num_mod,
        float(q_eps),
        float(k_eps),
        _stream_ptr(qkv.device),
    )


def h2s_perm_sigmoid_gate_chunk_cpp(
    recv_chunk: Tensor,
    perm: Tensor,
    gate: Tensor,
    out: Tensor,
    h_loc_tot: int,
    h_lo: int,
) -> None:
    """Recv_chunk [ws, s, h_cnt, D] -> heads [rk*h_loc_tot + h_lo .. +h_cnt) in Out."""
    lib = get_lib()
    assert lib is not None
    ws, s, h_cnt, d = (int(recv_chunk.shape[i]) for i in range(4))
    assert recv_chunk.is_contiguous(), "recv_chunk must be contiguous"
    assert perm.is_contiguous(), "perm must be contiguous"
    assert gate.is_contiguous(), "gate must be contiguous"
    assert out.is_contiguous(), "out must be contiguous"
    if s == 0 or ws == 0 or h_cnt == 0 or d == 0:
        return
    lib.magi2_h2s_perm_sigmoid_gate_chunk(
        recv_chunk.data_ptr(),
        perm.data_ptr(),
        gate.data_ptr(),
        out.data_ptr(),
        s,
        ws,
        int(h_loc_tot),
        int(h_lo),
        h_cnt,
        d,
        _stream_ptr(recv_chunk.device),
    )


def h2s_perm_sigmoid_gate_chunk_strided_cpp(
    recv_chunk: Tensor,
    perm: Tensor,
    gate: Tensor,
    out: Tensor,
    *,
    gate_h_loc_tot: int,
    gate_h_lo: int,
    out_h_loc_tot: int,
    out_h_lo: int,
) -> None:
    """v0.5 strided chunked H2S gate: Recv_chunk [ws, s, h_cnt, D] -> Out with separate Gate/Out head strides."""
    lib = get_lib()
    assert lib is not None
    assert recv_chunk.is_cuda, "recv_chunk must be a CUDA tensor"
    assert recv_chunk.ndim == 4 and recv_chunk.dtype == torch.bfloat16 and recv_chunk.is_contiguous(), (
        "recv_chunk must be contiguous bfloat16 4D [ws, s, h_cnt, D]"
    )
    ws, s, h_cnt, d = (int(recv_chunk.shape[i]) for i in range(4))
    assert d > 0 and d % 8 == 0, f"D must be positive and divisible by 8; got {d}"
    dev = recv_chunk.device
    assert perm.device == dev, f"perm device {perm.device} != {dev}"
    assert gate.device == dev, f"gate device {gate.device} != {dev}"
    assert out.device == dev, f"out device {out.device} != {dev}"
    assert perm.dtype == torch.int64 and perm.is_contiguous(), "perm must be contiguous int64"
    assert int(perm.numel()) >= s, f"perm numel {int(perm.numel())} < s {s}"
    assert gate.dtype == torch.float32 and gate.is_contiguous(), "gate must be contiguous float32"
    assert gate.ndim == 2 and int(gate.shape[0]) >= s and int(gate.shape[1]) == ws * int(gate_h_loc_tot), (
        f"gate must be [s, ws*gate_h_loc_tot] with exact stride; got {tuple(gate.shape)} expected {ws * int(gate_h_loc_tot)}"
    )
    assert out.dtype == torch.bfloat16 and out.is_contiguous(), "out must be contiguous bfloat16"
    assert out.ndim in (2, 3), "out must be 2D [s, ws*out_h_loc_tot*D] or 3D [s, ws*out_h_loc_tot, D]"
    assert int(out.shape[0]) >= s, f"out shape[0] {int(out.shape[0])} < s {s}"
    if out.ndim == 2:
        exp_out_cols = ws * int(out_h_loc_tot) * d
        assert int(out.shape[1]) == exp_out_cols, (
            f"out 2D shape[1] {int(out.shape[1])} != ws*out_h_loc_tot*D {exp_out_cols}"
        )
    else:
        exp_out_shape = (ws * int(out_h_loc_tot), d)
        got_tail = tuple(int(x) for x in out.shape[1:])
        assert got_tail == exp_out_shape, (
            f"out 3D shape[1:] {got_tail} != {exp_out_shape}"
        )
    assert 0 <= int(gate_h_lo) and int(gate_h_lo) + h_cnt <= int(gate_h_loc_tot), (
        f"gate head bounds violated: gate_h_lo={gate_h_lo}, h_cnt={h_cnt}, gate_h_loc_tot={gate_h_loc_tot}"
    )
    assert 0 <= int(out_h_lo) and int(out_h_lo) + h_cnt <= int(out_h_loc_tot), (
        f"out head bounds violated: out_h_lo={out_h_lo}, h_cnt={h_cnt}, out_h_loc_tot={out_h_loc_tot}"
    )
    if s == 0 or ws == 0 or h_cnt == 0:
        return
    lib.magi2_h2s_perm_sigmoid_gate_chunk_strided(
        recv_chunk.data_ptr(),
        perm.data_ptr(),
        gate.data_ptr(),
        out.data_ptr(),
        s,
        ws,
        int(gate_h_loc_tot),
        int(gate_h_lo),
        int(out_h_loc_tot),
        int(out_h_lo),
        h_cnt,
        d,
        _stream_ptr(dev),
    )


def moe_extract_head_s2h_cpp(
    x_shd: Tensor, send_head: Tensor, head_idx: int, ws: Optional[int] = None
) -> None:
    lib = get_lib()
    assert lib is not None
    s, h_tot, d = int(x_shd.shape[0]), int(x_shd.shape[1]), int(x_shd.shape[2])
    ws_i = int(send_head.shape[0]) if ws is None else int(ws)
    assert ws_i > 0 and h_tot % ws_i == 0, (
        f"moe_extract_head_s2h_cpp requires h_tot % ws == 0; got h_tot={h_tot}, ws={ws_i}"
    )
    l_h = h_tot // ws_i
    if s == 0:
        return
    lib.magi2_moe_extract_head_s2h(
        x_shd.data_ptr(),
        send_head.data_ptr(),
        s,
        ws_i,
        l_h,
        int(head_idx),
        d,
        _stream_ptr(x_shd.device),
    )


def moe_insert_head_h2s_cpp(
    recv_head: Tensor, out_shd: Tensor, head_idx: int, ws: Optional[int] = None
) -> None:
    lib = get_lib()
    assert lib is not None
    s, h_tot, d = int(out_shd.shape[0]), int(out_shd.shape[1]), int(out_shd.shape[2])
    ws_i = int(recv_head.shape[0]) if ws is None else int(ws)
    assert ws_i > 0 and h_tot % ws_i == 0, (
        f"moe_insert_head_h2s_cpp requires h_tot % ws == 0; got h_tot={h_tot}, ws={ws_i}"
    )
    l_h = h_tot // ws_i
    if s == 0:
        return
    lib.magi2_moe_insert_head_h2s(
        recv_head.data_ptr(),
        out_shd.data_ptr(),
        s,
        ws_i,
        l_h,
        int(head_idx),
        d,
        _stream_ptr(out_shd.device),
    )


def transpose_s2h_u4_cpp(x_shd: Tensor, send_wshd: Tensor) -> None:
    lib = get_lib()
    assert lib is not None
    ws, s, h_loc, d = (int(send_wshd.shape[i]) for i in range(4))
    if s == 0:
        return
    lib.magi2_transpose_s2h_u4(
        x_shd.data_ptr(), send_wshd.data_ptr(), s, ws, h_loc, d, _stream_ptr(x_shd.device)
    )


def transpose_h2s_u4_cpp(recv_wshd: Tensor, out_shd: Tensor) -> None:
    lib = get_lib()
    assert lib is not None
    ws, s, h_loc, d = (int(recv_wshd.shape[i]) for i in range(4))
    if s == 0:
        return
    lib.magi2_transpose_h2s_u4(
        recv_wshd.data_ptr(), out_shd.data_ptr(), s, ws, h_loc, d, _stream_ptr(recv_wshd.device)
    )


def moe_count_and_perm_e256_cpp(
    ids_i64: Tensor,
    probs_f32: Tensor,
    counts_buf: Tensor,
    offsets_buf: Tensor,
    sorted_toks_buf: Tensor,
    sorted_wts_buf: Tensor,
) -> None:
    lib = get_lib()
    assert lib is not None
    assert ids_i64.dtype == torch.int64 and ids_i64.is_contiguous(), "ids_i64 must be contiguous int64"
    assert probs_f32.dtype == torch.float32 and probs_f32.is_contiguous(), "probs_f32 must be contiguous float32"
    _require_buf(counts_buf, 256, torch.int32, "counts_buf")
    _require_buf(offsets_buf, 256, torch.int32, "offsets_buf")
    s_len, top_k = int(ids_i64.shape[0]), int(ids_i64.shape[1])
    if s_len == 0:
        # Persistent _moe_counts_gpu/_moe_offsets_gpu must never retain stale counts from a prior step.
        counts_buf.zero_()
        offsets_buf.zero_()
        return
    lib.magi2_moe_count_and_perm_e256(
        ids_i64.data_ptr(),
        probs_f32.data_ptr(),
        counts_buf.data_ptr(),
        offsets_buf.data_ptr(),
        sorted_toks_buf.data_ptr(),
        sorted_wts_buf.data_ptr(),
        s_len,
        top_k,
        _stream_ptr(ids_i64.device),
    )


def gather_rows_i32_cpp(
    src: Tensor, idx_i32: Tensor, out_buf: Optional[Tensor] = None
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    m = int(idx_i32.numel())
    d = int(src.shape[1])
    assert src.element_size() == 2 and (d % 8 == 0), (
        f"gather_rows_i32_cpp requires 2-byte src and d%8==0; got elem={src.element_size()}, d={d}"
    )
    assert idx_i32.dtype == torch.int32 and idx_i32.is_contiguous(), "idx_i32 must be contiguous int32"
    if out_buf is not None:
        _require_buf(out_buf, m * d, src.dtype, "out_buf")
        out = out_buf.view(-1)[: m * d].view(m, d)
    else:
        out = torch.empty((m, d), dtype=src.dtype, device=src.device)
    if m > 0:
        lib.magi2_gather_rows_i32(
            src.data_ptr(), idx_i32.data_ptr(), out.data_ptr(), m, d, _stream_ptr(src.device)
        )
    return out


def weighted_scatter_add_i32_cpp(
    src_bf16: Tensor,
    toks_i32: Tensor,
    wts_f32: Tensor,
    dst_fp32_head_view: Tensor,
) -> None:
    lib = get_lib()
    assert lib is not None
    m, d = int(src_bf16.shape[0]), int(src_bf16.shape[1])
    if m == 0:
        return
    lib.magi2_weighted_scatter_add_i32(
        src_bf16.data_ptr(),
        toks_i32.data_ptr(),
        wts_f32.data_ptr(),
        dst_fp32_head_view.data_ptr(),
        m,
        d,
        int(dst_fp32_head_view.stride(0)),
        _stream_ptr(src_bf16.device),
    )


def f32_to_bf16_cpp(in_f32: Tensor, out_bf16: Optional[Tensor] = None) -> Tensor:
    lib = get_lib()
    assert lib is not None
    assert in_f32.is_contiguous(), "in_f32 must be contiguous"
    n_elems = int(in_f32.numel())
    if out_bf16 is not None:
        _require_buf(out_bf16, n_elems, torch.bfloat16, "out_bf16")
        out = out_bf16.view(-1)[:n_elems].view(in_f32.shape)
    else:
        out = torch.empty(in_f32.shape, dtype=torch.bfloat16, device=in_f32.device)
    if n_elems > 0:
        lib.magi2_f32_to_bf16_u4(
            in_f32.data_ptr(), out.data_ptr(), n_elems, _stream_ptr(in_f32.device)
        )
    return out


def moe_route_exact_1head_cpp(
    x_sd: Tensor,
    w_hi: Tensor,
    w_mid: Tensor,
    w_lo: Tensor,
    bias: Tensor,
    route_scale: float,
    logits_buf: Tensor,
    probs_buf: Optional[Tensor] = None,
    ids_buf: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    lib = get_lib()
    assert lib is not None
    pool = get_cublas_pool(x_sd.device)
    assert pool is not None
    s_len, d = int(x_sd.shape[0]), int(x_sd.shape[1])
    e = int(w_hi.shape[0])
    dev = x_sd.device
    if probs_buf is not None:
        _require_buf(probs_buf, s_len * 8, torch.float32, "probs_buf")
        probs = probs_buf.view(-1)[: s_len * 8].view(s_len, 8)
    else:
        probs = torch.empty((s_len, 8), dtype=torch.float32, device=dev)
    if ids_buf is not None:
        _require_buf(ids_buf, s_len * 8, torch.int64, "ids_buf")
        ids = ids_buf.view(-1)[: s_len * 8].view(s_len, 8)
    else:
        ids = torch.empty((s_len, 8), dtype=torch.int64, device=dev)
    if s_len > 0:
        lib.magi2_moe_route_exact_1head(
            pool,
            x_sd.data_ptr(),
            w_hi.data_ptr(),
            w_mid.data_ptr(),
            w_lo.data_ptr(),
            bias.data_ptr(),
            logits_buf.data_ptr(),
            probs.data_ptr(),
            ids.data_ptr(),
            s_len,
            e,
            d,
            float(route_scale),
            _stream_ptr(dev),
        )
    return probs, ids


def mhc_sinkhorn20_n4_cpp(
    h_fp32: Tensor, eps: float = 1e-6
) -> tuple[Tensor, Tensor, Tensor]:
    lib = get_lib()
    assert lib is not None
    t_len = int(h_fp32.shape[0])
    dev = h_fp32.device
    pre_w = torch.empty((t_len, 4), dtype=torch.bfloat16, device=dev)
    h_post = torch.empty((t_len, 4), dtype=torch.bfloat16, device=dev)
    h_res = torch.empty((t_len, 4, 4), dtype=torch.bfloat16, device=dev)
    if t_len > 0:
        lib.magi2_mhc_sinkhorn20_n4(
            h_fp32.data_ptr(),
            pre_w.data_ptr(),
            h_post.data_ptr(),
            h_res.data_ptr(),
            t_len,
            float(eps),
            _stream_ptr(dev),
        )
    return pre_w, h_post, h_res


def mhc_pre_mix_n4_cpp(
    s_bf16: Tensor, pre_w: Tensor, out_buf: Optional[Tensor] = None
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    assert s_bf16.ndim == 3 and s_bf16.shape[1] == 4 and (int(s_bf16.shape[2]) % 8 == 0), (
        f"mhc_pre_mix_n4_cpp expects [T,4,C] with C%8==0, got {tuple(s_bf16.shape)}"
    )
    assert s_bf16.is_contiguous(), "mhc_pre_mix_n4_cpp requires contiguous s_bf16"
    t_len, _, c = (int(s_bf16.shape[i]) for i in range(3))
    if out_buf is not None:
        _require_buf(out_buf, t_len * c, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: t_len * c].view(t_len, c)
    else:
        out = torch.empty((t_len, c), dtype=torch.bfloat16, device=s_bf16.device)
    if t_len > 0:
        lib.magi2_mhc_pre_mix_n4(
            s_bf16.data_ptr(), pre_w.data_ptr(), out.data_ptr(), t_len, c, _stream_ptr(s_bf16.device)
        )
    return out


def mhc_pre_mix_rmsnorm_n4_cpp(
    s_bf16: Tensor,
    pre_w: Tensor,
    rms_w: Tensor,
    sizes: list[int],
    eps: float = 1e-6,
    out_buf: Optional[Tensor] = None,
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    assert s_bf16.ndim == 3 and s_bf16.shape[1] == 4 and (int(s_bf16.shape[2]) % 8 == 0), (
        f"mhc_pre_mix_rmsnorm_n4_cpp expects [T,4,C] with C%8==0, got {tuple(s_bf16.shape)}"
    )
    assert s_bf16.is_contiguous(), "mhc_pre_mix_rmsnorm_n4_cpp requires contiguous s_bf16"
    t_len = int(s_bf16.shape[0])
    c = int(s_bf16.shape[2])
    num_mod = int(rms_w.numel()) // c if c > 0 else 0
    s0 = int(sizes[0]) if len(sizes) >= 1 else t_len
    s1 = int(sizes[1]) if len(sizes) >= 2 else 0
    if out_buf is not None:
        _require_buf(out_buf, t_len * c, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: t_len * c].view(t_len, c)
    else:
        out = torch.empty((t_len, c), dtype=torch.bfloat16, device=s_bf16.device)
    if t_len > 0:
        lib.magi2_mhc_pre_mix_rmsnorm_n4(
            s_bf16.data_ptr(),
            pre_w.data_ptr(),
            rms_w.data_ptr(),
            out.data_ptr(),
            t_len,
            c,
            s0,
            s1,
            num_mod,
            float(eps),
            _stream_ptr(s_bf16.device),
        )
    return out


def mhc_post_n4_inplace_cpp(
    s_inout: Tensor, branch_out: Tensor, h_post: Tensor, h_res: Tensor
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    assert s_inout.ndim == 3 and s_inout.shape[1] == 4 and (int(s_inout.shape[2]) % 8 == 0), (
        f"mhc_post_n4_inplace_cpp expects [T,4,C] with C%8==0, got {tuple(s_inout.shape)}"
    )
    assert s_inout.is_contiguous(), "mhc_post_n4_inplace_cpp requires contiguous s_inout"
    s_c = s_inout
    t_len = int(s_c.shape[0])
    c = int(s_c.shape[2])
    if t_len == 0:
        return s_c
    bo = branch_out if branch_out.is_contiguous() else branch_out.contiguous()
    hp = h_post if h_post.is_contiguous() else h_post.contiguous()
    hr = h_res if h_res.is_contiguous() else h_res.contiguous()
    lib.magi2_mhc_post_n4_inplace(
        s_c.data_ptr(),
        bo.data_ptr(),
        hp.data_ptr(),
        hr.data_ptr(),
        t_len,
        c,
        _stream_ptr(s_c.device),
    )
    return s_c


# --- Track B1: W4A8 INT8 block-256 MoE engine ---

def unpack_w4a8_to_i8_cpp(
    q_bank: Tensor,
    sr_bank: Tensor,
    cb: Tensor,
    expert_ids: Tensor,
    out_buf: Optional[Tensor] = None,
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    ensure_lut_init(q_bank.device)
    if expert_ids.dtype != torch.int32 or not expert_ids.is_contiguous():
        expert_ids = expert_ids.to(torch.int32).contiguous()
    b_act = int(expert_ids.numel())
    n_dim = int(q_bank.shape[1])
    k_half = int(q_bank.shape[2])
    n_groups = int(sr_bank.shape[2])
    k_dim = k_half * 2
    if out_buf is not None:
        _require_buf(out_buf, b_act * n_dim * k_dim, torch.int8, "out_buf")
        out = out_buf.view(-1)[: b_act * n_dim * k_dim].view(b_act, n_dim, k_dim)
    else:
        out = torch.empty((b_act, n_dim, k_dim), dtype=torch.int8, device=q_bank.device)
    if b_act > 0:
        lib.magi2_unpack_w4a8_to_i8(
            q_bank.data_ptr(),
            sr_bank.data_ptr(),
            cb.data_ptr(),
            expert_ids.data_ptr(),
            out.data_ptr(),
            b_act,
            n_dim,
            k_half,
            n_groups,
            _stream_ptr(q_bank.device),
        )
    return out


def fwht256_to_i8_blk256_cpp(
    in_bf16: Tensor,
    out_i8: Optional[Tensor] = None,
    out_scales: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    lib = get_lib()
    assert lib is not None
    ensure_lut_init(in_bf16.device)
    m, d = int(in_bf16.shape[0]), int(in_bf16.shape[1])
    assert d % 256 == 0
    assert in_bf16.stride(1) == 1 and (in_bf16.stride(0) % 8 == 0), (
        f"fwht256_to_i8_blk256_cpp requires stride(1)==1 and stride(0)%8==0; got strides {in_bf16.stride()}"
    )
    if out_i8 is not None:
        _require_buf(out_i8, m * d, torch.int8, "out_i8")
        o_i8 = out_i8.view(-1)[: m * d].view(m, d)
    else:
        o_i8 = torch.empty((m, d), dtype=torch.int8, device=in_bf16.device)
    if out_scales is not None:
        _require_buf(out_scales, m, torch.float32, "out_scales")
        o_sc = out_scales.view(-1)[:m]
    else:
        o_sc = torch.empty((m,), dtype=torch.float32, device=in_bf16.device)
    if m > 0:
        lib.magi2_fwht256_to_i8_blk256(
            in_bf16.data_ptr(),
            o_i8.data_ptr(),
            o_sc.data_ptr(),
            m,
            d,
            int(in_bf16.stride(0)),
            _stream_ptr(in_bf16.device),
        )
    return o_i8, o_sc


def gather_rows_i8_blk256_cpp(
    src_i8: Tensor,
    src_scales: Tensor,
    idx_i32: Tensor,
    dst_i8: Optional[Tensor] = None,
    dst_scales: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    lib = get_lib()
    assert lib is not None
    m = int(idx_i32.numel())
    d = int(src_i8.shape[1])
    assert idx_i32.dtype == torch.int32 and idx_i32.is_contiguous(), "idx_i32 must be contiguous int32"
    if dst_i8 is not None:
        _require_buf(dst_i8, m * d, torch.int8, "dst_i8")
        o_i8 = dst_i8.view(-1)[: m * d].view(m, d)
    else:
        o_i8 = torch.empty((m, d), dtype=torch.int8, device=src_i8.device)
    if dst_scales is not None:
        _require_buf(dst_scales, m, torch.float32, "dst_scales")
        o_sc = dst_scales.view(-1)[:m]
    else:
        o_sc = torch.empty((m,), dtype=torch.float32, device=src_i8.device)
    if m > 0:
        lib.magi2_gather_rows_i8_blk256(
            src_i8.data_ptr(),
            src_scales.data_ptr(),
            idx_i32.data_ptr(),
            o_i8.data_ptr(),
            o_sc.data_ptr(),
            m,
            d,
            _stream_ptr(src_i8.device),
        )
    return o_i8, o_sc


def moe_gate_up_swiglu_fwht_i8_cpp(
    x_i8: Tensor,
    x_scales: Tensor,
    w_gu_i8: Tensor,
    w_gu_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    out_h_i8: Optional[Tensor] = None,
    out_h_scales: Optional[Tensor] = None,
    tmp_h_bf16: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    lib = get_lib()
    assert lib is not None
    m = int(x_i8.shape[0])
    d_in = int(x_i8.shape[1])
    d_exp = int(w_gu_i8.shape[1]) // 2
    assert d_in >= 128 and d_in % 64 == 0 and d_exp >= 256 and d_exp % 256 == 0, (
        f"moe_gate_up_swiglu_fwht_i8_cpp requires d_in>=128,d_in%64==0,d_exp>=256,d_exp%256==0; got d_in={d_in}, d_exp={d_exp}"
    )
    assert tile_table.dtype == torch.int32, f"tile_table must be int32, got {tile_table.dtype}"
    assert e_ids.dtype == torch.int32, f"e_ids must be int32, got {e_ids.dtype}"
    assert tile_table.is_contiguous() and e_ids.is_contiguous(), "tile_table and e_ids must be contiguous"
    if tmp_h_bf16 is not None:
        _require_buf(tmp_h_bf16, m * d_exp, torch.bfloat16, "tmp_h_bf16")
        h_tmp = tmp_h_bf16.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_tmp = torch.empty((m, d_exp), dtype=torch.bfloat16, device=x_i8.device)
    if out_h_i8 is not None:
        _require_buf(out_h_i8, m * d_exp, torch.int8, "out_h_i8")
        h_i8 = out_h_i8.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_i8 = torch.empty((m, d_exp), dtype=torch.int8, device=x_i8.device)
    if out_h_scales is not None:
        _require_buf(out_h_scales, m, torch.float32, "out_h_scales")
        h_sc = out_h_scales.view(-1)[:m]
    else:
        h_sc = torch.empty((m,), dtype=torch.float32, device=x_i8.device)
    num_tiles = int(tile_table.shape[0])
    if num_tiles > 0 and m > 0:
        lib.magi2_moe_gate_up_swiglu_fwht_i8(
            x_i8.data_ptr(),
            x_scales.data_ptr(),
            w_gu_i8.data_ptr(),
            w_gu_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            num_tiles,
            h_tmp.data_ptr(),
            h_i8.data_ptr(),
            h_sc.data_ptr(),
            m,
            d_in,
            d_exp,
            _stream_ptr(x_i8.device),
        )
    return h_i8, h_sc


def moe_down_i8_blk256_cpp(
    h_i8: Tensor,
    h_scales: Tensor,
    w_dn_i8: Tensor,
    w_dn_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    out_bf16: Optional[Tensor] = None,
) -> Tensor:
    lib = get_lib()
    assert lib is not None
    m = int(h_i8.shape[0])
    d_exp = int(h_i8.shape[1])
    d_out = int(w_dn_i8.shape[1])
    assert d_exp >= 128 and d_exp % 64 == 0 and d_out >= 256 and d_out % 256 == 0, (
        f"moe_down_i8_blk256_cpp requires d_exp>=128,d_exp%64==0,d_out>=256,d_out%256==0; got d_exp={d_exp}, d_out={d_out}"
    )
    assert tile_table.dtype == torch.int32, f"tile_table must be int32, got {tile_table.dtype}"
    assert e_ids.dtype == torch.int32, f"e_ids must be int32, got {e_ids.dtype}"
    assert tile_table.is_contiguous() and e_ids.is_contiguous(), "tile_table and e_ids must be contiguous"
    if out_bf16 is not None:
        _require_buf(out_bf16, m * d_out, torch.bfloat16, "out_bf16")
        out = out_bf16.view(-1)[: m * d_out].view(m, d_out)
    else:
        out = torch.empty((m, d_out), dtype=torch.bfloat16, device=h_i8.device)
    num_tiles = int(tile_table.shape[0])
    if num_tiles > 0 and m > 0:
        lib.magi2_moe_down_i8_blk256(
            h_i8.data_ptr(),
            h_scales.data_ptr(),
            w_dn_i8.data_ptr(),
            w_dn_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            num_tiles,
            out.data_ptr(),
            m,
            d_out,
            d_exp,
            _stream_ptr(h_i8.device),
        )
    return out


# --- Track B2: SM80 SageAttention ---

def sage_attn_ws_bytes(valid: int, hq: int, hkv: int) -> int:
    lib = get_lib()
    if lib is None:
        return 0
    return int(lib.magi2_sage_attn_ws_bytes(int(valid), int(hq), int(hkv)))


def sage_attn_d128_cpp(
    q_hnd: Tensor,
    k_hnd: Tensor,
    v_hnd: Tensor,
    sinks: Tensor,
    out_shd: Tensor,
    workspace: Tensor,
    out_h_lo: int = 0,
    sm_scale: Optional[float] = None,
) -> None:
    lib = get_lib()
    assert lib is not None
    hq, valid, d = (int(q_hnd.shape[i]) for i in range(3))
    hkv = int(k_hnd.shape[0])
    assert d == 128
    out_h_tot = int(out_shd.shape[1])
    if valid == 0 or hq == 0 or hkv == 0:
        return
    assert hq >= hkv and (hq % hkv) == 0, f"sage_attn_d128_cpp requires hq>=hkv and hq%hkv==0, got hq={hq}, hkv={hkv}"
    assert out_h_lo >= 0 and out_h_lo + hq <= out_h_tot, (
        f"sage_attn_d128_cpp out_h slice [{out_h_lo},{out_h_lo + hq}) exceeds out_h_tot={out_h_tot}"
    )
    assert out_shd.shape[0] >= valid, f"out_shd rows {out_shd.shape[0]} < valid {valid}"
    sinks = sinks.float().contiguous()
    if sm_scale is None:
        sm_scale = 128.0 ** -0.5
    ws_bytes = int(workspace.numel()) * int(workspace.element_size())
    lib.magi2_sage_attn_d128(
        q_hnd.data_ptr(),
        k_hnd.data_ptr(),
        v_hnd.data_ptr(),
        sinks.data_ptr(),
        out_shd.data_ptr(),
        workspace.data_ptr(),
        ws_bytes,
        valid,
        hq,
        hkv,
        int(out_h_lo),
        out_h_tot,
        float(sm_scale),
        _stream_ptr(q_hnd.device),
    )


# =========================================================================
# v0.3 typed wrappers (Track C1/C2/C3/C4)
# =========================================================================

def bf16_to_fp8_grp128_cpp(
    in_bf16: Tensor,
    out_fp8: Optional[Tensor] = None,
    out_scales: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Quantize contiguous BF16 [n_grp, 128] -> FP8 E4M3 u8 [n_grp, 128] + fp16 scales [n_grp]."""
    lib = get_lib()
    assert lib is not None
    assert in_bf16.dtype == torch.bfloat16 and in_bf16.is_contiguous(), (
        "bf16_to_fp8_grp128_cpp requires contiguous bfloat16 input"
    )
    assert in_bf16.numel() % 128 == 0, "bf16_to_fp8_grp128_cpp requires numel % 128 == 0"
    n_grp = int(in_bf16.numel()) // 128
    if out_fp8 is not None:
        _require_buf(out_fp8, n_grp * 128, torch.uint8, "out_fp8")
        o_fp8 = out_fp8.view(-1)[: n_grp * 128].view(n_grp, 128)
    else:
        o_fp8 = torch.empty((n_grp, 128), dtype=torch.uint8, device=in_bf16.device)
    if out_scales is not None:
        _require_buf(out_scales, n_grp, torch.float16, "out_scales")
        o_sc = out_scales.view(-1)[:n_grp]
    else:
        o_sc = torch.empty((n_grp,), dtype=torch.float16, device=in_bf16.device)
    lib.magi2_bf16_to_fp8_grp128(
        in_bf16.data_ptr(), o_fp8.data_ptr(), o_sc.data_ptr(), n_grp, _stream_ptr(in_bf16.device)
    )
    return o_fp8, o_sc


def fp8_to_bf16_grp128_cpp(
    in_fp8: Tensor, scales_f16: Tensor, out_bf16: Optional[Tensor] = None
) -> Tensor:
    """Dequantize FP8 E4M3 u8 [n_grp, 128] + fp16 scales [n_grp] -> BF16."""
    lib = get_lib()
    assert lib is not None
    ensure_lut_init(in_fp8.device)
    assert in_fp8.dtype == torch.uint8 and in_fp8.is_contiguous(), (
        "fp8_to_bf16_grp128_cpp requires contiguous uint8 input"
    )
    assert in_fp8.numel() % 128 == 0, "fp8_to_bf16_grp128_cpp requires numel % 128 == 0"
    n_grp = int(in_fp8.numel()) // 128
    assert scales_f16.dtype == torch.float16 and scales_f16.is_contiguous(), (
        "fp8_to_bf16_grp128_cpp requires contiguous float16 scales"
    )
    _require_buf(scales_f16, n_grp, torch.float16, "scales_f16")
    if out_bf16 is not None:
        _require_buf(out_bf16, n_grp * 128, torch.bfloat16, "out_bf16")
        out = out_bf16.view(-1)[: n_grp * 128].view(in_fp8.shape)
    else:
        out = torch.empty(in_fp8.shape, dtype=torch.bfloat16, device=in_fp8.device)
    lib.magi2_fp8_to_bf16_grp128(
        in_fp8.data_ptr(), scales_f16.data_ptr(), out.data_ptr(), n_grp, _stream_ptr(in_fp8.device)
    )
    return out


def bf16_to_i8_grp128_cpp(
    x_bf16: Tensor,
    *,
    out_i8: Optional[Tensor] = None,
    out_scales: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """v0.5 quantize contiguous BF16 [n_grp, 128] -> INT8 [n_grp, 128] + fp16 scales [n_grp]."""
    lib = get_lib()
    assert lib is not None
    assert x_bf16.is_cuda, "bf16_to_i8_grp128_cpp requires CUDA input"
    dev = x_bf16.device
    assert x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous(), (
        "bf16_to_i8_grp128_cpp requires contiguous bfloat16 input"
    )
    assert x_bf16.numel() % 128 == 0, "bf16_to_i8_grp128_cpp requires numel % 128 == 0"
    n_grp = int(x_bf16.numel()) // 128
    if out_i8 is not None:
        _require_buf(out_i8, n_grp * 128, torch.int8, "out_i8", device=dev)
        o_i8 = out_i8.view(-1)[: n_grp * 128].view(n_grp, 128)
    else:
        o_i8 = torch.empty((n_grp, 128), dtype=torch.int8, device=dev)
    if out_scales is not None:
        _require_buf(out_scales, n_grp, torch.float16, "out_scales", device=dev)
        o_sc = out_scales.view(-1)[:n_grp]
    else:
        o_sc = torch.empty((n_grp,), dtype=torch.float16, device=dev)
    lib.magi2_bf16_to_i8_grp128(
        x_bf16.data_ptr(), o_i8.data_ptr(), o_sc.data_ptr(), n_grp, _stream_ptr(x_bf16.device)
    )
    return o_i8, o_sc


def i8_to_bf16_grp128_cpp(
    x_i8: Tensor, scales_f16: Tensor, *, out_bf16: Optional[Tensor] = None
) -> Tensor:
    """v0.5 dequantize INT8 [n_grp, 128] + fp16 scales [n_grp] -> BF16."""
    lib = get_lib()
    assert lib is not None
    assert x_i8.is_cuda, "i8_to_bf16_grp128_cpp requires CUDA input"
    dev = x_i8.device
    assert x_i8.dtype == torch.int8 and x_i8.is_contiguous(), (
        "i8_to_bf16_grp128_cpp requires contiguous int8 input"
    )
    assert x_i8.numel() % 128 == 0, "i8_to_bf16_grp128_cpp requires numel % 128 == 0"
    n_grp = int(x_i8.numel()) // 128
    assert scales_f16.dtype == torch.float16 and scales_f16.is_contiguous(), (
        "i8_to_bf16_grp128_cpp requires contiguous float16 scales"
    )
    _require_buf(scales_f16, n_grp, torch.float16, "scales_f16", device=dev)
    if out_bf16 is not None:
        _require_buf(out_bf16, n_grp * 128, torch.bfloat16, "out_bf16", device=dev)
        out = out_bf16.view(-1)[: n_grp * 128].view(x_i8.shape)
    else:
        out = torch.empty(x_i8.shape, dtype=torch.bfloat16, device=dev)
    lib.magi2_i8_to_bf16_grp128(
        x_i8.data_ptr(), scales_f16.data_ptr(), out.data_ptr(), n_grp, _stream_ptr(x_i8.device)
    )
    return out


def w4a16_linear_bf16_cpp(
    x_bf16: Tensor,
    q: Tensor,
    sr: Tensor,
    sc: Tensor,
    cb: Tensor,
    rot_size: int = 256,
    out_buf: Optional[Tensor] = None,
    x_rot_ws: Optional[Tensor] = None,
    w_bf16_ws: Optional[Tensor] = None,
) -> Tensor:
    """Zero-copy C++ W4A16 rotated BF16 linear: [M,K] @ [N,K]^T -> [M,N] BF16."""
    lib = get_lib()
    assert lib is not None
    ensure_lut_init(x_bf16.device)
    pool = get_cublas_pool(x_bf16.device)
    assert pool is not None
    assert x_bf16.ndim == 2 and x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous(), (
        "w4a16_linear_bf16_cpp requires contiguous 2D bfloat16 x_bf16"
    )
    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    assert k % 16 == 0, f"w4a16_linear_bf16_cpp requires K%16==0, got K={k}"
    assert rot_size in (0, 256), f"w4a16_linear_bf16_cpp unsupported rot_size={rot_size}"
    if rot_size == 256:
        assert k % 256 == 0, f"w4a16_linear_bf16_cpp rot_size=256 requires K%256==0, got K={k}"
    assert q.is_contiguous() and sr.is_contiguous() and sc.is_contiguous() and cb.is_contiguous(), (
        "w4a16_linear_bf16_cpp requires contiguous q/sr/sc/cb"
    )
    assert q.dtype in (torch.uint8, torch.int8), f"w4a16_linear_bf16_cpp q.dtype {q.dtype} not 1-byte int"
    assert sr.element_size() == 1, f"w4a16_linear_bf16_cpp sr.element_size {sr.element_size()} != 1"
    assert sc.dtype == torch.float32, f"w4a16_linear_bf16_cpp sc.dtype {sc.dtype} != float32"
    assert cb.dtype == torch.float32, f"w4a16_linear_bf16_cpp cb.dtype {cb.dtype} != float32"
    n = int(q.shape[0])
    assert int(q.shape[1]) == k // 2, f"w4a16_linear_bf16_cpp q.shape[1]={q.shape[1]} != K/2={k // 2}"
    assert int(sr.shape[1]) == k // 16, f"w4a16_linear_bf16_cpp sr.shape[1]={sr.shape[1]} != K/16={k // 16}"
    assert int(sr.shape[0]) >= n, f"w4a16_linear_bf16_cpp sr.shape[0]={sr.shape[0]} < N={n}"
    assert sc.numel() >= n and cb.numel() >= 16
    if rot_size == 256:
        if x_rot_ws is not None:
            _require_buf(x_rot_ws, m * k, torch.bfloat16, "x_rot_ws")
            x_rot = x_rot_ws.view(-1)[: m * k].view(m, k)
        else:
            x_rot = torch.empty((m, k), dtype=torch.bfloat16, device=x_bf16.device)
        x_rot_ptr = x_rot.data_ptr()
    else:
        x_rot_ptr = 0
    if w_bf16_ws is not None:
        _require_buf(w_bf16_ws, n * k, torch.bfloat16, "w_bf16_ws")
        w_bf16 = w_bf16_ws.view(-1)[: n * k].view(n, k)
    else:
        w_bf16 = torch.empty((n, k), dtype=torch.bfloat16, device=x_bf16.device)
    if out_buf is not None:
        _require_buf(out_buf, m * n, torch.bfloat16, "out_buf")
        out = out_buf.view(-1)[: m * n].view(m, n)
    else:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
    lib.magi2_w4a16_linear_bf16(
        pool,
        x_bf16.data_ptr(),
        q.data_ptr(),
        sr.data_ptr(),
        sc.data_ptr(),
        cb.data_ptr(),
        x_rot_ptr,
        w_bf16.data_ptr(),
        out.data_ptr(),
        m,
        n,
        k,
        int(rot_size),
        _stream_ptr(x_bf16.device),
    )
    return out


def moe_build_batch_plan_gpu_cpp(
    counts_gpu: Tensor,
    base: int,
    lo: int,
    hi: int,
    bm: int,
    s_off: int,
    s_end: int,
    e_ids_out: Tensor,
    tile_table_out: Tensor,
    num_tiles_out: Tensor,
) -> None:
    """GPU-side counting-sort batch plan builder for v0.3 fused INT8 v2 MoE."""
    lib = get_lib()
    assert lib is not None
    assert counts_gpu.dtype == torch.int32 and counts_gpu.is_contiguous(), (
        "moe_build_batch_plan_gpu_cpp requires contiguous int32 counts_gpu"
    )
    assert 0 <= int(lo) < int(hi) <= 256, f"moe_build_batch_plan_gpu_cpp invalid expert range [{lo},{hi})"
    assert int(bm) > 0, f"moe_build_batch_plan_gpu_cpp bm={bm} must be > 0"
    assert 0 <= int(s_off) <= int(s_end), f"moe_build_batch_plan_gpu_cpp invalid slice [{s_off},{s_end})"
    _require_buf(counts_gpu, 256, torch.int32, "counts_gpu")
    _require_buf(e_ids_out, hi - lo, torch.int32, "e_ids_out")
    max_tiles = max(1, ((int(s_end) - int(s_off) + int(bm) - 1) // int(bm) + (int(hi) - int(lo))))
    _require_buf(tile_table_out, max_tiles * 3, torch.int32, "tile_table_out")
    _require_buf(num_tiles_out, 1, torch.int32, "num_tiles_out")
    lib.magi2_moe_build_batch_plan_gpu(
        counts_gpu.data_ptr(),
        int(base),
        int(lo),
        int(hi),
        int(bm),
        int(s_off),
        int(s_end),
        e_ids_out.data_ptr(),
        tile_table_out.data_ptr(),
        num_tiles_out.data_ptr(),
        _stream_ptr(counts_gpu.device),
    )


def moe_gate_up_swiglu_fwht_i8_v2_cpp(
    x_i8: Tensor,
    x_scales: Tensor,
    w_gu_i8: Tensor,
    w_gu_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    max_tiles: Optional[int] = None,
    num_tiles_gpu: Optional[Tensor] = None,
    out_h_i8: Optional[Tensor] = None,
    out_h_scales_grp256: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Single-pass fused Gate+Up+SwiGLU7+FWHT256 -> INT8 + per-256-block FP32 scales."""
    lib = get_lib()
    assert lib is not None
    m, d_in = int(x_i8.shape[0]), int(x_i8.shape[1])
    d_exp = int(w_gu_i8.shape[1]) // 2
    assert d_in >= 128 and d_in % 64 == 0 and d_exp >= 256 and d_exp % 256 == 0, (
        f"moe_gate_up_swiglu_fwht_i8_v2_cpp requires d_in>=128,d_in%64==0,d_exp>=256,d_exp%256==0; "
        f"got d_in={d_in}, d_exp={d_exp}"
    )
    assert tile_table.dtype == torch.int32 and tile_table.is_contiguous(), (
        "tile_table must be contiguous int32"
    )
    assert e_ids.dtype == torch.int32 and e_ids.is_contiguous(), "e_ids must be contiguous int32"
    assert x_scales.dtype == torch.float32 and x_scales.is_contiguous(), (
        "x_scales must be contiguous float32"
    )
    if max_tiles is None:
        max_tiles = int(tile_table.shape[0])
    if out_h_i8 is not None:
        _require_buf(out_h_i8, m * d_exp, torch.int8, "out_h_i8")
        h_i8 = out_h_i8.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_i8 = torch.empty((m, d_exp), dtype=torch.int8, device=x_i8.device)
    n_grp = d_exp // 256
    if out_h_scales_grp256 is not None:
        _require_buf(out_h_scales_grp256, m * n_grp, torch.float32, "out_h_scales_grp256")
        h_sc = out_h_scales_grp256.view(-1)[: m * n_grp].view(m, n_grp)
    else:
        h_sc = torch.empty((m, n_grp), dtype=torch.float32, device=x_i8.device)
    if int(max_tiles) > 0 and m > 0:
        nt_ptr = num_tiles_gpu.data_ptr() if num_tiles_gpu is not None else 0
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v2(
            x_i8.data_ptr(),
            x_scales.data_ptr(),
            w_gu_i8.data_ptr(),
            w_gu_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            int(max_tiles),
            nt_ptr,
            h_i8.data_ptr(),
            h_sc.data_ptr(),
            m,
            d_in,
            d_exp,
            _stream_ptr(x_i8.device),
        )
    return h_i8, h_sc


def moe_down_i8_grp256_cpp(
    h_i8: Tensor,
    h_scales_grp256: Tensor,
    w_dn_i8: Tensor,
    w_dn_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    max_tiles: Optional[int] = None,
    num_tiles_gpu: Optional[Tensor] = None,
    out_bf16: Optional[Tensor] = None,
) -> Tensor:
    """Grouped W_down consuming per-256-block H scales -> BF16."""
    lib = get_lib()
    assert lib is not None
    m, d_exp = int(h_i8.shape[0]), int(h_i8.shape[1])
    d_out = int(w_dn_i8.shape[1])
    assert d_exp >= 256 and d_exp % 256 == 0 and d_out >= 128 and d_out % 128 == 0, (
        f"moe_down_i8_grp256_cpp requires d_exp>=256,d_exp%256==0,d_out>=128,d_out%128==0; "
        f"got d_exp={d_exp}, d_out={d_out}"
    )
    assert tile_table.dtype == torch.int32 and tile_table.is_contiguous(), (
        "tile_table must be contiguous int32"
    )
    assert e_ids.dtype == torch.int32 and e_ids.is_contiguous(), "e_ids must be contiguous int32"
    _require_buf(h_scales_grp256, m * (d_exp // 256), torch.float32, "h_scales_grp256")
    if out_bf16 is not None:
        _require_buf(out_bf16, m * d_out, torch.bfloat16, "out_bf16")
        out = out_bf16.view(-1)[: m * d_out].view(m, d_out)
    else:
        out = torch.empty((m, d_out), dtype=torch.bfloat16, device=h_i8.device)
    if max_tiles is None:
        max_tiles = int(tile_table.shape[0])
    if int(max_tiles) > 0 and m > 0:
        nt_ptr = num_tiles_gpu.data_ptr() if num_tiles_gpu is not None else 0
        lib.magi2_moe_down_i8_grp256(
            h_i8.data_ptr(),
            h_scales_grp256.data_ptr(),
            w_dn_i8.data_ptr(),
            w_dn_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            int(max_tiles),
            nt_ptr,
            out.data_ptr(),
            m,
            d_out,
            d_exp,
            _stream_ptr(h_i8.device),
        )
    return out


def moe_build_batch_plan_gpu_v2_cpp(
    counts_gpu: Tensor,
    base: int,
    lo: int,
    hi: int,
    bm: int,
    slice_off: int,
    slice_cap: int,
    e_ids_out: Tensor,
    tile_table_out: Tensor,
    num_tiles_out: Tensor,
    slice_meta_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """v0.4 Track D1 GPU-side zero-host-sync batch plan builder (v2) for 2-CTA INT8 v3 MoE."""
    lib = get_lib()
    assert lib is not None
    assert counts_gpu.is_cuda, "moe_build_batch_plan_gpu_v2_cpp requires CUDA tensors"
    dev = counts_gpu.device
    assert counts_gpu.dtype == torch.int32 and counts_gpu.is_contiguous(), (
        "moe_build_batch_plan_gpu_v2_cpp requires contiguous int32 counts_gpu"
    )
    assert 0 <= int(lo) < int(hi) <= 256, (
        f"moe_build_batch_plan_gpu_v2_cpp invalid expert range [{lo},{hi})"
    )
    assert int(bm) > 0, f"moe_build_batch_plan_gpu_v2_cpp bm={bm} must be > 0"
    assert int(slice_off) >= 0 and int(slice_cap) >= 0, (
        f"moe_build_batch_plan_gpu_v2_cpp invalid slice_off={slice_off}, slice_cap={slice_cap}"
    )
    _require_buf(counts_gpu, int(hi), torch.int32, "counts_gpu", device=dev)
    _require_buf(e_ids_out, int(hi) - int(lo), torch.int32, "e_ids_out", device=dev)
    assert (
        tile_table_out.dtype == torch.int32
        and tile_table_out.is_contiguous()
        and tile_table_out.ndim == 2
        and int(tile_table_out.shape[1]) == 3
    ), (
        "tile_table_out must be contiguous int32 [max_tiles, 3]; got "
        f"dtype={tile_table_out.dtype}, shape={tuple(tile_table_out.shape)}, "
        f"contiguous={tile_table_out.is_contiguous()}"
    )
    assert tile_table_out.device == dev, (
        f"tile_table_out device {tile_table_out.device} != {dev}"
    )
    max_tiles = int(tile_table_out.shape[0])
    assert max_tiles > 0, "moe_build_batch_plan_gpu_v2_cpp requires tile_table_out.shape[0] > 0"
    _require_buf(num_tiles_out, 1, torch.int32, "num_tiles_out", device=dev)
    _require_buf(slice_meta_out, 2, torch.int32, "slice_meta_out", device=dev)
    lib.magi2_moe_build_batch_plan_gpu_v2(
        counts_gpu.data_ptr(),
        int(base),
        int(lo),
        int(hi),
        int(bm),
        int(slice_off),
        int(slice_cap),
        int(max_tiles),
        e_ids_out.data_ptr(),
        tile_table_out.data_ptr(),
        num_tiles_out.data_ptr(),
        slice_meta_out.data_ptr(),
        _stream_ptr(dev),
    )
    return e_ids_out[: int(hi) - int(lo)], tile_table_out, num_tiles_out, slice_meta_out


def moe_gate_up_swiglu_fwht_i8_v3_cpp(
    head_x_i8: Tensor,
    head_x_scales: Tensor,
    w_gu_i8: Tensor,
    w_gu_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    out_h_i8: Optional[Tensor] = None,
    out_h_scales_grp256: Optional[Tensor] = None,
    tok_idx: Optional[Tensor] = None,
    tok_off_gpu: Optional[Tensor] = None,
    num_tiles_gpu: Optional[Tensor] = None,
    max_rows: Optional[int] = None,
) -> tuple[Tensor, Tensor]:
    """v0.4 Track D1 2-CTA/SM fused Gate+Up+SwiGLU7+FWHT256 -> INT8 + grp256 scales."""
    lib = get_lib()
    assert lib is not None
    assert head_x_i8.is_cuda, "moe_gate_up_swiglu_fwht_i8_v3_cpp requires CUDA tensors"
    dev = head_x_i8.device
    assert head_x_i8.dtype == torch.int8 and head_x_i8.is_contiguous(), (
        "head_x_i8 must be contiguous int8"
    )
    d_in = int(head_x_i8.shape[1])
    d_exp = int(w_gu_i8.shape[1]) // 2
    assert d_in >= 128 and d_in % 64 == 0 and d_exp >= 256 and d_exp % 256 == 0, (
        "moe_gate_up_swiglu_fwht_i8_v3_cpp requires d_in>=128,d_in%64==0,"
        f"d_exp>=256,d_exp%256==0; got d_in={d_in}, d_exp={d_exp}"
    )
    assert head_x_scales.dtype == torch.float32 and head_x_scales.is_contiguous(), (
        "head_x_scales must be contiguous float32"
    )
    assert head_x_scales.device == dev, f"head_x_scales device {head_x_scales.device} != {dev}"
    assert int(head_x_scales.numel()) >= int(head_x_i8.shape[0]), (
        "head_x_scales numel < head_x_i8 rows"
    )
    assert w_gu_i8.dtype == torch.int8 and w_gu_i8.is_contiguous(), (
        "w_gu_i8 must be contiguous int8"
    )
    assert w_gu_i8.device == dev, f"w_gu_i8 device {w_gu_i8.device} != {dev}"
    assert int(w_gu_i8.shape[1]) == 2 * d_exp, (
        f"w_gu_i8 dim1 {int(w_gu_i8.shape[1])} != 2*d_exp {2 * d_exp}"
    )
    assert w_gu_sc.dtype == torch.float32 and w_gu_sc.is_contiguous(), (
        "w_gu_sc must be contiguous float32"
    )
    assert w_gu_sc.device == dev, f"w_gu_sc device {w_gu_sc.device} != {dev}"
    assert e_ids.dtype == torch.int32 and e_ids.is_contiguous(), "e_ids must be contiguous int32"
    assert e_ids.device == dev, f"e_ids device {e_ids.device} != {dev}"
    assert (
        tile_table.dtype == torch.int32
        and tile_table.is_contiguous()
        and tile_table.ndim == 2
        and int(tile_table.shape[1]) == 3
    ), "tile_table must be contiguous int32 [max_tiles, 3]"
    assert tile_table.device == dev, f"tile_table device {tile_table.device} != {dev}"
    if tok_idx is not None:
        assert tok_idx.dtype == torch.int32 and tok_idx.is_contiguous(), (
            "tok_idx must be contiguous int32"
        )
        assert tok_idx.device == dev, f"tok_idx device {tok_idx.device} != {dev}"
    if tok_off_gpu is not None:
        assert tok_off_gpu.dtype == torch.int32 and tok_off_gpu.is_contiguous(), (
            "tok_off_gpu must be contiguous int32"
        )
        assert tok_off_gpu.device == dev, f"tok_off_gpu device {tok_off_gpu.device} != {dev}"
    if num_tiles_gpu is not None:
        assert num_tiles_gpu.dtype == torch.int32 and num_tiles_gpu.is_contiguous(), (
            "num_tiles_gpu must be contiguous int32"
        )
        assert num_tiles_gpu.device == dev, f"num_tiles_gpu device {num_tiles_gpu.device} != {dev}"
    m = int(max_rows) if max_rows is not None else (
        int(tok_idx.numel()) if tok_idx is not None else int(head_x_i8.shape[0])
    )
    assert m >= 0, f"moe_gate_up_swiglu_fwht_i8_v3_cpp invalid max_rows={m}"
    if out_h_i8 is not None:
        _require_buf(out_h_i8, m * d_exp, torch.int8, "out_h_i8", device=dev)
        h_i8 = out_h_i8.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_i8 = torch.empty((m, d_exp), dtype=torch.int8, device=dev)
    n_grp = d_exp // 256
    if out_h_scales_grp256 is not None:
        _require_buf(
            out_h_scales_grp256, m * n_grp, torch.float32, "out_h_scales_grp256", device=dev
        )
        h_sc = out_h_scales_grp256.view(-1)[: m * n_grp].view(m, n_grp)
    else:
        h_sc = torch.empty((m, n_grp), dtype=torch.float32, device=dev)
    max_tiles = int(tile_table.shape[0])
    if max_tiles > 0 and m > 0:
        tok_ptr = tok_idx.data_ptr() if tok_idx is not None else 0
        off_ptr = tok_off_gpu.data_ptr() if tok_off_gpu is not None else 0
        nt_ptr = num_tiles_gpu.data_ptr() if num_tiles_gpu is not None else 0
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v3(
            head_x_i8.data_ptr(),
            head_x_scales.data_ptr(),
            tok_ptr,
            off_ptr,
            w_gu_i8.data_ptr(),
            w_gu_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            int(max_tiles),
            nt_ptr,
            h_i8.data_ptr(),
            h_sc.data_ptr(),
            int(m),
            d_in,
            d_exp,
            _stream_ptr(dev),
        )
    return h_i8, h_sc


def moe_down_scatter_i8_v3_cpp(
    h_i8: Tensor,
    h_scales_grp256: Tensor,
    w_dn_i8: Tensor,
    w_dn_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    out_buf: Optional[Tensor] = None,
    tok_idx: Optional[Tensor] = None,
    wts: Optional[Tensor] = None,
    tok_off_gpu: Optional[Tensor] = None,
    num_tiles_gpu: Optional[Tensor] = None,
    mode_tile: int = 0,
) -> Tensor:
    """v0.4 Track D1 2-CTA/SM grouped W_down (grp256) + fused FP32 weighted scatter-add."""
    lib = get_lib()
    assert lib is not None
    assert h_i8.is_cuda, "moe_down_scatter_i8_v3_cpp requires CUDA tensors"
    dev = h_i8.device
    assert h_i8.dtype == torch.int8 and h_i8.is_contiguous(), "h_i8 must be contiguous int8"
    m, d_exp = int(h_i8.shape[0]), int(h_i8.shape[1])
    d_out = int(w_dn_i8.shape[1])
    assert d_exp >= 256 and d_exp % 256 == 0 and d_out >= 128 and d_out % 128 == 0, (
        "moe_down_scatter_i8_v3_cpp requires d_exp>=256,d_exp%256==0,"
        f"d_out>=128,d_out%128==0; got d_exp={d_exp}, d_out={d_out}"
    )
    assert h_scales_grp256.dtype == torch.float32 and h_scales_grp256.is_contiguous(), (
        "h_scales_grp256 must be contiguous float32"
    )
    _require_buf(
        h_scales_grp256, m * (d_exp // 256), torch.float32, "h_scales_grp256", device=dev
    )
    assert w_dn_i8.dtype == torch.int8 and w_dn_i8.is_contiguous(), (
        "w_dn_i8 must be contiguous int8"
    )
    assert w_dn_i8.device == dev, f"w_dn_i8 device {w_dn_i8.device} != {dev}"
    assert w_dn_sc.dtype == torch.float32 and w_dn_sc.is_contiguous(), (
        "w_dn_sc must be contiguous float32"
    )
    assert w_dn_sc.device == dev, f"w_dn_sc device {w_dn_sc.device} != {dev}"
    assert e_ids.dtype == torch.int32 and e_ids.is_contiguous(), "e_ids must be contiguous int32"
    assert e_ids.device == dev, f"e_ids device {e_ids.device} != {dev}"
    assert (
        tile_table.dtype == torch.int32
        and tile_table.is_contiguous()
        and tile_table.ndim == 2
        and int(tile_table.shape[1]) == 3
    ), "tile_table must be contiguous int32 [max_tiles, 3]"
    assert tile_table.device == dev, f"tile_table device {tile_table.device} != {dev}"
    assert int(mode_tile) in (0, 1, 2), f"mode_tile must be 0, 1 or 2; got {mode_tile}"
    use_scatter = (tok_idx is not None) or (wts is not None)
    if use_scatter:
        assert tok_idx is not None and wts is not None, (
            "moe_down_scatter_i8_v3_cpp requires BOTH tok_idx and wts for fused scatter-add"
        )
        assert tok_idx.dtype == torch.int32 and tok_idx.is_contiguous(), (
            "tok_idx must be contiguous int32"
        )
        assert tok_idx.device == dev, f"tok_idx device {tok_idx.device} != {dev}"
        assert wts.dtype == torch.float32 and wts.is_contiguous(), (
            "wts must be contiguous float32"
        )
        assert wts.device == dev, f"wts device {wts.device} != {dev}"
        assert out_buf is not None, (
            "moe_down_scatter_i8_v3_cpp fused scatter-add requires out_buf (2D fp32)"
        )
        assert (
            out_buf.ndim == 2
            and out_buf.is_contiguous()
            and out_buf.dtype == torch.float32
            and out_buf.device == dev
        ), (
            "out_buf must be 2D contiguous float32 on same device; got "
            f"shape={tuple(out_buf.shape)}, dtype={out_buf.dtype}, "
            f"contiguous={out_buf.is_contiguous()}, device={out_buf.device}"
        )
        assert int(out_buf.shape[1]) == d_out, (
            f"out_buf shape[1] {int(out_buf.shape[1])} != d_out {d_out}"
        )
        out = out_buf
        dst_row_stride = int(out_buf.stride(0))
    else:
        if out_buf is not None:
            _require_buf(out_buf, m * d_out, torch.bfloat16, "out_buf", device=dev)
            out = out_buf.view(-1)[: m * d_out].view(m, d_out)
        else:
            out = torch.empty((m, d_out), dtype=torch.bfloat16, device=dev)
        dst_row_stride = d_out
    if tok_off_gpu is not None:
        assert tok_off_gpu.dtype == torch.int32 and tok_off_gpu.is_contiguous(), (
            "tok_off_gpu must be contiguous int32"
        )
        assert tok_off_gpu.device == dev, f"tok_off_gpu device {tok_off_gpu.device} != {dev}"
    if num_tiles_gpu is not None:
        assert num_tiles_gpu.dtype == torch.int32 and num_tiles_gpu.is_contiguous(), (
            "num_tiles_gpu must be contiguous int32"
        )
        assert num_tiles_gpu.device == dev, f"num_tiles_gpu device {num_tiles_gpu.device} != {dev}"
    max_tiles = int(tile_table.shape[0])
    if max_tiles > 0 and m > 0:
        tok_ptr = tok_idx.data_ptr() if tok_idx is not None else 0
        wts_ptr = wts.data_ptr() if wts is not None else 0
        off_ptr = tok_off_gpu.data_ptr() if tok_off_gpu is not None else 0
        nt_ptr = num_tiles_gpu.data_ptr() if num_tiles_gpu is not None else 0
        lib.magi2_moe_down_scatter_i8_v3(
            h_i8.data_ptr(),
            h_scales_grp256.data_ptr(),
            w_dn_i8.data_ptr(),
            w_dn_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            int(max_tiles),
            nt_ptr,
            tok_ptr,
            wts_ptr,
            off_ptr,
            out.data_ptr(),
            int(dst_row_stride),
            int(m),
            d_out,
            d_exp,
            int(mode_tile),
            _stream_ptr(dev),
        )
    return out


def moe_gate_up_swiglu_fwht_i8_v31_cpp(
    head_x_i8: Tensor,
    head_x_scales: Tensor,
    w_gu_i8: Tensor,
    w_gu_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    *,
    tok_idx: Optional[Tensor] = None,
    tmp_h_bf16: Optional[Tensor] = None,
    out_h_i8: Optional[Tensor] = None,
    out_h_scales: Optional[Tensor] = None,
    max_rows: Optional[int] = None,
) -> tuple[Tensor, Tensor]:
    """v0.4.0 Track D1-v3.1: BM=128 3-stage 2-CTA/SM fused indirect gather + W_gu + SwiGLU7 + FWHT-256."""
    lib = get_lib()
    assert lib is not None
    assert head_x_i8.is_cuda, "moe_gate_up_swiglu_fwht_i8_v31_cpp requires CUDA tensors"
    dev = head_x_i8.device
    assert head_x_i8.ndim == 2 and head_x_i8.dtype == torch.int8 and head_x_i8.is_contiguous(), (
        "head_x_i8 must be contiguous int8 2D [src_rows, d_in]"
    )
    src_rows, d_in = int(head_x_i8.shape[0]), int(head_x_i8.shape[1])
    assert d_in >= 128 and d_in % 64 == 0, (
        f"moe_gate_up_swiglu_fwht_i8_v31_cpp requires d_in>=128,d_in%64==0; got d_in={d_in}"
    )
    assert head_x_scales.ndim == 1 and head_x_scales.dtype == torch.float32 and head_x_scales.is_contiguous(), (
        "head_x_scales must be contiguous float32 1D"
    )
    assert int(head_x_scales.numel()) >= src_rows, (
        f"head_x_scales numel {int(head_x_scales.numel())} < src_rows {src_rows}"
    )
    assert w_gu_i8.ndim == 3 and w_gu_i8.dtype == torch.int8 and w_gu_i8.is_contiguous(), (
        "w_gu_i8 must be contiguous int8 3D [b_act, 2*d_exp, d_in]"
    )
    assert int(w_gu_i8.shape[2]) == d_in, (
        f"w_gu_i8 shape[2] {int(w_gu_i8.shape[2])} != d_in {d_in}"
    )
    d_exp = int(w_gu_i8.shape[1]) // 2
    assert d_exp >= 256 and d_exp % 256 == 0, (
        f"moe_gate_up_swiglu_fwht_i8_v31_cpp requires d_exp>=256,d_exp%256==0; got d_exp={d_exp}"
    )
    assert w_gu_sc.ndim == 2 and w_gu_sc.dtype == torch.float32 and w_gu_sc.is_contiguous(), (
        "w_gu_sc must be contiguous float32 2D"
    )
    assert e_ids.dtype == torch.int32 and e_ids.is_contiguous(), "e_ids must be contiguous int32"
    assert (
        tile_table.dtype == torch.int32
        and tile_table.is_contiguous()
        and tile_table.ndim == 2
        and int(tile_table.shape[1]) == 3
    ), "tile_table must be contiguous int32 [num_tiles, 3]"
    for name, t in (
        ("head_x_scales", head_x_scales),
        ("w_gu_i8", w_gu_i8),
        ("w_gu_sc", w_gu_sc),
        ("e_ids", e_ids),
        ("tile_table", tile_table),
    ):
        assert t.device == dev, f"{name} device {t.device} != {dev}"
    if tok_idx is not None:
        assert tok_idx.dtype == torch.int32 and tok_idx.is_contiguous(), (
            "tok_idx must be contiguous int32"
        )
        assert tok_idx.device == dev, f"tok_idx device {tok_idx.device} != {dev}"
        m = int(max_rows) if max_rows is not None else int(tok_idx.numel())
        assert int(tok_idx.numel()) >= m, (
            f"tok_idx numel {int(tok_idx.numel())} < m {m}"
        )
    else:
        m = src_rows if max_rows is None else int(max_rows)
        assert m <= src_rows, f"m {m} > src_rows {src_rows}"
    if tmp_h_bf16 is not None:
        _require_buf(tmp_h_bf16, m * d_exp, torch.bfloat16, "tmp_h_bf16", device=dev)
        h_tmp = tmp_h_bf16.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_tmp = torch.empty((m, d_exp), dtype=torch.bfloat16, device=dev)
    if out_h_i8 is not None:
        _require_buf(out_h_i8, m * d_exp, torch.int8, "out_h_i8", device=dev)
        h_i8 = out_h_i8.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_i8 = torch.empty((m, d_exp), dtype=torch.int8, device=dev)
    if out_h_scales is not None:
        _require_buf(out_h_scales, m, torch.float32, "out_h_scales", device=dev)
        h_sc = out_h_scales.view(-1)[:m]
    else:
        h_sc = torch.empty((m,), dtype=torch.float32, device=dev)
    num_tiles = int(tile_table.shape[0])
    if num_tiles > 0 and m > 0:
        tok_ptr = tok_idx.data_ptr() if tok_idx is not None else 0
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v31(
            head_x_i8.data_ptr(),
            head_x_scales.data_ptr(),
            tok_ptr,
            w_gu_i8.data_ptr(),
            w_gu_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            num_tiles,
            h_tmp.data_ptr(),
            h_i8.data_ptr(),
            h_sc.data_ptr(),
            int(m),
            d_in,
            d_exp,
            _stream_ptr(dev),
        )
    return h_i8, h_sc


def moe_gate_up_swiglu_fwht_i8_v32_cpp(
    head_x_i8: Tensor,
    head_x_scales: Tensor,
    w_gu_i8: Tensor,
    w_gu_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    *,
    tok_idx: Optional[Tensor] = None,
    tmp_h_i8: Optional[Tensor] = None,
    tmp_h_sc_f16: Optional[Tensor] = None,
    tmp_h_bf16: Optional[Tensor] = None,
    out_h_i8: Optional[Tensor] = None,
    out_h_scales: Optional[Tensor] = None,
    max_rows: Optional[int] = None,
    mode: int = 0,
) -> tuple[Tensor, Tensor]:
    """v0.5 Track E2: INT8-staged W_gu + SwiGLU7 -> FWHT-256 -> per-token INT8 H (mode 0=2-pass, 1=sim64, 2=sim64_bf16)."""
    lib = get_lib()
    assert lib is not None
    assert mode in (0, 1, 2), f"moe_gate_up_swiglu_fwht_i8_v32_cpp mode must be 0, 1 or 2; got {mode}"
    assert head_x_i8.is_cuda, "moe_gate_up_swiglu_fwht_i8_v32_cpp requires CUDA tensors"
    dev = head_x_i8.device
    assert head_x_i8.ndim == 2 and head_x_i8.dtype == torch.int8 and head_x_i8.is_contiguous(), (
        "head_x_i8 must be contiguous int8 2D [src_rows, d_in]"
    )
    src_rows, d_in = int(head_x_i8.shape[0]), int(head_x_i8.shape[1])
    assert d_in >= 128 and d_in % 64 == 0, (
        f"moe_gate_up_swiglu_fwht_i8_v32_cpp requires d_in>=128,d_in%64==0; got d_in={d_in}"
    )
    assert head_x_scales.ndim == 1 and head_x_scales.dtype == torch.float32 and head_x_scales.is_contiguous(), (
        "head_x_scales must be contiguous float32 1D"
    )
    assert int(head_x_scales.numel()) >= src_rows, (
        f"head_x_scales numel {int(head_x_scales.numel())} < src_rows {src_rows}"
    )
    assert w_gu_i8.ndim == 3 and w_gu_i8.dtype == torch.int8 and w_gu_i8.is_contiguous(), (
        "w_gu_i8 must be contiguous int8 3D [b_act, 2*d_exp, d_in]"
    )
    assert int(w_gu_i8.shape[2]) == d_in, (
        f"w_gu_i8 shape[2] {int(w_gu_i8.shape[2])} != d_in {d_in}"
    )
    d_exp = int(w_gu_i8.shape[1]) // 2
    assert int(w_gu_i8.shape[1]) == 2 * d_exp, (
        f"w_gu_i8 shape[1] {int(w_gu_i8.shape[1])} must be even (2*d_exp); got d_exp={d_exp}"
    )
    assert d_exp >= 256 and d_exp % 256 == 0, (
        f"moe_gate_up_swiglu_fwht_i8_v32_cpp requires d_exp>=256,d_exp%256==0; got d_exp={d_exp}"
    )
    assert w_gu_sc.ndim == 2 and w_gu_sc.dtype == torch.float32 and w_gu_sc.is_contiguous(), (
        "w_gu_sc must be contiguous float32 2D"
    )
    assert int(w_gu_sc.shape[1]) == 2 * d_exp, (
        f"w_gu_sc shape[1] {int(w_gu_sc.shape[1])} != 2*d_exp {2 * d_exp}"
    )
    assert e_ids.ndim == 1 and e_ids.dtype == torch.int32 and e_ids.is_contiguous(), (
        "e_ids must be contiguous int32 1D"
    )
    assert int(e_ids.numel()) >= int(w_gu_i8.shape[0]), (
        f"e_ids numel {int(e_ids.numel())} < w_gu_i8.shape[0] {int(w_gu_i8.shape[0])}"
    )
    assert (
        tile_table.dtype == torch.int32
        and tile_table.is_contiguous()
        and tile_table.ndim == 2
        and int(tile_table.shape[1]) == 3
    ), "tile_table must be contiguous int32 [num_tiles, 3]"
    for name, t in (
        ("head_x_scales", head_x_scales),
        ("w_gu_i8", w_gu_i8),
        ("w_gu_sc", w_gu_sc),
        ("e_ids", e_ids),
        ("tile_table", tile_table),
    ):
        assert t.device == dev, f"{name} device {t.device} != {dev}"
    if tok_idx is not None:
        assert tok_idx.dtype == torch.int32 and tok_idx.is_contiguous(), (
            "tok_idx must be contiguous int32"
        )
        assert tok_idx.device == dev, f"tok_idx device {tok_idx.device} != {dev}"
        m = int(max_rows) if max_rows is not None else int(tok_idx.numel())
        assert int(tok_idx.numel()) >= m, (
            f"tok_idx numel {int(tok_idx.numel())} < m {m}"
        )
    else:
        m = src_rows if max_rows is None else int(max_rows)
        assert m <= src_rows, f"m {m} > src_rows {src_rows}"
    assert m >= 0, f"m must be non-negative; got m={m}"
    if mode == 2:
        # 1-pass sim64_bf16: Tmp_h_i8 holds [M, D_exp] bf16, Tmp_h_sc_f16 is nullptr (0).
        assert tmp_h_i8 is None and tmp_h_sc_f16 is None, (
            "moe_gate_up_swiglu_fwht_i8_v32_cpp mode=2 (sim64_bf16) must not receive tmp_h_i8/tmp_h_sc_f16 scratch"
        )
        if tmp_h_bf16 is not None:
            _require_buf(tmp_h_bf16, m * d_exp, torch.bfloat16, "tmp_h_bf16", device=dev)
            h_tmp = tmp_h_bf16.view(-1)[: m * d_exp].view(m, d_exp)
        else:
            h_tmp = torch.empty((m, d_exp), dtype=torch.bfloat16, device=dev)
        h_tmp_sc_ptr = 0
    else:
        assert tmp_h_bf16 is None, (
            "moe_gate_up_swiglu_fwht_i8_v32_cpp mode in (0, 1) must not receive tmp_h_bf16 scratch"
        )
        sc_cols = d_exp // 128 if mode == 0 else d_exp // 64
        if tmp_h_i8 is not None:
            _require_buf(tmp_h_i8, m * d_exp, torch.int8, "tmp_h_i8", device=dev)
            h_tmp = tmp_h_i8.view(-1)[: m * d_exp].view(m, d_exp)
        else:
            h_tmp = torch.empty((m, d_exp), dtype=torch.int8, device=dev)
        if tmp_h_sc_f16 is not None:
            _require_buf(tmp_h_sc_f16, m * sc_cols, torch.float16, "tmp_h_sc_f16", device=dev)
            h_tmp_sc = tmp_h_sc_f16.view(-1)[: m * sc_cols].view(m, sc_cols)
        else:
            h_tmp_sc = torch.empty((m, sc_cols), dtype=torch.float16, device=dev)
        h_tmp_sc_ptr = h_tmp_sc.data_ptr()
    if out_h_i8 is not None:
        _require_buf(out_h_i8, m * d_exp, torch.int8, "out_h_i8", device=dev)
        h_i8 = out_h_i8.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_i8 = torch.empty((m, d_exp), dtype=torch.int8, device=dev)
    if out_h_scales is not None:
        _require_buf(out_h_scales, m, torch.float32, "out_h_scales", device=dev)
        h_sc = out_h_scales.view(-1)[:m]
    else:
        h_sc = torch.empty((m,), dtype=torch.float32, device=dev)
    num_tiles = int(tile_table.shape[0])
    if num_tiles > 0 and m > 0:
        tok_ptr = tok_idx.data_ptr() if tok_idx is not None else 0
        lib.magi2_moe_gate_up_swiglu_fwht_i8_v32(
            head_x_i8.data_ptr(),
            head_x_scales.data_ptr(),
            tok_ptr,
            w_gu_i8.data_ptr(),
            w_gu_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            num_tiles,
            h_tmp.data_ptr(),
            h_tmp_sc_ptr,
            h_i8.data_ptr(),
            h_sc.data_ptr(),
            int(m),
            d_in,
            d_exp,
            int(mode),
            _stream_ptr(dev),
        )
    return h_i8, h_sc


def moe_down_scatter_i8_64x256_pertok_cpp(
    h_i8: Tensor,
    h_scales: Tensor,
    w_dn_i8: Tensor,
    w_dn_sc: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    *,
    out_buf: Optional[Tensor] = None,
    tok_idx: Optional[Tensor] = None,
    wts: Optional[Tensor] = None,
) -> Tensor:
    """v0.4.0 Track D1-v3.1: BM=64 3-stage 2-CTA/SM W_down + coalesced FP32 scatter / BF16 writeback."""
    lib = get_lib()
    assert lib is not None
    assert h_i8.is_cuda, "moe_down_scatter_i8_64x256_pertok_cpp requires CUDA tensors"
    dev = h_i8.device
    assert h_i8.ndim == 2 and h_i8.dtype == torch.int8 and h_i8.is_contiguous(), (
        "h_i8 must be contiguous int8 2D [m, d_exp]"
    )
    m, d_exp = int(h_i8.shape[0]), int(h_i8.shape[1])
    assert d_exp >= 128 and d_exp % 64 == 0, (
        f"moe_down_scatter_i8_64x256_pertok_cpp requires d_exp>=128,d_exp%64==0; got d_exp={d_exp}"
    )
    assert h_scales.ndim == 1 and h_scales.dtype == torch.float32 and h_scales.is_contiguous(), (
        "h_scales must be contiguous float32 1D"
    )
    assert int(h_scales.numel()) >= m, (
        f"h_scales numel {int(h_scales.numel())} < m {m}"
    )
    assert w_dn_i8.ndim == 3 and w_dn_i8.dtype == torch.int8 and w_dn_i8.is_contiguous(), (
        "w_dn_i8 must be contiguous int8 3D [b_act, d_out, d_exp]"
    )
    assert int(w_dn_i8.shape[2]) == d_exp, (
        f"w_dn_i8 shape[2] {int(w_dn_i8.shape[2])} != d_exp {d_exp}"
    )
    d_out = int(w_dn_i8.shape[1])
    assert d_out >= 256 and d_out % 256 == 0, (
        f"moe_down_scatter_i8_64x256_pertok_cpp requires d_out>=256,d_out%256==0; got d_out={d_out}"
    )
    assert w_dn_sc.ndim == 2 and w_dn_sc.dtype == torch.float32 and w_dn_sc.is_contiguous(), (
        "w_dn_sc must be contiguous float32 2D"
    )
    assert e_ids.dtype == torch.int32 and e_ids.is_contiguous(), "e_ids must be contiguous int32"
    assert (
        tile_table.dtype == torch.int32
        and tile_table.is_contiguous()
        and tile_table.ndim == 2
        and int(tile_table.shape[1]) == 3
    ), "tile_table must be contiguous int32 [num_tiles, 3]"
    assert (tok_idx is None) == (wts is None), (
        "moe_down_scatter_i8_64x256_pertok_cpp requires BOTH tok_idx and wts for fused scatter-add"
    )
    for name, t in (
        ("h_scales", h_scales),
        ("w_dn_i8", w_dn_i8),
        ("w_dn_sc", w_dn_sc),
        ("e_ids", e_ids),
        ("tile_table", tile_table),
    ):
        assert t.device == dev, f"{name} device {t.device} != {dev}"
    if tok_idx is not None:
        assert tok_idx.dtype == torch.int32 and tok_idx.is_contiguous(), (
            "tok_idx must be contiguous int32"
        )
        assert tok_idx.device == dev, f"tok_idx device {tok_idx.device} != {dev}"
        assert int(tok_idx.numel()) >= m, (
            f"tok_idx numel {int(tok_idx.numel())} < m {m}"
        )
        assert wts.dtype == torch.float32 and wts.is_contiguous(), (
            "wts must be contiguous float32"
        )
        assert wts.device == dev, f"wts device {wts.device} != {dev}"
        assert int(wts.numel()) >= m, f"wts numel {int(wts.numel())} < m {m}"
        assert out_buf is not None, (
            "moe_down_scatter_i8_64x256_pertok_cpp fused scatter-add requires out_buf (2D fp32)"
        )
        assert (
            out_buf.ndim == 2
            and out_buf.is_contiguous()
            and out_buf.dtype == torch.float32
            and out_buf.device == dev
        ), (
            "out_buf must be 2D contiguous float32 on same device; got "
            f"shape={tuple(out_buf.shape)}, dtype={out_buf.dtype}, "
            f"contiguous={out_buf.is_contiguous()}, device={out_buf.device}"
        )
        assert int(out_buf.shape[1]) == d_out, (
            f"out_buf shape[1] {int(out_buf.shape[1])} != d_out {d_out}"
        )
        out = out_buf
        dst_row_stride = int(out_buf.stride(0))
    else:
        if out_buf is not None:
            _require_buf(out_buf, m * d_out, torch.bfloat16, "out_buf", device=dev)
            out = out_buf.view(-1)[: m * d_out].view(m, d_out)
        else:
            out = torch.empty((m, d_out), dtype=torch.bfloat16, device=dev)
        dst_row_stride = d_out
    num_tiles = int(tile_table.shape[0])
    if num_tiles > 0 and m > 0:
        tok_ptr = tok_idx.data_ptr() if tok_idx is not None else 0
        wts_ptr = wts.data_ptr() if wts is not None else 0
        lib.magi2_moe_down_scatter_i8_64x256_pertok(
            h_i8.data_ptr(),
            h_scales.data_ptr(),
            w_dn_i8.data_ptr(),
            w_dn_sc.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            num_tiles,
            tok_ptr,
            wts_ptr,
            out.data_ptr(),
            int(dst_row_stride),
            int(m),
            d_out,
            d_exp,
            _stream_ptr(dev),
        )
    return out


def sage_attn_v4_ws_bytes(valid: int, hq: int, hkv: int, enable_sparse: bool = False) -> int:
    lib = get_lib()
    if lib is None:
        return 0
    return int(
        lib.magi2_sage_attn_v4_ws_bytes(int(valid), int(hq), int(hkv), 1 if enable_sparse else 0)
    )


def sage_attn_v4_d128_cpp(
    q_hnd: Tensor,
    k_hnd: Tensor,
    v_hnd: Tensor,
    sinks_f32: Tensor,
    out_shd: Tensor,
    ws: Tensor,
    out_h_lo: int = 0,
    sm_scale: Optional[float] = None,
    sparse_top_p: float = 1.0,
    sparse_local_radius: int = 16,
    sparse_protected_tail: int = 0,
) -> Tensor:
    """v0.3 SageAttention-2 v4 HND entry (dense or native block-sparse)."""
    lib = get_lib()
    assert lib is not None
    hq, valid, d = (int(q_hnd.shape[i]) for i in range(3))
    hkv = int(k_hnd.shape[0])
    assert d == 128
    out_h_tot = int(out_shd.shape[1])
    if valid == 0 or hq == 0 or hkv == 0:
        return out_shd
    assert hq >= hkv and (hq % hkv) == 0, (
        f"sage_attn_v4_d128_cpp requires hq>=hkv and hq%hkv==0, got hq={hq}, hkv={hkv}"
    )
    assert out_h_lo >= 0 and out_h_lo + hq <= out_h_tot, (
        f"sage_attn_v4_d128_cpp out_h slice [{out_h_lo},{out_h_lo + hq}) exceeds out_h_tot={out_h_tot}"
    )
    assert out_shd.shape[0] >= valid, f"out_shd rows {out_shd.shape[0]} < valid {valid}"
    sinks = sinks_f32.float().contiguous()
    if sm_scale is None:
        sm_scale = 128.0 ** -0.5
    ws_bytes = int(ws.numel()) * int(ws.element_size())
    lib.magi2_sage_attn_v4_d128(
        q_hnd.data_ptr(),
        k_hnd.data_ptr(),
        v_hnd.data_ptr(),
        sinks.data_ptr(),
        out_shd.data_ptr(),
        ws.data_ptr(),
        ws_bytes,
        valid,
        hq,
        hkv,
        int(out_h_lo),
        out_h_tot,
        float(sm_scale),
        float(sparse_top_p),
        int(sparse_local_radius),
        int(sparse_protected_tail),
        _stream_ptr(q_hnd.device),
    )
    return out_shd


def sage_attn_from_packed_qkv_d128_cpp(
    recv_qkv: Tensor,
    sinks_f32: Tensor,
    out_shd: Tensor,
    ws: Tensor,
    valid: int,
    q_cnt: int,
    kv_cnt: int,
    kv_shared_reuse: bool = False,
    out_h_lo: int = 0,
    sm_scale: Optional[float] = None,
    sparse_top_p: float = 1.0,
    sparse_local_radius: int = 16,
    sparse_protected_tail: int = 0,
) -> Tensor:
    """v0.3 zero-copy packed-QKV SageAttention-2 v4 entry."""
    lib = get_lib()
    assert lib is not None
    assert recv_qkv.is_contiguous() and out_shd.is_contiguous(), (
        "sage_attn_from_packed_qkv_d128_cpp requires contiguous recv_qkv and out_shd"
    )
    assert int(recv_qkv.shape[2]) == 128 and int(out_shd.shape[2]) == 128
    assert recv_qkv.dtype == torch.bfloat16, f"sage_attn_from_packed_qkv_d128_cpp requires bfloat16 recv_qkv, got {recv_qkv.dtype}"
    assert int(recv_qkv.shape[1]) == int(q_cnt) + 2 * int(kv_cnt), (
        f"sage_attn_from_packed_qkv_d128_cpp recv_qkv.shape[1]={recv_qkv.shape[1]} != q_cnt+2*kv_cnt={int(q_cnt) + 2 * int(kv_cnt)}"
    )
    assert int(sinks_f32.numel()) >= int(q_cnt), (
        f"sage_attn_from_packed_qkv_d128_cpp sinks numel {sinks_f32.numel()} < q_cnt {q_cnt}"
    )
    out_h_tot = int(out_shd.shape[1])
    if valid <= 0 or q_cnt <= 0:
        return out_shd
    assert out_h_lo >= 0 and out_h_lo + q_cnt <= out_h_tot, (
        f"sage_attn_from_packed_qkv_d128_cpp out_h slice [{out_h_lo},{out_h_lo + q_cnt}) "
        f"exceeds out_h_tot={out_h_tot}"
    )
    assert int(recv_qkv.shape[0]) >= valid and int(out_shd.shape[0]) >= valid
    sinks = sinks_f32.float().contiguous()
    if sm_scale is None:
        sm_scale = 128.0 ** -0.5
    ws_bytes = int(ws.numel()) * int(ws.element_size())
    lib.magi2_sage_attn_from_packed_qkv_d128(
        recv_qkv.data_ptr(),
        sinks.data_ptr(),
        out_shd.data_ptr(),
        ws.data_ptr(),
        ws_bytes,
        int(valid),
        int(q_cnt),
        int(kv_cnt),
        1 if kv_shared_reuse else 0,
        int(out_h_lo),
        out_h_tot,
        float(sm_scale),
        float(sparse_top_p),
        int(sparse_local_radius),
        int(sparse_protected_tail),
        _stream_ptr(recv_qkv.device),
    )
    return out_shd


def cache_quant_bf16_to_i8_cpp(
    in_bf16: Tensor,
    out_i8: Optional[Tensor] = None,
    out_scales: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Row-wise INT8 quantization of BF16 cache tensor [rows, D] (D%8==0)."""
    lib = get_lib()
    assert lib is not None
    assert in_bf16.dtype == torch.bfloat16 and in_bf16.is_contiguous(), (
        "cache_quant_bf16_to_i8_cpp requires contiguous bfloat16 input"
    )
    rows, d = int(in_bf16.shape[0]), int(in_bf16.shape[1])
    assert d % 8 == 0, f"cache_quant_bf16_to_i8_cpp requires D%8==0, got D={d}"
    if out_i8 is not None:
        _require_buf(out_i8, rows * d, torch.int8, "out_i8", device=in_bf16.device)
        o_i8 = out_i8.view(-1)[: rows * d].view(rows, d)
    else:
        o_i8 = torch.empty((rows, d), dtype=torch.int8, device=in_bf16.device)
    if out_scales is not None:
        _require_buf(out_scales, rows, torch.float32, "out_scales", device=in_bf16.device)
        o_sc = out_scales.view(-1)[:rows]
    else:
        o_sc = torch.empty((rows,), dtype=torch.float32, device=in_bf16.device)
    lib.magi2_cache_quant_bf16_to_i8(
        in_bf16.data_ptr(), o_i8.data_ptr(), o_sc.data_ptr(), rows, d, _stream_ptr(in_bf16.device)
    )
    return o_i8, o_sc


def cache_rel_l1_i8_cpp(
    cur_bf16: Tensor,
    prev_i8: Tensor,
    prev_scales: Tensor,
    r0: int,
    r1: int,
    out_num_den: Optional[Tensor] = None,
) -> Tensor:
    """Single-pass GPU relative L1 over rows [r0, r1) -> [2] float64 (num, den)."""
    lib = get_lib()
    assert lib is not None
    assert cur_bf16.dtype == torch.bfloat16 and cur_bf16.is_contiguous(), (
        "cache_rel_l1_i8_cpp requires contiguous bfloat16 cur_bf16"
    )
    rows, d = int(cur_bf16.shape[0]), int(cur_bf16.shape[1])
    assert d % 8 == 0, f"cache_rel_l1_i8_cpp requires D%8==0, got D={d}"
    assert 0 <= int(r0) <= int(r1) <= rows, (
        f"cache_rel_l1_i8_cpp invalid row range [{r0},{r1}) for rows={rows}"
    )
    assert prev_i8.dtype == torch.int8 and prev_i8.is_contiguous(), (
        "cache_rel_l1_i8_cpp requires contiguous int8 prev_i8"
    )
    assert prev_scales.dtype == torch.float32 and prev_scales.is_contiguous(), (
        "cache_rel_l1_i8_cpp requires contiguous float32 prev_scales"
    )
    _require_buf(prev_i8, rows * d, torch.int8, "prev_i8", device=cur_bf16.device)
    _require_buf(prev_scales, rows, torch.float32, "prev_scales", device=cur_bf16.device)
    if out_num_den is not None:
        _require_buf(out_num_den, 2, torch.float64, "out_num_den", device=cur_bf16.device)
        out = out_num_den.view(-1)[:2]
    else:
        out = torch.empty((2,), dtype=torch.float64, device=cur_bf16.device)
    lib.magi2_cache_rel_l1_i8(
        cur_bf16.data_ptr(),
        prev_i8.data_ptr(),
        prev_scales.data_ptr(),
        out.data_ptr(),
        int(r0),
        int(r1),
        d,
        _stream_ptr(cur_bf16.device),
    )
    return out


def cache_sub_to_i8_cpp(
    res_bf16: Tensor,
    h2_i8: Tensor,
    h2_scales: Tensor,
    out_r_i8: Optional[Tensor] = None,
    out_r_scales: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Row-wise INT8 quantization of (res_bf16 - dequant(h2_i8)) -> residual INT8 + scales."""
    lib = get_lib()
    assert lib is not None
    assert res_bf16.dtype == torch.bfloat16 and res_bf16.is_contiguous(), (
        "cache_sub_to_i8_cpp requires contiguous bfloat16 res_bf16"
    )
    rows, d = int(res_bf16.shape[0]), int(res_bf16.shape[1])
    assert d % 8 == 0, f"cache_sub_to_i8_cpp requires D%8==0, got D={d}"
    assert h2_i8.dtype == torch.int8 and h2_i8.is_contiguous(), (
        "cache_sub_to_i8_cpp requires contiguous int8 h2_i8"
    )
    assert h2_scales.dtype == torch.float32 and h2_scales.is_contiguous(), (
        "cache_sub_to_i8_cpp requires contiguous float32 h2_scales"
    )
    _require_buf(h2_i8, rows * d, torch.int8, "h2_i8", device=res_bf16.device)
    _require_buf(h2_scales, rows, torch.float32, "h2_scales", device=res_bf16.device)
    if out_r_i8 is not None:
        _require_buf(out_r_i8, rows * d, torch.int8, "out_r_i8", device=res_bf16.device)
        o_i8 = out_r_i8.view(-1)[: rows * d].view(rows, d)
    else:
        o_i8 = torch.empty((rows, d), dtype=torch.int8, device=res_bf16.device)
    if out_r_scales is not None:
        _require_buf(out_r_scales, rows, torch.float32, "out_r_scales", device=res_bf16.device)
        o_sc = out_r_scales.view(-1)[:rows]
    else:
        o_sc = torch.empty((rows,), dtype=torch.float32, device=res_bf16.device)
    lib.magi2_cache_sub_to_i8(
        res_bf16.data_ptr(),
        h2_i8.data_ptr(),
        h2_scales.data_ptr(),
        o_i8.data_ptr(),
        o_sc.data_ptr(),
        rows,
        d,
        _stream_ptr(res_bf16.device),
    )
    return o_i8, o_sc


def cache_taylor_add_i8_inplace_cpp(
    x_inout_bf16: Tensor,
    r0_i8: Tensor,
    r0_sc: Tensor,
    w0: float = 1.0,
    r1_i8: Optional[Tensor] = None,
    r1_sc: Optional[Tensor] = None,
    w1: float = 0.0,
    r2_i8: Optional[Tensor] = None,
    r2_sc: Optional[Tensor] = None,
    w2: float = 0.0,
) -> Tensor:
    """In-place X_bf16 += w0*R0 + w1*R1 + w2*R2 (R1/R2 optional)."""
    lib = get_lib()
    assert lib is not None
    assert x_inout_bf16.dtype == torch.bfloat16 and x_inout_bf16.is_contiguous(), (
        "cache_taylor_add_i8_inplace_cpp requires contiguous bfloat16 x_inout_bf16"
    )
    rows, d = int(x_inout_bf16.shape[0]), int(x_inout_bf16.shape[1])
    assert d % 8 == 0, f"cache_taylor_add_i8_inplace_cpp requires D%8==0, got D={d}"
    assert r0_i8.dtype == torch.int8 and r0_i8.is_contiguous(), (
        "cache_taylor_add_i8_inplace_cpp requires contiguous int8 r0_i8"
    )
    assert r0_sc.dtype == torch.float32 and r0_sc.is_contiguous(), (
        "cache_taylor_add_i8_inplace_cpp requires contiguous float32 r0_sc"
    )
    _require_buf(r0_i8, rows * d, torch.int8, "r0_i8", device=x_inout_bf16.device)
    _require_buf(r0_sc, rows, torch.float32, "r0_sc", device=x_inout_bf16.device)
    r1_ptr = r1_sc_ptr = r2_ptr = r2_sc_ptr = 0
    if r1_i8 is not None:
        assert r1_sc is not None, "r1_sc required when r1_i8 is provided"
        _require_buf(r1_i8, rows * d, torch.int8, "r1_i8", device=x_inout_bf16.device)
        _require_buf(r1_sc, rows, torch.float32, "r1_sc", device=x_inout_bf16.device)
        assert r1_i8.is_contiguous() and r1_sc.is_contiguous()
        r1_ptr, r1_sc_ptr = r1_i8.data_ptr(), r1_sc.data_ptr()
    if r2_i8 is not None:
        assert r2_sc is not None, "r2_sc required when r2_i8 is provided"
        _require_buf(r2_i8, rows * d, torch.int8, "r2_i8", device=x_inout_bf16.device)
        _require_buf(r2_sc, rows, torch.float32, "r2_sc", device=x_inout_bf16.device)
        assert r2_i8.is_contiguous() and r2_sc.is_contiguous()
        r2_ptr, r2_sc_ptr = r2_i8.data_ptr(), r2_sc.data_ptr()
    lib.magi2_cache_taylor_add_i8_inplace(
        x_inout_bf16.data_ptr(),
        r0_i8.data_ptr(),
        r0_sc.data_ptr(),
        float(w0),
        r1_ptr,
        r1_sc_ptr,
        float(w1),
        r2_ptr,
        r2_sc_ptr,
        float(w2),
        rows,
        d,
        _stream_ptr(x_inout_bf16.device),
    )
    return x_inout_bf16


# --- v0.6 Track F1/F3/F4/F5b typed wrappers ---

def dual_island_all_to_all_fp8_mixed(
    recv: Tensor,
    send: Tensor,
    rank_off_bytes,
    rank_len_bytes,
    *,
    is_h2s: bool = False,
) -> bool:
    """v0.6 Track F1 modality-aware mixed-precision cross-island FP8/BF16 Dual-Island A2A."""
    _validate_a2a_tensors(send, recv)
    assert len(rank_off_bytes) == 4 and len(rank_len_bytes) == 4, (
        "dual_island_all_to_all_fp8_mixed requires 4-rank off/len byte spans"
    )
    if send.dtype != torch.bfloat16 or recv.dtype != torch.bfloat16:
        return False
    ensure_lut_init(send.device)
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    if q_bytes % 256 != 0:
        return False
    if q_bytes == 0:
        return True
    lib.magi2_a2a_run_fp8_mixed(
        h,
        send.data_ptr(),
        recv.data_ptr(),
        q_bytes,
        int(rank_off_bytes[0]),
        int(rank_off_bytes[1]),
        int(rank_off_bytes[2]),
        int(rank_off_bytes[3]),
        int(rank_len_bytes[0]),
        int(rank_len_bytes[1]),
        int(rank_len_bytes[2]),
        int(rank_len_bytes[3]),
        1 if is_h2s else 0,
        _stream_ptr(send.device),
    )
    return True


def dual_island_all_to_all_async_fp8_mixed(
    recv: Tensor,
    send: Tensor,
    slot_id: int,
    rank_off_bytes,
    rank_len_bytes,
    *,
    is_h2s: bool = False,
) -> bool:
    """v0.6 Track F1 async modality-aware mixed-precision cross-island Dual-Island A2A (slot_id 0..7)."""
    _validate_a2a_tensors(send, recv)
    if not (0 <= int(slot_id) < 8):
        raise ValueError(
            f"dual_island_all_to_all_async_fp8_mixed slot_id {slot_id} out of range 0..7"
        )
    assert len(rank_off_bytes) == 4 and len(rank_len_bytes) == 4, (
        "dual_island_all_to_all_async_fp8_mixed requires 4-rank off/len byte spans"
    )
    if send.dtype != torch.bfloat16 or recv.dtype != torch.bfloat16:
        return False
    ensure_lut_init(send.device)
    h = _A2A_HANDLE
    lib = get_lib()
    if not h or lib is None:
        return False
    total_bytes = send.numel() * send.element_size()
    if total_bytes % 4 != 0:
        return False
    q_bytes = total_bytes // 4
    if q_bytes % 256 != 0:
        return False
    lib.magi2_a2a_run_async_fp8_mixed(
        h,
        send.data_ptr(),
        recv.data_ptr(),
        q_bytes,
        int(rank_off_bytes[0]),
        int(rank_off_bytes[1]),
        int(rank_off_bytes[2]),
        int(rank_off_bytes[3]),
        int(rank_len_bytes[0]),
        int(rank_len_bytes[1]),
        int(rank_len_bytes[2]),
        int(rank_len_bytes[3]),
        1 if is_h2s else 0,
        _stream_ptr(send.device),
        int(slot_id),
    )
    return True


def moe_gate_up_swiglu_fwht_w4_sim64_cpp(
    head_x_i8: Tensor,
    head_x_scales: Tensor,
    w_gu_q: Tensor,
    w_gu_sr: Tensor,
    w_gu_sc: Tensor,
    w_gu_cb: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    *,
    tok_idx: Optional[Tensor] = None,
    tmp_h_bf16: Optional[Tensor] = None,
    out_h_i8: Optional[Tensor] = None,
    out_h_scales: Optional[Tensor] = None,
    max_rows: Optional[int] = None,
) -> tuple[Tensor, Tensor]:
    """v0.6 Track F3 fused on-the-fly W4A8->INT8 Gate+Up + SwiGLU7 + FWHT-256 (sim64)."""
    lib = get_lib()
    assert lib is not None
    ensure_lut_init(head_x_i8.device)
    assert head_x_i8.is_cuda, "moe_gate_up_swiglu_fwht_w4_sim64_cpp requires CUDA tensors"
    dev = head_x_i8.device
    assert head_x_i8.ndim == 2 and head_x_i8.dtype == torch.int8 and head_x_i8.is_contiguous(), (
        "head_x_i8 must be contiguous int8 2D [src_rows, d_in]"
    )
    src_rows, d_in = int(head_x_i8.shape[0]), int(head_x_i8.shape[1])
    assert d_in >= 128 and d_in % 64 == 0, (
        f"moe_gate_up_swiglu_fwht_w4_sim64_cpp requires d_in>=128,d_in%64==0; got d_in={d_in}"
    )
    assert head_x_scales.ndim == 1 and head_x_scales.dtype == torch.float32 and head_x_scales.is_contiguous(), (
        "head_x_scales must be contiguous float32 1D"
    )
    assert int(head_x_scales.numel()) >= src_rows, (
        f"head_x_scales numel {int(head_x_scales.numel())} < src_rows {src_rows}"
    )
    assert w_gu_q.ndim == 3 and w_gu_q.dtype in (torch.uint8, torch.int8) and w_gu_q.is_contiguous(), (
        "w_gu_q must be contiguous uint8/int8 3D [lE, 2*d_exp, d_in//2]"
    )
    lE = int(w_gu_q.shape[0])
    d_exp = int(w_gu_q.shape[1]) // 2
    assert int(w_gu_q.shape[1]) == 2 * d_exp, (
        f"w_gu_q shape[1] {int(w_gu_q.shape[1])} must be even (2*d_exp); got d_exp={d_exp}"
    )
    assert int(w_gu_q.shape[2]) == d_in // 2, (
        f"w_gu_q shape[2] {int(w_gu_q.shape[2])} != d_in//2 {d_in // 2}"
    )
    assert d_exp >= 256 and d_exp % 256 == 0, (
        f"moe_gate_up_swiglu_fwht_w4_sim64_cpp requires d_exp>=256,d_exp%256==0; got d_exp={d_exp}"
    )
    assert w_gu_sr.ndim == 3 and w_gu_sr.is_contiguous() and w_gu_sr.element_size() == 1, (
        "w_gu_sr must be contiguous 1-byte 3D [lE, 2*d_exp, d_in//16]"
    )
    assert int(w_gu_sr.shape[0]) == lE and int(w_gu_sr.shape[1]) == 2 * d_exp, (
        f"w_gu_sr shape {tuple(w_gu_sr.shape)} != ({lE}, {2 * d_exp}, {d_in // 16})"
    )
    assert int(w_gu_sr.shape[2]) == d_in // 16, (
        f"w_gu_sr shape[2] {int(w_gu_sr.shape[2])} != d_in//16 {d_in // 16}"
    )
    assert w_gu_sc.ndim == 2 and w_gu_sc.dtype == torch.float32 and w_gu_sc.is_contiguous(), (
        "w_gu_sc must be contiguous float32 2D [lE, 2*d_exp]"
    )
    assert int(w_gu_sc.shape[0]) == lE and int(w_gu_sc.shape[1]) == 2 * d_exp, (
        f"w_gu_sc shape {tuple(w_gu_sc.shape)} != ({lE}, {2 * d_exp})"
    )
    assert w_gu_cb.dtype == torch.float32 and w_gu_cb.is_contiguous() and int(w_gu_cb.numel()) >= 16, (
        "w_gu_cb must be contiguous float32 with numel >= 16"
    )
    assert e_ids.ndim == 1 and e_ids.dtype == torch.int32 and e_ids.is_contiguous(), (
        "e_ids must be contiguous int32 1D"
    )
    assert (
        tile_table.dtype == torch.int32
        and tile_table.is_contiguous()
        and tile_table.ndim == 2
        and int(tile_table.shape[1]) == 3
    ), "tile_table must be contiguous int32 [num_tiles, 3]"
    for name, t in (
        ("head_x_scales", head_x_scales),
        ("w_gu_q", w_gu_q),
        ("w_gu_sr", w_gu_sr),
        ("w_gu_sc", w_gu_sc),
        ("w_gu_cb", w_gu_cb),
        ("e_ids", e_ids),
        ("tile_table", tile_table),
    ):
        assert t.device == dev, f"{name} device {t.device} != {dev}"
    if tok_idx is not None:
        assert tok_idx.dtype == torch.int32 and tok_idx.is_contiguous(), (
            "tok_idx must be contiguous int32"
        )
        assert tok_idx.device == dev, f"tok_idx device {tok_idx.device} != {dev}"
        m = int(max_rows) if max_rows is not None else int(tok_idx.numel())
        assert int(tok_idx.numel()) >= m, f"tok_idx numel {int(tok_idx.numel())} < m {m}"
    else:
        m = src_rows if max_rows is None else int(max_rows)
        assert m <= src_rows, f"m {m} > src_rows {src_rows}"
    assert m >= 0, f"m must be non-negative; got m={m}"
    if tmp_h_bf16 is not None:
        _require_buf(tmp_h_bf16, m * d_exp, torch.bfloat16, "tmp_h_bf16", device=dev)
        h_tmp = tmp_h_bf16.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_tmp = torch.empty((m, d_exp), dtype=torch.bfloat16, device=dev)
    if out_h_i8 is not None:
        _require_buf(out_h_i8, m * d_exp, torch.int8, "out_h_i8", device=dev)
        h_i8 = out_h_i8.view(-1)[: m * d_exp].view(m, d_exp)
    else:
        h_i8 = torch.empty((m, d_exp), dtype=torch.int8, device=dev)
    if out_h_scales is not None:
        _require_buf(out_h_scales, m, torch.float32, "out_h_scales", device=dev)
        h_sc = out_h_scales.view(-1)[:m]
    else:
        h_sc = torch.empty((m,), dtype=torch.float32, device=dev)
    num_tiles = int(tile_table.shape[0])
    if num_tiles > 0 and m > 0:
        tok_ptr = tok_idx.data_ptr() if tok_idx is not None else 0
        lib.magi2_moe_gate_up_swiglu_fwht_w4_sim64(
            head_x_i8.data_ptr(),
            head_x_scales.data_ptr(),
            tok_ptr,
            w_gu_q.data_ptr(),
            w_gu_sr.data_ptr(),
            w_gu_sc.data_ptr(),
            w_gu_cb.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            num_tiles,
            h_tmp.data_ptr(),
            h_i8.data_ptr(),
            h_sc.data_ptr(),
            int(m),
            d_in,
            d_exp,
            _stream_ptr(dev),
        )
    return h_i8, h_sc


def moe_down_scatter_w4_64x256_pertok_cpp(
    h_i8: Tensor,
    h_scales: Tensor,
    w_dn_q: Tensor,
    w_dn_sr: Tensor,
    w_dn_sc: Tensor,
    w_dn_cb: Tensor,
    e_ids: Tensor,
    tile_table: Tensor,
    *,
    out_buf: Optional[Tensor] = None,
    tok_idx: Optional[Tensor] = None,
    wts: Optional[Tensor] = None,
) -> Tensor:
    """v0.6 Track F3 fused on-the-fly W4A8->INT8 W_down + FP32 weighted scatter-add."""
    lib = get_lib()
    assert lib is not None
    ensure_lut_init(h_i8.device)
    assert h_i8.is_cuda, "moe_down_scatter_w4_64x256_pertok_cpp requires CUDA tensors"
    dev = h_i8.device
    assert h_i8.ndim == 2 and h_i8.dtype == torch.int8 and h_i8.is_contiguous(), (
        "h_i8 must be contiguous int8 2D [m, d_exp]"
    )
    m, d_exp = int(h_i8.shape[0]), int(h_i8.shape[1])
    assert d_exp >= 128 and d_exp % 64 == 0, (
        f"moe_down_scatter_w4_64x256_pertok_cpp requires d_exp>=128,d_exp%64==0; got d_exp={d_exp}"
    )
    assert h_scales.ndim == 1 and h_scales.dtype == torch.float32 and h_scales.is_contiguous(), (
        "h_scales must be contiguous float32 1D"
    )
    assert int(h_scales.numel()) >= m, f"h_scales numel {int(h_scales.numel())} < m {m}"
    assert w_dn_q.ndim == 3 and w_dn_q.dtype in (torch.uint8, torch.int8) and w_dn_q.is_contiguous(), (
        "w_dn_q must be contiguous uint8/int8 3D [lE, d_out, d_exp//2]"
    )
    lE = int(w_dn_q.shape[0])
    d_out = int(w_dn_q.shape[1])
    assert int(w_dn_q.shape[2]) == d_exp // 2, (
        f"w_dn_q shape[2] {int(w_dn_q.shape[2])} != d_exp//2 {d_exp // 2}"
    )
    assert d_out >= 256 and d_out % 256 == 0, (
        f"moe_down_scatter_w4_64x256_pertok_cpp requires d_out>=256,d_out%256==0; got d_out={d_out}"
    )
    assert w_dn_sr.ndim == 3 and w_dn_sr.is_contiguous() and w_dn_sr.element_size() == 1, (
        "w_dn_sr must be contiguous 1-byte 3D [lE, d_out, d_exp//16]"
    )
    assert int(w_dn_sr.shape[0]) == lE and int(w_dn_sr.shape[1]) == d_out, (
        f"w_dn_sr shape {tuple(w_dn_sr.shape)} != ({lE}, {d_out}, {d_exp // 16})"
    )
    assert int(w_dn_sr.shape[2]) == d_exp // 16, (
        f"w_dn_sr shape[2] {int(w_dn_sr.shape[2])} != d_exp//16 {d_exp // 16}"
    )
    assert w_dn_sc.ndim == 2 and w_dn_sc.dtype == torch.float32 and w_dn_sc.is_contiguous(), (
        "w_dn_sc must be contiguous float32 2D [lE, d_out]"
    )
    assert int(w_dn_sc.shape[0]) == lE and int(w_dn_sc.shape[1]) == d_out, (
        f"w_dn_sc shape {tuple(w_dn_sc.shape)} != ({lE}, {d_out})"
    )
    assert w_dn_cb.dtype == torch.float32 and w_dn_cb.is_contiguous() and int(w_dn_cb.numel()) >= 16, (
        "w_dn_cb must be contiguous float32 with numel >= 16"
    )
    assert e_ids.dtype == torch.int32 and e_ids.is_contiguous(), "e_ids must be contiguous int32"
    assert (
        tile_table.dtype == torch.int32
        and tile_table.is_contiguous()
        and tile_table.ndim == 2
        and int(tile_table.shape[1]) == 3
    ), "tile_table must be contiguous int32 [num_tiles, 3]"
    assert (tok_idx is None) == (wts is None), (
        "moe_down_scatter_w4_64x256_pertok_cpp requires BOTH tok_idx and wts for fused scatter-add"
    )
    for name, t in (
        ("h_scales", h_scales),
        ("w_dn_q", w_dn_q),
        ("w_dn_sr", w_dn_sr),
        ("w_dn_sc", w_dn_sc),
        ("w_dn_cb", w_dn_cb),
        ("e_ids", e_ids),
        ("tile_table", tile_table),
    ):
        assert t.device == dev, f"{name} device {t.device} != {dev}"
    if tok_idx is not None:
        assert tok_idx.dtype == torch.int32 and tok_idx.is_contiguous(), (
            "tok_idx must be contiguous int32"
        )
        assert tok_idx.device == dev, f"tok_idx device {tok_idx.device} != {dev}"
        assert int(tok_idx.numel()) >= m, f"tok_idx numel {int(tok_idx.numel())} < m {m}"
        assert wts.dtype == torch.float32 and wts.is_contiguous(), (
            "wts must be contiguous float32"
        )
        assert wts.device == dev, f"wts device {wts.device} != {dev}"
        assert int(wts.numel()) >= m, f"wts numel {int(wts.numel())} < m {m}"
        assert out_buf is not None, (
            "moe_down_scatter_w4_64x256_pertok_cpp fused scatter-add requires out_buf (2D fp32)"
        )
        assert (
            out_buf.ndim == 2
            and out_buf.is_contiguous()
            and out_buf.dtype == torch.float32
            and out_buf.device == dev
        ), (
            "out_buf must be 2D contiguous float32 on same device; got "
            f"shape={tuple(out_buf.shape)}, dtype={out_buf.dtype}, "
            f"contiguous={out_buf.is_contiguous()}, device={out_buf.device}"
        )
        assert int(out_buf.shape[1]) == d_out, (
            f"out_buf shape[1] {int(out_buf.shape[1])} != d_out {d_out}"
        )
        out = out_buf
        dst_row_stride = int(out_buf.stride(0))
    else:
        if out_buf is not None:
            _require_buf(out_buf, m * d_out, torch.bfloat16, "out_buf", device=dev)
            out = out_buf.view(-1)[: m * d_out].view(m, d_out)
        else:
            out = torch.empty((m, d_out), dtype=torch.bfloat16, device=dev)
        dst_row_stride = d_out
    num_tiles = int(tile_table.shape[0])
    if num_tiles > 0 and m > 0:
        tok_ptr = tok_idx.data_ptr() if tok_idx is not None else 0
        wts_ptr = wts.data_ptr() if wts is not None else 0
        lib.magi2_moe_down_scatter_w4_64x256_pertok(
            h_i8.data_ptr(),
            h_scales.data_ptr(),
            w_dn_q.data_ptr(),
            w_dn_sr.data_ptr(),
            w_dn_sc.data_ptr(),
            w_dn_cb.data_ptr(),
            e_ids.data_ptr(),
            tile_table.data_ptr(),
            num_tiles,
            tok_ptr,
            wts_ptr,
            out.data_ptr(),
            int(dst_row_stride),
            int(m),
            d_out,
            d_exp,
            _stream_ptr(dev),
        )
    return out


def w4a8_linear_i8_bf16_cpp(
    x_bf16: Optional[Tensor],
    w_q: Tensor,
    w_sr: Tensor,
    w_sc: Tensor,
    w_cb: Tensor,
    *,
    rot_size: int = 256,
    reuse_x_i8: bool = False,
    beta: float = 0.0,
    x_i8_ws: Optional[Tensor] = None,
    x_sc_ws: Optional[Tensor] = None,
    out_buf: Optional[Tensor] = None,
) -> Tensor:
    """v0.6 Track F4 native zero-spill SM80 W4A8 INT8 dense linear (fused beta*Out + reuse_x_i8)."""
    lib = get_lib()
    assert lib is not None
    dev = w_q.device
    assert dev.type == "cuda", "w4a8_linear_i8_bf16_cpp requires CUDA weight tensors"
    ensure_lut_init(dev)
    assert w_q.ndim == 2 and w_q.dtype in (torch.uint8, torch.int8) and w_q.is_contiguous(), (
        "w4a8_linear_i8_bf16_cpp requires contiguous 2D uint8/int8 w_q"
    )
    n = int(w_q.shape[0])
    k = int(w_q.shape[1]) * 2
    assert k >= 128 and k % 64 == 0, f"w4a8_linear_i8_bf16_cpp requires K>=128 and K%64==0, got K={k}"
    assert rot_size in (0, 256), f"w4a8_linear_i8_bf16_cpp unsupported rot_size={rot_size}"
    if rot_size == 256:
        assert k % 256 == 0, f"w4a8_linear_i8_bf16_cpp rot_size=256 requires K%256==0, got K={k}"
    assert w_sr.ndim == 2 and w_sr.is_contiguous() and w_sr.element_size() == 1, (
        "w4a8_linear_i8_bf16_cpp requires contiguous 1-byte 2D w_sr [N, K/16]"
    )
    assert int(w_sr.shape[0]) >= n and int(w_sr.shape[1]) == k // 16, (
        f"w4a8_linear_i8_bf16_cpp w_sr shape {tuple(w_sr.shape)} incompatible with N={n}, K={k}"
    )
    assert w_sc.dtype == torch.float32 and w_sc.is_contiguous() and int(w_sc.numel()) >= n, (
        "w4a8_linear_i8_bf16_cpp requires contiguous float32 w_sc numel >= N"
    )
    assert w_cb.dtype == torch.float32 and w_cb.is_contiguous() and int(w_cb.numel()) >= 16, (
        "w4a8_linear_i8_bf16_cpp requires contiguous float32 w_cb numel >= 16"
    )
    for name, t in (("w_sr", w_sr), ("w_sc", w_sc), ("w_cb", w_cb)):
        assert t.device == dev, f"{name} device {t.device} != {dev}"
    if reuse_x_i8:
        assert x_i8_ws is not None and x_sc_ws is not None, (
            "w4a8_linear_i8_bf16_cpp reuse_x_i8=True requires x_i8_ws and x_sc_ws"
        )
        if x_i8_ws.ndim == 2:
            assert int(x_i8_ws.shape[1]) == k, (
                f"reuse_x_i8=True 2D x_i8_ws col mismatch: {x_i8_ws.shape[1]} != {k}"
            )
        m = int(x_i8_ws.shape[0]) if x_i8_ws.ndim == 2 else int(x_sc_ws.numel())
        _require_buf(x_i8_ws, m * k, torch.int8, "x_i8_ws", device=dev)
        _require_buf(x_sc_ws, m, torch.float32, "x_sc_ws", device=dev)
        x_i8 = x_i8_ws.view(-1)[: m * k].view(m, k)
        x_sc = x_sc_ws.view(-1)[:m]
        x_ptr = int(x_bf16.data_ptr()) if x_bf16 is not None else 0
    else:
        assert (
            x_bf16 is not None
            and x_bf16.ndim == 2
            and x_bf16.dtype == torch.bfloat16
            and x_bf16.is_contiguous()
            and x_bf16.device == dev
            and int(x_bf16.shape[1]) == k
        ), (
            "w4a8_linear_i8_bf16_cpp requires contiguous 2D bfloat16 x_bf16 [M, K] on w_q device"
        )
        m = int(x_bf16.shape[0])
        if x_i8_ws is not None:
            _require_buf(x_i8_ws, m * k, torch.int8, "x_i8_ws", device=dev)
            x_i8 = x_i8_ws.view(-1)[: m * k].view(m, k)
        else:
            x_i8 = torch.empty((m, k), dtype=torch.int8, device=dev)
        if x_sc_ws is not None:
            _require_buf(x_sc_ws, m, torch.float32, "x_sc_ws", device=dev)
            x_sc = x_sc_ws.view(-1)[:m]
        else:
            x_sc = torch.empty((m,), dtype=torch.float32, device=dev)
        x_ptr = int(x_bf16.data_ptr())
    if beta != 0.0:
        assert out_buf is not None, (
            "w4a8_linear_i8_bf16_cpp beta != 0.0 requires out_buf for fused accumulation"
        )
    if out_buf is not None:
        assert (
            out_buf.is_contiguous()
            and out_buf.dtype == torch.bfloat16
            and out_buf.device == dev
            and int(out_buf.numel()) >= m * n
        ), (
            "w4a8_linear_i8_bf16_cpp out_buf must be contiguous bfloat16 on same device with numel >= M*N"
        )
        out = out_buf.view(-1)[: m * n].view(m, n)
    else:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    if m == 0 or n == 0:
        return out
    lib.magi2_w4a8_linear_i8_bf16(
        x_ptr,
        w_q.data_ptr(),
        w_sr.data_ptr(),
        w_sc.data_ptr(),
        w_cb.data_ptr(),
        x_i8.data_ptr(),
        x_sc.data_ptr(),
        out.data_ptr(),
        int(m),
        int(n),
        int(k),
        int(rot_size),
        1 if reuse_x_i8 else 0,
        float(beta),
        _stream_ptr(dev),
    )
    return out


def sage_attn_v4_mask_bytes(valid: int, hq: int) -> int:
    """v0.6 Track F5b compact packed-bitmask size in bytes for cross-step sparse mask reuse."""
    lib = get_lib()
    if lib is None:
        return 0
    return int(lib.magi2_sage_attn_v4_mask_bytes(int(valid), int(hq)))


def sage_attn_from_packed_qkv_d128_v2_cpp(
    recv_qkv: Tensor,
    sinks_f32: Tensor,
    out_shd: Tensor,
    workspace: Tensor,
    valid: int,
    q_cnt: int,
    kv_cnt: int,
    *,
    ext_mask_bits: Optional[Tensor] = None,
    mask_mode: int = 0,
    kv_shared_reuse: bool = False,
    out_h_lo: int = 0,
    sm_scale: Optional[float] = None,
    sparse_top_p: float = 1.0,
    sparse_local_radius: int = 16,
    sparse_protected_tail: int = 0,
) -> Tensor:
    """v0.6 Track F5b packed-QKV SageAttention-2 v4 with optional cross-step sparse mask save/reuse."""
    lib = get_lib()
    assert lib is not None
    assert mask_mode in (0, 1, 2), (
        f"sage_attn_from_packed_qkv_d128_v2_cpp mask_mode must be 0, 1 or 2; got {mask_mode}"
    )
    assert recv_qkv.is_cuda and out_shd.is_cuda and sinks_f32.is_cuda and workspace.is_cuda, (
        "sage_attn_from_packed_qkv_d128_v2_cpp requires CUDA recv_qkv, out_shd, sinks_f32 and workspace"
    )
    assert (
        out_shd.device == recv_qkv.device
        and sinks_f32.device == recv_qkv.device
        and workspace.device == recv_qkv.device
    ), "sage_attn_from_packed_qkv_d128_v2_cpp all tensors must share recv_qkv.device"
    assert recv_qkv.ndim == 3 and out_shd.ndim == 3, (
        "sage_attn_from_packed_qkv_d128_v2_cpp requires 3D recv_qkv and out_shd"
    )
    assert out_shd.dtype == torch.bfloat16, (
        f"sage_attn_from_packed_qkv_d128_v2_cpp requires bfloat16 out_shd, got {out_shd.dtype}"
    )
    assert workspace.is_contiguous(), (
        "sage_attn_from_packed_qkv_d128_v2_cpp requires contiguous workspace"
    )
    assert (
        (kv_cnt == 0 and kv_shared_reuse)
        or (not kv_shared_reuse and kv_cnt > 0 and q_cnt % kv_cnt == 0)
    ), (
        "sage_attn_from_packed_qkv_d128_v2_cpp requires kv_cnt==0 with kv_shared_reuse, "
        f"else kv_cnt>0 and q_cnt%kv_cnt==0; got kv_cnt={kv_cnt}, q_cnt={q_cnt}, "
        f"kv_shared_reuse={kv_shared_reuse}"
    )
    assert recv_qkv.is_contiguous() and out_shd.is_contiguous(), (
        "sage_attn_from_packed_qkv_d128_v2_cpp requires contiguous recv_qkv and out_shd"
    )
    assert int(recv_qkv.shape[2]) == 128 and int(out_shd.shape[2]) == 128
    assert recv_qkv.dtype == torch.bfloat16, (
        f"sage_attn_from_packed_qkv_d128_v2_cpp requires bfloat16 recv_qkv, got {recv_qkv.dtype}"
    )
    assert int(recv_qkv.shape[1]) == int(q_cnt) + 2 * int(kv_cnt), (
        f"sage_attn_from_packed_qkv_d128_v2_cpp recv_qkv.shape[1]={recv_qkv.shape[1]} "
        f"!= q_cnt+2*kv_cnt={int(q_cnt) + 2 * int(kv_cnt)}"
    )
    assert int(sinks_f32.numel()) >= int(q_cnt), (
        f"sage_attn_from_packed_qkv_d128_v2_cpp sinks numel {sinks_f32.numel()} < q_cnt {q_cnt}"
    )
    out_h_tot = int(out_shd.shape[1])
    need_ws_bytes = sage_attn_v4_ws_bytes(
        int(valid), int(q_cnt), 1 if kv_shared_reuse else int(kv_cnt), 0.0 < sparse_top_p < 1.0
    )
    assert int(workspace.nbytes) >= need_ws_bytes, (
        "sage_attn_from_packed_qkv_d128_v2_cpp workspace.nbytes "
        f"{int(workspace.nbytes)} < required {need_ws_bytes}"
    )
    if valid <= 0 or q_cnt <= 0:
        return out_shd
    assert out_h_lo >= 0 and out_h_lo + q_cnt <= out_h_tot, (
        f"sage_attn_from_packed_qkv_d128_v2_cpp out_h slice [{out_h_lo},{out_h_lo + q_cnt}) "
        f"exceeds out_h_tot={out_h_tot}"
    )
    assert int(recv_qkv.shape[0]) >= valid and int(out_shd.shape[0]) >= valid
    if 0.0 < sparse_top_p < 1.0 and mask_mode != 0:
        need_mask_bytes = sage_attn_v4_mask_bytes(valid, q_cnt)
        assert (
            ext_mask_bits is not None
            and ext_mask_bits.is_cuda
            and ext_mask_bits.device == recv_qkv.device
            and ext_mask_bits.is_contiguous()
            and ext_mask_bits.nbytes >= need_mask_bytes
        ), (
            "sage_attn_from_packed_qkv_d128_v2_cpp mask_mode != 0 requires contiguous CUDA "
            f"ext_mask_bits on recv_qkv device with nbytes >= {need_mask_bytes}"
        )
    sinks = sinks_f32.float().contiguous()
    if sm_scale is None:
        sm_scale = 128.0 ** -0.5
    ws_bytes = int(workspace.numel()) * int(workspace.element_size())
    ext_ptr = int(ext_mask_bits.data_ptr()) if ext_mask_bits is not None else 0
    ext_bytes = int(ext_mask_bits.nbytes) if ext_mask_bits is not None else 0
    lib.magi2_sage_attn_from_packed_qkv_d128_v2(
        recv_qkv.data_ptr(),
        sinks.data_ptr(),
        out_shd.data_ptr(),
        workspace.data_ptr(),
        ws_bytes,
        ext_ptr,
        ext_bytes,
        int(mask_mode),
        int(valid),
        int(q_cnt),
        int(kv_cnt),
        1 if kv_shared_reuse else 0,
        int(out_h_lo),
        out_h_tot,
        float(sm_scale),
        float(sparse_top_p),
        int(sparse_local_radius),
        int(sparse_protected_tail),
        _stream_ptr(recv_qkv.device),
    )
    return out_shd
