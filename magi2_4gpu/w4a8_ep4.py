"""4-GPU (Ulysses SP=4 + MoE EP=4) resident W4A8 loader & optimized SM80 execution engine for MAGI-2."""

from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from magi2_4gpu import sm80_ext
from magi2_4gpu.kernels_sm80 import (
    apply_rope_triton,
    build_tile_table_bm64_fast,
    build_tile_table_fast,
    clear_tile_cache,
    fused_hyper_post_sm80,
    fused_hyper_pre_sm80,
    fused_rms_norm_sm80,
    fused_swiglu7_hadamard_triton,
    grouped_mm_sm80,
    unpack_w4a8_indexed_triton,
    weighted_scatter_add_triton,
)

_ALL_QUANT_SUFFIXES = (
    "weight",
    "weight_b2",
    "weight_r2",
    "weight_idx",
    "weight_signs",
    "weight_s_rel",
    "weight_s_channel",
    "weight_codebook",
    "weight_codebook_b2",
    "weight_codebook_e8p",
    "weight_codebook_qtip",
    "comfy_quant",
)

_BITS_BY_FORMAT = {
    "w3a8_int8": 3,
    "asym_w4a8_int8": 4,
    "w5a8_int8": 5,
    "w6a8_int8": 6,
}

_CACHE_PRESETS: dict[str, tuple[int, int, int, float, float, float, float, int]] = {
    # mode: (warmup_steps, tail_steps, max_consec, v_thr, a_thr, v_consec_scale, a_consec_scale, taylor_order)
    # Fast: 2nd-order TaylorSeer (max_consec=1); upgrading order=1->2 adds +6.32 dB PSNR at 720p
    # (24.79 -> 31.11 dB) for identical 4 HITs while fixing v0.6's 720p 0-HIT bug (h2 drift ~0.081-0.088).
    "Fast": (4, 3, 1, 0.090, 0.105, 1.00, 1.00, 2),
    # Turbo: 1st-order multi-skip cache with tighter audio consecutive guard.
    "Turbo": (3, 2, 2, 0.092, 0.108, 1.75, 1.55, 1),
    # Taylor: balanced 2nd-order TaylorSeer with cumulative multi-step anchor budget.
    "Taylor": (3, 2, 2, 0.098, 0.112, 1.80, 1.60, 2),
    # TaylorTurbo: high-throughput 2nd-order TaylorSeer (tail=1, targets 6-7 HITs).
    "TaylorTurbo": (2, 1, 2, 0.115, 0.125, 1.92, 1.70, 2),
}


def _taylor_weights(
    step: int, hist: list[tuple[int, Tensor, Tensor]], taylor_order: int
) -> tuple[float, float, float]:
    """Damped Newton forward-difference coefficients (w0, w1, w2) for residual history.

    `hist` is ordered most-recent-first: [(t0, r0_i8, r0_sc), (t1, ...), (t2, ...)].
    Coefficients are affine-invariant: w0 + w1 + w2 == 1.0 identically.
    """
    if taylor_order <= 0 or len(hist) < 2:
        return 1.0, 0.0, 0.0
    t0, _, _ = hist[0]
    t1, _, _ = hist[1]
    if taylor_order == 1 or len(hist) < 3:
        dt = min(2.0, (step - t0) / max(1, t0 - t1))
        alpha = 0.5 * dt
        return 1.0 + alpha, -alpha, 0.0
    t2 = hist[2][0]
    d1 = max(1, t0 - t1)
    d2 = max(1, t1 - t2)
    h = min(2.0, float(step - t0))
    c1 = 0.5 * h
    c2 = 0.25 * h * h / (d1 + d2)
    w0 = 1.0 + (c1 + c2) / d1
    w1 = -(c1 + c2) / d1 - c2 / d2
    w2 = c2 / d2
    return w0, w1, w2


def _is_pinned_cpu(t: Tensor) -> bool:
    return (t.device.type == "cpu") and bool(t.is_pinned())


def setup_import_paths(magi2_dir: str | Path, comfy_dir: str | Path, *, enable_fused_mhc: bool = True) -> None:
    """Wire SandAI-org/MAGI-2 and MAGI-2-ComfyUI into sys.path and install SM80 fused patches."""
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    magi2_s = str(Path(magi2_dir).expanduser().resolve())
    comfy_parent = str(Path(comfy_dir).expanduser().resolve().parent)
    if magi2_s not in sys.path:
        sys.path.insert(0, magi2_s)
    if comfy_parent not in sys.path:
        sys.path.insert(0, comfy_parent)

    comfy_pkg = Path(comfy_dir).expanduser().resolve().name
    pl_mod = importlib.import_module(f"{comfy_pkg}.backend.pipeline")
    pl_mod.ensure_magi2_imports(magi2_s)

    import inference.model.magi2 as magi2_mod  # type: ignore

    if enable_fused_mhc and not getattr(magi2_mod, "_magi2_sm80_fused_patched", False):
        magi2_mod.HyperConnection.pre = fused_hyper_pre_sm80
        magi2_mod.HyperConnection.post = staticmethod(fused_hyper_post_sm80)
        magi2_mod.RMSNorm.forward = fused_rms_norm_sm80
        magi2_mod.apply_rope = apply_rope_triton
        magi2_mod._magi2_sm80_fused_patched = True


def _import_comfy_backend(comfy_dir: str | Path):
    comfy_pkg = Path(comfy_dir).expanduser().resolve().name
    w4a8_ops = importlib.import_module(f"{comfy_pkg}.backend.w4a8_ops")
    attn_mod = importlib.import_module(f"{comfy_pkg}.backend.attention")
    qwen_mod = importlib.import_module(f"{comfy_pkg}.backend.qwen_w4a8")
    pfmt_mod = importlib.import_module(f"{comfy_pkg}.backend.prompt_format")
    return w4a8_ops, attn_mod, qwen_mod, pfmt_mod


def _set_module_param(root: torch.nn.Module, dotted: str, tensor: Tensor) -> None:
    parent_name, _, attr = dotted.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    if attr in parent._buffers:
        parent._buffers[attr] = tensor
    else:
        setattr(parent, attr, torch.nn.Parameter(tensor, requires_grad=False))


def _read_comfy_quant(f, key: str) -> dict:
    raw = bytes(f.get_tensor(key).cpu().tolist())
    return json.loads(raw.decode("utf-8"))


_IOTA_ZERO_CACHE: dict[str, Tensor] = {}
_EIDS_RING_SLOTS = 64


def _triton_w4a16_linear(
    rows: Tensor,
    q: Tensor,
    sr: Tensor,
    sc: Tensor,
    cb: Optional[Tensor],
    gs: int,
    rot: int,
    w4a8_ops,
    out_buf: Optional[Tensor] = None,
) -> Tensor:
    """Bit-exact SM80 W4->BF16 rotated unpack + activation Hadamard + BF16 GEMM."""
    def _mm_out(x_mm: Tensor, w_mm: Tensor) -> Tensor:
        if out_buf is not None:
            if out_buf.dtype == x_mm.dtype and out_buf.is_contiguous():
                torch.mm(x_mm, w_mm.t(), out=out_buf)
                return out_buf
            out_buf.copy_(F.linear(x_mm, w_mm).to(out_buf.dtype))
            return out_buf
        return F.linear(x_mm, w_mm).to(rows.dtype)

    if cb is not None and q.is_cuda:
        x_bf16 = rows.to(torch.bfloat16)
        if (
            sm80_ext.sm80_w4a16_cpp_enabled()
            and sm80_ext.get_lib() is not None
            and gs == 16
            and sr.dtype == torch.float8_e4m3fn
            and (q.shape[1] % 8 == 0)
            and (rot in (0, 256))
            and x_bf16.ndim == 2
        ):
            x_bf16_c = x_bf16.contiguous()
            if rot == 0 or (x_bf16_c.shape[1] % 256 == 0):
                out_c = sm80_ext.w4a16_linear_bf16_cpp(
                    x_bf16_c,
                    q.contiguous(),
                    sr.contiguous(),
                    sc.contiguous(),
                    cb.contiguous(),
                    rot_size=rot,
                    out_buf=(
                        out_buf
                        if out_buf is not None
                        and out_buf.dtype == torch.bfloat16
                        and out_buf.is_contiguous()
                        else None
                    ),
                )
                if out_buf is not None and out_c.data_ptr() != out_buf.data_ptr():
                    out_buf.copy_(out_c)
                    return out_buf
                if out_buf is None and rows.dtype != torch.bfloat16:
                    return out_c.to(rows.dtype)
                return out_c
        if (
            sm80_ext.get_lib() is not None
            and gs == 16
            and sr.dtype == torch.float8_e4m3fn
            and (q.shape[1] % 4 == 0)
        ):
            if rot == 256 and (x_bf16.shape[1] % 256 == 0):
                x_rot = sm80_ext.fwht256_cpp(x_bf16.contiguous())
            else:
                x_rot = w4a8_ops.rotate_groups(x_bf16, rot) if rot else x_bf16
            dev_key = str(q.device)
            z_id = _IOTA_ZERO_CACHE.get(dev_key)
            if z_id is None:
                z_id = torch.zeros((1,), dtype=torch.int32, device=q.device)
                _IOTA_ZERO_CACHE[dev_key] = z_id
            w_rot = sm80_ext.unpack_w4a8_indexed_cpp(
                q.unsqueeze(0).contiguous(),
                sr.unsqueeze(0).contiguous(),
                sc.unsqueeze(0).contiguous(),
                cb.contiguous(),
                z_id,
            )[0]
            out = _mm_out(x_rot, w_rot)
            del w_rot
            return out
        if w4a8_ops._can_use_triton(q.device):
            x_rot = w4a8_ops.rotate_groups(x_bf16, rot) if rot else x_bf16
            w_rot = w4a8_ops._unpack_w4a8_rotated_triton(
                q.unsqueeze(0), sr.unsqueeze(0), sc.unsqueeze(0), cb, group_size=gs
            )[0]
            out = _mm_out(x_rot, w_rot)
            del w_rot
            return out
    w_bf16 = w4a8_ops.dequant_w4a8(
        q, sr, sc, cb, group_size=gs, convrot_groupsize=rot, bits=4, out_dtype=torch.bfloat16
    )
    out = _mm_out(rows.to(torch.bfloat16), w_bf16)
    del w_bf16
    return out


class DistributedW4A8Magi2:
    """4-GPU (EP=world_size / SP=world_size) W4A8 MAGI-2 engine optimized for 4x 128-SM CMP 170HX.

    Key optimizations:
    - Single reusable BF16 MoE weight scratch buffer shared sequentially between W_gate_up and W_down
      (cuts scratch VRAM 33% -> supports epb=128 in 512 MiB or epb=256 full-head in 1.0 GiB!).
    - Zero-copy indexed SM80 W4->BF16 unpack (no `index_select` copies of packed weights).
    - GA100-tuned L2-swizzled grouped GEMM (BN=128/BK=64/8w/3s for W_gate_up, BN=64/BK=64/4w/4s for W_down).
    - Fused SwiGLU7 + 256-dim Hadamard kernel (eliminates intermediate `[M, 2048]` HBM round-trip).
    - Zero-alloc Triton weighted scatter-add (kills 3.7 GiB FP32 spikes at 720p).
    - v0.2 MoE routing: pipelined 4-head mode prefetches per-head counts with zero host sync; non-pipelined mode batches all local heads into a single GPU->CPU counts sync; vectorized NumPy tile table.
    - Fused register-only 20-step Sinkhorn mHC + single-pass RoPE.
    - Parallel multi-threaded shard loading + NUMA-local pinned RAM async double-buffered prefetch for tail layers.
    """

    def __init__(
        self,
        model,
        comfy_dir: str | Path,
        device: torch.device,
        *,
        resident_moe_layers: int = 36,
        experts_per_batch: int = 32,
        token_chunk: int = 8192,
        linear_mode: str = "hybrid",
        cache_mode: str = "Off",
        total_steps: int = 16,
        moe_int8: Optional[bool] = None,
    ) -> None:
        self.model = model
        self.device = device
        self.resident_moe_layers = int(resident_moe_layers)
        self.experts_per_batch = int(experts_per_batch)
        self.token_chunk = int(token_chunk)
        self.linear_mode = linear_mode
        self.cache_mode = cache_mode
        self.total_steps = int(total_steps)
        self._use_sm80_cpp = (device.type == "cuda") and (sm80_ext.get_lib() is not None)
        self.moe_int8 = (
            (bool(moe_int8) if moe_int8 is not None else sm80_ext.sm80_moe_int8_enabled())
            and self._use_sm80_cpp
        )
        self._use_moe_v2 = bool(
            self.moe_int8 and self._use_sm80_cpp and sm80_ext.sm80_moe_v2_enabled()
        )
        # v0.4 Track D1: 2-CTA fused INT8 MoE v3 + zero-host-sync GPU batch plan + L2-resident scratch.
        # Explicit MAGI2_MOE_V2=1 keeps v2; otherwise v3 takes priority over v0.2.
        self._use_moe_v3 = bool(
            self.moe_int8
            and self._use_sm80_cpp
            and sm80_ext.sm80_moe_v3_enabled()
            and not self._use_moe_v2
        )
        # v0.5 Track E2: INT8-staged MoE v3.2 (defined BEFORE v3.1 so v3.1 excludes it).
        self._use_moe_v32: bool = bool(
            self.moe_int8
            and self._use_sm80_cpp
            and sm80_ext.sm80_moe_v32_enabled()
            and not self._use_moe_v2
            and not self._use_moe_v3
        )
        # v0.4.0 default: 3-stage 2-CTA/SM champion-tile fused gather + coalesced uint4
        # writeback + coalesced FP32 scatter (MAGI2_MOE_V31=0 -> classic v0.2).
        self._use_moe_v31 = bool(
            self.moe_int8
            and self._use_sm80_cpp
            and sm80_ext.sm80_moe_v31_enabled()
            and not self._use_moe_v2
            and not self._use_moe_v3
            and not self._use_moe_v32
        )
        self._use_moe_v3_gpu_plan = bool(
            self._use_moe_v3 and sm80_ext.sm80_moe_v3_gpu_plan_enabled()
        )
        self._moe_v3_down_tile = sm80_ext.sm80_moe_v3_down_tile_mode()
        # v0.5 Track E1/E2: zero-extra-VRAM tail-split linear_proj/merge_linear + INT8-staged MoE v3.2.
        self._use_split_out: bool = bool(
            self._use_sm80_cpp and sm80_ext.sm80_split_out_enabled()
        )
        self._use_moe_gu_sim64: bool = bool(
            (self._use_moe_v32 or self._use_moe_v31) and sm80_ext.sm80_moe_gu_sim64_enabled()
        )
        self._use_moe_async_unpack: bool = bool(
            self.moe_int8
            and self._use_sm80_cpp
            and sm80_ext.sm80_moe_async_unpack_enabled()
            and (self._use_moe_v31 or self._use_moe_v32)
        )
        # v0.6 Track F3/F4 toggles
        self._use_moe_w4_fused: bool = bool(
            sm80_ext.sm80_moe_w4_fused_enabled()
            and self.moe_int8
            and self._use_sm80_cpp
            and not (self._use_moe_v2 or self._use_moe_v3 or self._use_moe_v32)
        )
        self._use_w4a8_cpp: bool = bool(
            sm80_ext.sm80_w4a8_cpp_enabled() and self._use_sm80_cpp
        )
        # v0.4 Track D3: zero-extra-VRAM split W_qkv ('qkv' default) / W_split ('all') startup-bubble hiding.
        self._split_proj_mode = (
            sm80_ext.sm80_split_proj_mode() if self._use_sm80_cpp else "off"
        )
        self._use_split_proj = self._split_proj_mode != "off"
        self._use_dual_island_a2a = False
        # v0.6 Track F1 modality-aware mixed-precision cross-island A2A spans
        self._parallel_a2a_order: str = "exact"
        self._a2a_span_key: Optional[tuple[int, int, int]] = None
        self._a2a_moe_v_span: Optional[tuple[list[int], list[int]]] = None
        self._a2a_attn_v_span: Optional[tuple[list[int], list[int]]] = None
        self._a2a_cur_rows: int = 0
        self._orig_parallel_fns: Optional[tuple] = None
        self._moe_hot_limit = max(16_384, min(48_000, self.token_chunk * 6))

        self.w4a8_ops, self.attn_mod, _, _ = _import_comfy_backend(comfy_dir)
        self._ck = None
        if self.linear_mode == "hybrid":
            try:
                import comfy_kitchen as ck

                self._ck = ck
            except Exception:
                self.linear_mode = "triton_w4a16"

        self._moe_indices = [i for i, lyr in enumerate(model.block.layers) if hasattr(lyr.mlp, "moe_mlp")]
        self._moe_first = self._moe_indices[0] if self._moe_indices else None
        self._moe_last = self._moe_indices[-1] if self._moe_indices else None

        # Per-layer local EP MoE packs: either on GPU (resident) or NUMA-local pinned CPU RAM (offloaded)
        self._moe_packs: dict[int, dict] = {}
        self._moe_is_resident: dict[int, bool] = {}

        # Single reusable BF16 scratch buffers for MoE (allocated lazily on first forward)
        self._moe_w_scratch: Optional[Tensor] = None
        self._moe_wdn_scratch: Optional[Tensor] = None
        self._moe_x_scratch: Optional[Tensor] = None
        self._moe_head_rot_scratch: Optional[Tensor] = None
        self._moe_gu_out_scratch: Optional[Tensor] = None
        self._moe_hrot_scratch: Optional[Tensor] = None
        self._moe_dn_out_scratch: Optional[Tensor] = None
        self._iota_e: Optional[Tensor] = (
            torch.arange(2048, dtype=torch.int32, device=device) if device.type == "cuda" else None
        )
        if device.type == "cuda":
            # Allocate on the main stream up front so aux streams never observe a lazily-created zero tensor.
            z_id = torch.zeros((1,), dtype=torch.int32, device=device)
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            _IOTA_ZERO_CACHE[str(device)] = z_id
            _IOTA_ZERO_CACHE[str(torch.device("cuda", dev_idx))] = z_id

        # v0.2 Track A2/A3/B1 reusable per-head counting-sort & pipeline scratch buffers
        self._moe_counts_gpu: Optional[Tensor] = None
        self._moe_offsets_gpu: Optional[Tensor] = None
        self._moe_counts_pin: Optional[Tensor] = None
        self._moe_sorted_toks: Optional[Tensor] = None
        self._moe_sorted_wts: Optional[Tensor] = None
        self._moe_out_h_f32: Optional[Tensor] = None
        self._moe_route_logits_scratch: Optional[Tensor] = None
        self._moe_route_x_scratch: Optional[Tensor] = None
        self._moe_probs_buf: Optional[Tensor] = None
        self._moe_ids_buf: Optional[Tensor] = None
        # Track B1 INT8 scratch
        self._moe_head_x_i8_scratch: Optional[Tensor] = None
        self._moe_head_x_sc_scratch: Optional[Tensor] = None
        self._moe_w_i8_scratch: Optional[Tensor] = None
        self._moe_wdn_i8_scratch: Optional[Tensor] = None
        self._moe_x_i8_scratch: Optional[Tensor] = None
        self._moe_x_sc_scratch: Optional[Tensor] = None
        self._moe_h_i8_scratch: Optional[Tensor] = None
        self._moe_h_sc_scratch: Optional[Tensor] = None
        # v0.5 Track E2 INT8-staged Tmp_h scratch (96 MiB int8 + fp16 group scales)
        self._moe_tmp_h_i8_scratch: Optional[Tensor] = None
        self._moe_tmp_h_sc_f16_scratch: Optional[Tensor] = None
        # v0.6 Track F4 per-stream reusable W4A8 activation INT8 workspaces
        self._w4a8_x_i8_ws_main: Optional[Tensor] = None
        self._w4a8_x_sc_ws_main: Optional[Tensor] = None
        self._w4a8_x_i8_ws_aux: Optional[Tensor] = None
        self._w4a8_x_sc_ws_aux: Optional[Tensor] = None
        self._w4a8_last_main_mk: Optional[tuple[int, int]] = None
        # v0.3 Track C2 fused INT8 v2 scratch & GPU batch-plan buffers
        self._moe_h_sc_grp256_scratch: Optional[Tensor] = None
        self._moe_plan_eids: Optional[Tensor] = None
        self._moe_plan_tiles: Optional[Tensor] = None
        self._moe_plan_ntiles: Optional[Tensor] = None
        self._moe_plan_meta: Optional[Tensor] = None
        # Track B2 reusable SageAttention workspace & zero-alloc A2A / e_ids pools
        self._sage_ws: Optional[Tensor] = None
        # v0.6 Track F5b cross-step sparse block-mask cache
        self._sage_mask_cache: dict[tuple[int, int], Tensor] = {}
        self._sage_mask_saved_step: dict[tuple[int, int], int] = {}
        self._sage_mask_keys: dict[tuple[int, int], tuple] = {}
        self._sage_mask_valid: int = -1
        self._a2a_pool: Optional[Tensor] = None
        self._eids_pin_ring: Optional[Tensor] = None
        self._eids_gpu_ring: Optional[Tensor] = None
        self._eids_ring_idx: int = 0
        self._eids_slot_events: Optional[list[torch.cuda.Event]] = None
        self._eids_slot_used: Optional[list[bool]] = None
        self._ev_counts: Optional[torch.cuda.Event] = (
            torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        )
        self._ev_unpack_start: Optional[torch.cuda.Event] = (
            torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        )
        self._ev_unpack_done: Optional[torch.cuda.Event] = (
            torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        )
        self._ev_gu_free: Optional[torch.cuda.Event] = (
            torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        )
        self._ev_gu_done: Optional[torch.cuda.Event] = (
            torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        )
        # v0.6 Track F2 single-slot persistent offload buffer
        self._single_slot_offload: bool = sm80_ext.sm80_single_slot_offload_enabled()
        self._offload_slot_gpu: Optional[dict[str, Tensor]] = None
        self._offload_slot_layer: Optional[int] = None
        self._offload_free_pending: bool = False
        self._ev_offload_free: Optional[torch.cuda.Event] = (
            torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        )
        self._ev_offload_ready: Optional[torch.cuda.Event] = (
            torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        )

        # Async copy stream for any offloaded tail MoE layers + aux compute stream for overlapping shared/mod FFN
        self._copy_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        # Dedicated async W_down unpack stream (keeps unpack off _copy_stream so H2D prefetch
        # and W_down unpack never serialize against each other in --serve-queue/offloaded runs).
        self._unpack_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        self._aux_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._prefetched_layer: Optional[int] = None
        self._prefetched_gpu: Optional[dict[str, Tensor]] = None

        # Track modules whose instance `.forward` / `._experts` we override so release() breaks all closure cycles
        self._patched_modules: list[tuple[torch.nn.Module, str]] = []
        # Active per-layer modality boundary for audio/text W4A16 outlier protection
        self._cur_v_len: Optional[int] = None
        self._cur_total_s: Optional[int] = None
        self._force_w4a16: bool = False

        # NCCL-synchronized First-Block Residual Cache state (with reusable pinned CPU buffers)
        self._step_idx = 0
        self._consec_skips = 0
        self._total_skips = 0
        self._hit_steps: list[int] = []
        self._last_step_was_hit: bool = False
        self._skip_moe_this_step = False
        self._cur_h2_cpu: Optional[Tensor] = None
        self._prev_h2_cpu: Optional[Tensor] = None
        self._prev_r_cpu: Optional[Tensor] = None
        self._pin_h2_slots: list[Optional[Tensor]] = [None, None]
        self._pin_h2_idx = 0
        self._pin_r_buf: Optional[Tensor] = None
        self._vram_cache_decision: Optional[bool] = None
        # v0.3 Track C4b INT8 VRAM cache + TaylorSeer residual history
        self._use_i8_vram_cache: bool = False
        self._i8_vram_hist_cap: int = 3
        self._h2_i8_buf: Optional[Tensor] = None
        self._h2_sc_buf: Optional[Tensor] = None
        self._r_hist_i8: list[tuple[int, Tensor, Tensor]] = []
        self._pin_r_hist_i8: list[Optional[tuple[Tensor, Tensor]]] = [None, None]
        self._pin_r_hist_idx = 0
        self._num_den_buf: Optional[Tensor] = None

    def _refresh_a2a_video_spans(self, ctx, rows: int) -> None:
        """v0.6 Track F1: cache per-rank video byte spans (modality & sequence order) once per step."""
        if (
            sm80_ext.sm80_a2a_fp8_mixed_mode() == "off"
            or ctx is None
            or not self._use_dual_island_a2a
        ):
            return
        rows = int(rows)
        valid = int(getattr(ctx, "valid", -1))
        step_idx = getattr(self, "_step_idx", None)
        # CRITICAL: Never gate dist.all_gather on id(ctx) or rank-local memory addresses;
        # pymalloc address reuse across steps can match on one rank and miss on another (deadlock!).
        # All three fields of span_key are strictly identical across all SP/EP ranks.
        span_key = (int(step_idx), rows, valid) if step_idx is not None else None
        if span_key is not None and getattr(self, "_a2a_span_key", None) == span_key:
            return
        sizes = getattr(ctx, "sizes", None)
        if sizes:
            v_len = max(0, min(int(sizes[0]), rows))
        else:
            v_len = rows
        moe_lo, moe_hi = 0, v_len
        if v_len == 0:
            attn_lo, attn_hi = 0, 0
        elif v_len == rows:
            attn_lo, attn_hi = 0, rows
        else:
            inv_perm = getattr(ctx, "inv_perm", None)
            if inv_perm is None:
                attn_lo, attn_hi = 0, v_len
            else:
                is_vid = inv_perm.reshape(-1)[:rows] < v_len
                bad = torch.nonzero(~is_vid, as_tuple=False).flatten().cpu().tolist()
                best_lo, best_hi = 0, 0
                prev = -1
                for b in bad:
                    if b - prev - 1 > best_hi - best_lo:
                        best_lo, best_hi = prev + 1, b
                    prev = b
                if rows - prev - 1 > best_hi - best_lo:
                    best_lo, best_hi = prev + 1, rows
                attn_lo, attn_hi = best_lo, best_hi
        if (
            self.device.type == "cuda"
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            local = torch.tensor(
                [moe_lo, moe_hi, attn_lo, attn_hi], dtype=torch.int64, device=self.device
            )
            gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, local)
            vals = torch.stack(gathered, dim=0).cpu().tolist()
            self._a2a_moe_v_span = ([int(v[0]) for v in vals], [int(v[1]) for v in vals])
            self._a2a_attn_v_span = ([int(v[2]) for v in vals], [int(v[3]) for v in vals])
        else:
            self._a2a_moe_v_span = ([moe_lo], [moe_hi])
            self._a2a_attn_v_span = ([attn_lo], [attn_hi])
        self._a2a_span_key = span_key
        self._a2a_cur_rows = rows

    def _a2a_mixed_params(self, recv: Tensor, send: Tensor, is_h2s: bool, order: str):
        """v0.6 Track F1: compute 4-rank aligned byte spans for mixed-precision A2A, or None."""
        if order not in ("moe", "attn"):
            return None
        mixed_mode = sm80_ext.sm80_a2a_fp8_mixed_mode()
        use_mixed = (mixed_mode == "all") or (mixed_mode == "h2s" and is_h2s)
        if (
            use_mixed
            and send.dtype == torch.bfloat16
            and recv.dtype == torch.bfloat16
            and (recv.nbytes % 4 == 0)
            and self._a2a_cur_rows > 0
        ):
            q_bytes = recv.nbytes // 4
            if q_bytes % 256 != 0:
                return None
            span = self._a2a_moe_v_span if order == "moe" else self._a2a_attn_v_span
            if (
                span is not None
                and len(span[0]) == 4
                and len(span[1]) == 4
                and (q_bytes % self._a2a_cur_rows == 0)
            ):
                row_bytes = q_bytes // self._a2a_cur_rows
                offs: list[int] = []
                lens: list[int] = []
                for k in range(4):
                    raw_lo = int(span[0][k]) * row_bytes
                    raw_hi = int(span[1][k]) * row_bytes
                    off_k = (raw_lo + 15) & ~15
                    len_k = ((raw_hi - off_k) & ~255) if raw_hi > off_k else 0
                    offs.append(off_k)
                    lens.append(len_k)
                return offs, lens
        return None

    def _a2a_async(
        self, recv: Tensor, send: Tensor, slot_id: int, *, is_h2s: bool = False, order: str = "attn"
    ) -> bool:
        """Cross-island A2A enqueue: mixed-FP8 / FP8 / INT8 grp128 per env mode, else exact BF16."""
        mixed = self._a2a_mixed_params(recv, send, is_h2s, order)
        if mixed is not None:
            return sm80_ext.dual_island_all_to_all_async_fp8_mixed(
                recv, send, slot_id, mixed[0], mixed[1], is_h2s=is_h2s
            )
        fp8_mode = sm80_ext.sm80_a2a_fp8_mode()
        use_fp8 = (fp8_mode == "all") or (fp8_mode == "h2s" and is_h2s)
        if (
            use_fp8
            and send.dtype == torch.bfloat16
            and recv.dtype == torch.bfloat16
            and (recv.nbytes % 4 == 0)
            and (recv.nbytes // 4) % 256 == 0
        ):
            return sm80_ext.dual_island_all_to_all_async_fp8(recv, send, slot_id)
        i8_mode = sm80_ext.sm80_a2a_i8_mode()
        use_i8 = (i8_mode == "all") or (i8_mode == "h2s" and is_h2s)
        if (
            use_i8
            and send.dtype == torch.bfloat16
            and recv.dtype == torch.bfloat16
            and (recv.nbytes % 4 == 0)
            and (recv.nbytes // 4) % 256 == 0
        ):
            return sm80_ext.dual_island_all_to_all_async_i8(recv, send, slot_id)
        return sm80_ext.dual_island_all_to_all_async(recv, send, slot_id)

    def _a2a_sync(
        self, recv: Tensor, send: Tensor, *, is_h2s: bool = False, order: str = "attn"
    ) -> bool:
        """Cross-island A2A sync: mixed-FP8 / FP8 / INT8 grp128 per env mode, else exact BF16."""
        mixed = self._a2a_mixed_params(recv, send, is_h2s, order)
        if mixed is not None:
            return sm80_ext.dual_island_all_to_all_fp8_mixed(
                recv, send, mixed[0], mixed[1], is_h2s=is_h2s
            )
        fp8_mode = sm80_ext.sm80_a2a_fp8_mode()
        use_fp8 = (fp8_mode == "all") or (fp8_mode == "h2s" and is_h2s)
        if (
            use_fp8
            and send.dtype == torch.bfloat16
            and recv.dtype == torch.bfloat16
            and (recv.nbytes % 4 == 0)
            and (recv.nbytes // 4) % 256 == 0
        ):
            return sm80_ext.dual_island_all_to_all_fp8(recv, send)
        i8_mode = sm80_ext.sm80_a2a_i8_mode()
        use_i8 = (i8_mode == "all") or (i8_mode == "h2s" and is_h2s)
        if (
            use_i8
            and send.dtype == torch.bfloat16
            and recv.dtype == torch.bfloat16
            and (recv.nbytes % 4 == 0)
            and (recv.nbytes // 4) % 256 == 0
        ):
            return sm80_ext.dual_island_all_to_all_i8(recv, send)
        return sm80_ext.dual_island_all_to_all(recv, send)

    def _ensure_moe_scratch(self, max_experts: int, hot_limit: int, d_head: int, d_expert: int) -> None:
        need_w = max_experts * (2 * d_expert) * d_head
        if self._moe_w_scratch is None or self._moe_w_scratch.numel() < need_w:
            self._moe_w_scratch = torch.empty(need_w, dtype=torch.bfloat16, device=self.device)
        need_x = hot_limit * d_head
        if self._moe_x_scratch is None or self._moe_x_scratch.numel() < need_x:
            self._moe_x_scratch = torch.empty(need_x, dtype=torch.bfloat16, device=self.device)
        need_gu = hot_limit * (2 * d_expert)
        if self._moe_gu_out_scratch is None or self._moe_gu_out_scratch.numel() < need_gu:
            self._moe_gu_out_scratch = torch.empty(need_gu, dtype=torch.bfloat16, device=self.device)
        need_hr = hot_limit * d_expert
        if self._moe_hrot_scratch is None or self._moe_hrot_scratch.numel() < need_hr:
            self._moe_hrot_scratch = torch.empty(need_hr, dtype=torch.bfloat16, device=self.device)
        need_dn = hot_limit * d_head
        if self._moe_dn_out_scratch is None or self._moe_dn_out_scratch.numel() < need_dn:
            self._moe_dn_out_scratch = torch.empty(need_dn, dtype=torch.bfloat16, device=self.device)

    def _ensure_eids_ring(self) -> None:
        if self.device.type != "cuda":
            return
        if self._eids_pin_ring is None:
            self._eids_pin_ring = torch.empty(
                (_EIDS_RING_SLOTS, 256), dtype=torch.int32, pin_memory=True
            )
        if self._eids_gpu_ring is None:
            self._eids_gpu_ring = torch.empty(
                (_EIDS_RING_SLOTS, 256), dtype=torch.int32, device=self.device
            )
        if self._eids_slot_events is None:
            self._eids_slot_events = [
                torch.cuda.Event(enable_timing=False) for _ in range(_EIDS_RING_SLOTS)
            ]
        if self._eids_slot_used is None:
            self._eids_slot_used = [False] * _EIDS_RING_SLOTS

    def _ensure_pipeline_moe_scratch(
        self, s_len: int, d_head: int, d_expert: int, epb: int, hot_limit: int
    ) -> None:
        dev = self.device
        if self._moe_counts_gpu is None or self._moe_counts_gpu.device != dev:
            self._moe_counts_gpu = torch.empty((256,), dtype=torch.int32, device=dev)
            self._moe_offsets_gpu = torch.empty((256,), dtype=torch.int32, device=dev)
            self._moe_counts_pin = torch.empty(
                (256,), dtype=torch.int32, pin_memory=(dev.type == "cuda")
            )
        self._ensure_eids_ring()
        need_s = max(1, s_len * 8)
        if self._moe_sorted_toks is None or self._moe_sorted_toks.numel() < need_s:
            self._moe_sorted_toks = torch.empty((need_s,), dtype=torch.int32, device=dev)
            self._moe_sorted_wts = torch.empty((need_s,), dtype=torch.float32, device=dev)
        need_out = s_len * d_head
        if self._moe_out_h_f32 is None or self._moe_out_h_f32.numel() < need_out:
            self._moe_out_h_f32 = torch.empty((need_out,), dtype=torch.float32, device=dev)
        need_logits = s_len * 256
        if (
            self._moe_route_logits_scratch is None
            or self._moe_route_logits_scratch.numel() < need_logits
        ):
            self._moe_route_logits_scratch = torch.empty((need_logits,), dtype=torch.float32, device=dev)
        if self._moe_probs_buf is None or self._moe_probs_buf.numel() < s_len * 8:
            self._moe_probs_buf = torch.empty((s_len * 8,), dtype=torch.float32, device=dev)
            self._moe_ids_buf = torch.empty((s_len * 8,), dtype=torch.int64, device=dev)

        if self.moe_int8 and self._use_sm80_cpp:
            # Track B1/C2/D1 INT8 scratch (never allocate 393 MiB _moe_gu_out_scratch in this mode!)
            use_w4_fused = self._use_moe_w4_fused
            need_hx = s_len * d_head
            if (
                self._moe_head_x_i8_scratch is None
                or self._moe_head_x_i8_scratch.numel() < need_hx
            ):
                self._moe_head_x_i8_scratch = torch.empty((need_hx,), dtype=torch.int8, device=dev)
                self._moe_head_x_sc_scratch = torch.empty((s_len,), dtype=torch.float32, device=dev)
            if not use_w4_fused:
                need_w = epb * (2 * d_expert) * d_head
                if self._moe_w_i8_scratch is None or self._moe_w_i8_scratch.numel() < need_w:
                    self._moe_w_i8_scratch = torch.empty((need_w,), dtype=torch.int8, device=dev)
                if self._use_moe_async_unpack:
                    # Pre-allocate the async W_down unpack destination on first MoE use so steady-state
                    # VRAM is stable; _decide_cache_vram() reserves the same bytes via wdn_reserve when
                    # this scratch is still None at the initial cache decision.
                    need_wdn_pre = epb * d_head * d_expert
                    if (
                        self._moe_wdn_i8_scratch is None
                        or self._moe_wdn_i8_scratch.numel() < need_wdn_pre
                    ):
                        self._moe_wdn_i8_scratch = torch.empty(
                            (need_wdn_pre,), dtype=torch.int8, device=dev
                        )
            need_h = hot_limit * d_expert
            if self._moe_h_i8_scratch is None or self._moe_h_i8_scratch.numel() < need_h:
                self._moe_h_i8_scratch = torch.empty((need_h,), dtype=torch.int8, device=dev)
            if use_w4_fused:
                # v0.6 Track F3: only Tmp_h_bf16 + Out_h_i8 + Out_h_scales needed (0 W_i8 scratch!)
                if self._moe_h_sc_scratch is None or self._moe_h_sc_scratch.numel() < hot_limit:
                    self._moe_h_sc_scratch = torch.empty(
                        (hot_limit,), dtype=torch.float32, device=dev
                    )
                if self._moe_hrot_scratch is None or self._moe_hrot_scratch.numel() < need_h:
                    self._moe_hrot_scratch = torch.empty((need_h,), dtype=torch.bfloat16, device=dev)
            if not use_w4_fused and (self._use_moe_v3 or self._use_moe_v2):
                # v0.3/v0.4 Track C2/D1: per-256-block H scales + reusable GPU batch-plan buffers.
                need_h_sc = hot_limit * (d_expert // 256)
                if (
                    self._moe_h_sc_grp256_scratch is None
                    or self._moe_h_sc_grp256_scratch.numel() < need_h_sc
                ):
                    self._moe_h_sc_grp256_scratch = torch.empty(
                        (need_h_sc,), dtype=torch.float32, device=dev
                    )
                if self._moe_plan_eids is None or self._moe_plan_eids.numel() < 256:
                    self._moe_plan_eids = torch.empty((256,), dtype=torch.int32, device=dev)
                max_plan_tiles = (hot_limit + 63) // 64 + 256
                if (
                    self._moe_plan_tiles is None
                    or self._moe_plan_tiles.shape[0] < max_plan_tiles
                ):
                    self._moe_plan_tiles = torch.empty(
                        (max_plan_tiles, 3), dtype=torch.int32, device=dev
                    )
                if self._moe_plan_ntiles is None:
                    self._moe_plan_ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
            if use_w4_fused:
                pass
            elif self._use_moe_v3:
                # v0.4 Track D1: ~250 MiB VRAM saved vs v0.2 — NO _moe_hrot_scratch (192 MiB BF16),
                # NO _moe_x_i8_scratch/_moe_x_sc_scratch (24 MiB), NO _moe_x_scratch (48 MiB BF16 dn_out).
                # Only w_gu (32 MiB @ epb=16) + w_dn (16 MiB @ epb=16) resident for L2-hot sequential use.
                need_wdn = epb * d_head * d_expert
                if (
                    self._moe_wdn_i8_scratch is None
                    or self._moe_wdn_i8_scratch.numel() < need_wdn
                ):
                    self._moe_wdn_i8_scratch = torch.empty((need_wdn,), dtype=torch.int8, device=dev)
                if self._moe_plan_meta is None:
                    self._moe_plan_meta = torch.empty((2,), dtype=torch.int32, device=dev)
            elif self._use_moe_v2:
                need_x = hot_limit * d_head
                if self._moe_x_i8_scratch is None or self._moe_x_i8_scratch.numel() < need_x:
                    self._moe_x_i8_scratch = torch.empty((need_x,), dtype=torch.int8, device=dev)
                    self._moe_x_sc_scratch = torch.empty((hot_limit,), dtype=torch.float32, device=dev)
                # BF16 dn_out staging buffer for weighted_scatter_add_i32_cpp
                if self._moe_x_scratch is None or self._moe_x_scratch.numel() < need_x:
                    self._moe_x_scratch = torch.empty((need_x,), dtype=torch.bfloat16, device=dev)
            elif self._use_moe_v32:
                # v0.5 Track E2: INT8-staged Tmp_h (96 MiB int8, NOT 192 MiB BF16) + fp16 group scales.
                # No _moe_hrot_scratch in v32 mode.
                if self._moe_h_sc_scratch is None or self._moe_h_sc_scratch.numel() < hot_limit:
                    self._moe_h_sc_scratch = torch.empty(
                        (hot_limit,), dtype=torch.float32, device=dev
                    )
                if (
                    self._moe_tmp_h_i8_scratch is None
                    or self._moe_tmp_h_i8_scratch.numel() < need_h
                ):
                    self._moe_tmp_h_i8_scratch = torch.empty((need_h,), dtype=torch.int8, device=dev)
                sc_cols = d_expert // (64 if self._use_moe_gu_sim64 else 128)
                need_h_sc = hot_limit * sc_cols
                if (
                    self._moe_tmp_h_sc_f16_scratch is None
                    or self._moe_tmp_h_sc_f16_scratch.numel() < need_h_sc
                ):
                    self._moe_tmp_h_sc_f16_scratch = torch.empty(
                        (need_h_sc,), dtype=torch.float16, device=dev
                    )
            elif self._use_moe_v31:
                # v0.4.0 Track D1-v3.1: fused indirect gather + coalesced uint4 writeback +
                # per-token [M] H scales. Only _moe_h_sc_scratch + _moe_hrot_scratch (Tmp_h_bf16)
                # are needed up front (no _moe_x_i8/_moe_x_sc/_moe_x/_moe_wdn_i8 -> ~104 MiB saved).
                if self._moe_h_sc_scratch is None or self._moe_h_sc_scratch.numel() < hot_limit:
                    self._moe_h_sc_scratch = torch.empty(
                        (hot_limit,), dtype=torch.float32, device=dev
                    )
                if self._moe_hrot_scratch is None or self._moe_hrot_scratch.numel() < need_h:
                    self._moe_hrot_scratch = torch.empty((need_h,), dtype=torch.bfloat16, device=dev)
            else:
                need_x = hot_limit * d_head
                if self._moe_x_i8_scratch is None or self._moe_x_i8_scratch.numel() < need_x:
                    self._moe_x_i8_scratch = torch.empty((need_x,), dtype=torch.int8, device=dev)
                    self._moe_x_sc_scratch = torch.empty((hot_limit,), dtype=torch.float32, device=dev)
                need_wdn = epb * d_head * d_expert
                if self._moe_wdn_i8_scratch is None or self._moe_wdn_i8_scratch.numel() < need_wdn:
                    self._moe_wdn_i8_scratch = torch.empty((need_wdn,), dtype=torch.int8, device=dev)
                if self._moe_h_sc_scratch is None or self._moe_h_sc_scratch.numel() < hot_limit:
                    self._moe_h_sc_scratch = torch.empty((hot_limit,), dtype=torch.float32, device=dev)
                # Intermediate SwiGLU7 BF16 staging buffer (96 MiB, 297 MiB smaller than v0.1 gu_out!)
                if self._moe_hrot_scratch is None or self._moe_hrot_scratch.numel() < need_h:
                    self._moe_hrot_scratch = torch.empty((need_h,), dtype=torch.bfloat16, device=dev)
                # BF16 dn_out staging buffer for weighted_scatter_add_i32_cpp
                if self._moe_x_scratch is None or self._moe_x_scratch.numel() < need_x:
                    self._moe_x_scratch = torch.empty((need_x,), dtype=torch.bfloat16, device=dev)
        else:
            # BF16 bit-exact path scratch
            need_w = epb * (2 * d_expert) * d_head
            if self._moe_w_scratch is None or self._moe_w_scratch.numel() < need_w:
                self._moe_w_scratch = torch.empty((need_w,), dtype=torch.bfloat16, device=dev)
            need_wdn = epb * d_head * d_expert
            if self._moe_wdn_scratch is None or self._moe_wdn_scratch.numel() < need_wdn:
                self._moe_wdn_scratch = torch.empty((need_wdn,), dtype=torch.bfloat16, device=dev)
            need_x = hot_limit * d_head
            if self._moe_x_scratch is None or self._moe_x_scratch.numel() < need_x:
                self._moe_x_scratch = torch.empty((need_x,), dtype=torch.bfloat16, device=dev)
            need_gu = hot_limit * (2 * d_expert)
            if self._moe_gu_out_scratch is None or self._moe_gu_out_scratch.numel() < need_gu:
                self._moe_gu_out_scratch = torch.empty((need_gu,), dtype=torch.bfloat16, device=dev)
            need_hr = hot_limit * d_expert
            if self._moe_hrot_scratch is None or self._moe_hrot_scratch.numel() < need_hr:
                self._moe_hrot_scratch = torch.empty((need_hr,), dtype=torch.bfloat16, device=dev)
            need_dn = hot_limit * d_head
            if self._moe_dn_out_scratch is None or self._moe_dn_out_scratch.numel() < need_dn:
                self._moe_dn_out_scratch = torch.empty((need_dn,), dtype=torch.bfloat16, device=dev)
            need_hx = s_len * d_head
            if self._moe_head_rot_scratch is None or self._moe_head_rot_scratch.numel() < need_hx:
                self._moe_head_rot_scratch = torch.empty((need_hx,), dtype=torch.bfloat16, device=dev)

    def _ensure_a2a_pool(self, need_elems: int) -> Tensor:
        if self._a2a_pool is None or self._a2a_pool.numel() < need_elems:
            self._a2a_pool = torch.empty((need_elems,), dtype=torch.bfloat16, device=self.device)
        return self._a2a_pool

    def _select_batch_eids(
        self, base: int, lo: int, hi: int, c_slice: list[int]
    ) -> tuple[Tensor, list[int]]:
        """Return (e_ids_gpu, batch_counts) with ZERO cudaStreamSynchronize!
        When >=50% of experts in [lo, hi) are active (99.9% of batches), slice _iota_e
        directly (0 alloc, 0 H2D copy; empty experts produce 0 GEMM tiles). Otherwise
        upload active indices via a 64-slot pinned->GPU ring with per-slot CUDA event
        fencing and non_blocking=True."""
        self._ensure_eids_ring()
        span = hi - lo
        active_local = [a for a, cnt in enumerate(c_slice) if cnt > 0]
        if (
            self._iota_e is not None
            and (base + hi) <= self._iota_e.numel()
            and len(active_local) * 2 >= span
        ):
            return self._iota_e[base + lo : base + hi], c_slice
        active_counts = [c_slice[a] for a in active_local]
        n_act = len(active_local)
        if (
            self._eids_pin_ring is not None
            and self._eids_gpu_ring is not None
            and self._eids_slot_events is not None
            and self._eids_slot_used is not None
            and n_act <= 256
        ):
            slot = self._eids_ring_idx & (_EIDS_RING_SLOTS - 1)
            self._eids_ring_idx = slot + 1
            if self._eids_slot_used[slot]:
                self._eids_slot_events[slot].synchronize()
                self._eids_slot_used[slot] = False
            pin_sl = self._eids_pin_ring[slot, :n_act]
            pin_np = pin_sl.numpy()
            for idx_i, a in enumerate(active_local):
                pin_np[idx_i] = base + lo + a
            gpu_sl = self._eids_gpu_ring[slot, :n_act]
            gpu_sl.copy_(pin_sl, non_blocking=True)
            self._eids_slot_events[slot].record(torch.cuda.current_stream(self.device))
            self._eids_slot_used[slot] = True
            return gpu_sl, active_counts
        e_ids = torch.tensor([base + lo + a for a in active_local], dtype=torch.int32, device=self.device)
        return e_ids, active_counts

    def _ensure_sage_ws(self, valid: int, hq: int, hkv: int) -> None:
        need = sm80_ext.sage_attn_ws_bytes(int(valid), int(hq), int(hkv))
        if need <= 0:
            return
        if self._sage_ws is None or self._sage_ws.numel() < need:
            self._sage_ws = torch.empty((need,), dtype=torch.uint8, device=self.device)

    def _ensure_sage_v4_ws(self, valid: int, hq: int, hkv: int, enable_sparse: bool) -> None:
        need = sm80_ext.sage_attn_v4_ws_bytes(int(valid), int(hq), int(hkv), bool(enable_sparse))
        if need <= 0:
            return
        if self._sage_ws is None or self._sage_ws.numel() < need:
            self._sage_ws = torch.empty((need,), dtype=torch.uint8, device=self.device)

    def reset_cache(self, total_steps: Optional[int] = None) -> None:
        if total_steps is not None:
            self.total_steps = int(total_steps)
        if self.device.type == "cuda":
            # v0.6 Track F2: main-stream MoE compute may still be reading the single offload
            # slot when reset_cache() disarms the _ev_offload_free wait guard.
            torch.cuda.current_stream(self.device).synchronize()
            if self._ev_offload_free is not None:
                self._ev_offload_free.synchronize()
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
            if self._unpack_stream is not None:
                self._unpack_stream.synchronize()
            if self._aux_stream is not None:
                self._aux_stream.synchronize()
        self._step_idx = 0
        self._consec_skips = 0
        self._total_skips = 0
        self._hit_steps = []
        self._last_step_was_hit = False
        self._skip_moe_this_step = False
        self._cur_h2_cpu = None
        self._prev_h2_cpu = None
        self._prev_r_cpu = None
        self._prefetched_layer = None
        prefetched_cuda = isinstance(self._prefetched_gpu, dict) and any(
            isinstance(t, Tensor) and t.is_cuda for t in self._prefetched_gpu.values()
        )
        self._prefetched_gpu = None
        # v0.6 F2/F4/F5b: keep _offload_slot_gpu allocated for reuse; just reset slot state.
        self._offload_slot_layer = None
        self._offload_free_pending = False
        self._parallel_a2a_order = "exact"
        self._a2a_span_key = None
        self._a2a_moe_v_span = None
        self._a2a_attn_v_span = None
        self._a2a_cur_rows = 0
        self._w4a8_last_main_mk = None
        had_sage_masks = bool(self._sage_mask_cache)
        self._sage_mask_cache.clear()
        self._sage_mask_saved_step.clear()
        self._sage_mask_keys.clear()
        self._sage_mask_valid = -1
        cleared_cuda = prefetched_cuda or had_sage_masks or any(
            isinstance(t, Tensor) and t.is_cuda
            for t in (
                self._pin_h2_slots[0],
                self._pin_h2_slots[1],
                self._pin_r_buf,
                self._h2_i8_buf,
                self._h2_sc_buf,
                self._num_den_buf,
            )
        ) or any(isinstance(t, Tensor) and t.is_cuda for _, t, _ in self._r_hist_i8)
        self._pin_h2_slots = [None, None]
        self._pin_r_buf = None
        self._pin_h2_idx = 0
        self._vram_cache_decision = None
        self._use_i8_vram_cache = False
        self._i8_vram_hist_cap = 3
        self._h2_i8_buf = None
        self._h2_sc_buf = None
        self._r_hist_i8 = []
        self._pin_r_hist_i8 = [None, None]
        self._pin_r_hist_idx = 0
        self._num_den_buf = None
        if cleared_cuda and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def set_cache_mode(self, mode: str) -> None:
        """v0.7 Track G1: switch First-Block Cache preset dynamically (e.g. per --serve-queue job)."""
        if mode != "Off" and mode not in _CACHE_PRESETS:
            raise ValueError(
                f"Invalid cache_mode {mode!r}; expected 'Off' or one of {sorted(_CACHE_PRESETS)}"
            )
        self.cache_mode = mode
        self._vram_cache_decision = None

    def get_cache_stats(self) -> dict:
        """v0.7 Track G1: expose per-job cache hits/skips for serve-queue reporting."""
        return {
            "cache_mode": self.cache_mode,
            "total_skips": int(self._total_skips),
            "hit_steps": list(self._hit_steps),
        }

    def _init_offload_slot_gpu(self) -> None:
        """v0.6 Track F2: pre-allocate ONE persistent GPU offload slot from the first offloaded layer."""
        if not self._single_slot_offload or self._offload_slot_gpu is not None:
            return
        off_layers = [
            li for li in self._moe_packs if not self._moe_is_resident.get(li, True)
        ]
        if not off_layers:
            return
        cpu_pack = self._moe_packs[off_layers[0]]
        dev = self.device
        slot: dict[str, Tensor] = {}
        for k in ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc"):
            src = cpu_pack[k]
            slot[k] = torch.empty(src.shape, dtype=src.dtype, device=dev)
        slot["gu_cb"] = cpu_pack["gu_cb"]
        slot["dn_cb"] = cpu_pack["dn_cb"]
        self._offload_slot_gpu = slot
        self._offload_slot_layer = None

    def _enqueue_prefetch(self, next_layer_idx: int) -> None:
        if next_layer_idx not in self._moe_packs or self._moe_is_resident.get(next_layer_idx, True):
            return
        if self._single_slot_offload:
            if self._offload_slot_gpu is None:
                self._init_offload_slot_gpu()
            if self._offload_slot_gpu is not None:
                if self._offload_slot_layer == next_layer_idx:
                    return
                cpu_pack = self._moe_packs[next_layer_idx]
                slot = self._offload_slot_gpu
                if self._copy_stream is not None:
                    with torch.cuda.stream(self._copy_stream):
                        if (
                            (self._offload_slot_layer is not None or self._offload_free_pending)
                            and self._ev_offload_free is not None
                        ):
                            self._copy_stream.wait_event(self._ev_offload_free)
                            # _copy_stream is FIFO: all earlier prefetches are now ordered after
                            # the recorded free event, so the pending flag can be cleared.
                            self._offload_free_pending = False
                        for k in ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc"):
                            slot[k].copy_(cpu_pack[k], non_blocking=True)
                        slot["gu_cb"] = cpu_pack["gu_cb"]
                        slot["dn_cb"] = cpu_pack["dn_cb"]
                        if self._ev_offload_ready is not None:
                            self._ev_offload_ready.record(self._copy_stream)
                else:
                    for k in ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc"):
                        slot[k].copy_(cpu_pack[k], non_blocking=False)
                    slot["gu_cb"] = cpu_pack["gu_cb"]
                    slot["dn_cb"] = cpu_pack["dn_cb"]
                self._offload_slot_layer = next_layer_idx
                return
        if self._prefetched_layer == next_layer_idx and self._prefetched_gpu is not None:
            return
        cpu_pack = self._moe_packs[next_layer_idx]
        dev = self.device
        if self._copy_stream is not None:
            with torch.cuda.stream(self._copy_stream):
                gpu_pack = {
                    "gu_q": cpu_pack["gu_q"].to(dev, non_blocking=True),
                    "gu_sr": cpu_pack["gu_sr"].to(dev, non_blocking=True),
                    "gu_sc": cpu_pack["gu_sc"].to(dev, non_blocking=True),
                    "gu_cb": cpu_pack["gu_cb"],
                    "dn_q": cpu_pack["dn_q"].to(dev, non_blocking=True),
                    "dn_sr": cpu_pack["dn_sr"].to(dev, non_blocking=True),
                    "dn_sc": cpu_pack["dn_sc"].to(dev, non_blocking=True),
                    "dn_cb": cpu_pack["dn_cb"],
                }
        else:
            gpu_pack = {
                k: (v.to(dev) if isinstance(v, Tensor) and not v.is_cuda else v)
                for k, v in cpu_pack.items()
            }
        self._prefetched_layer = next_layer_idx
        self._prefetched_gpu = gpu_pack

    def _acquire_moe_gpu_pack(self, layer_idx: int) -> tuple[dict, bool]:
        if self._moe_is_resident[layer_idx]:
            self._enqueue_prefetch(layer_idx + 1)
            return self._moe_packs[layer_idx], False

        if self._single_slot_offload:
            if self._offload_slot_gpu is None:
                self._init_offload_slot_gpu()
            if self._offload_slot_layer != layer_idx:
                self._enqueue_prefetch(layer_idx)
            if self._copy_stream is not None:
                cur_s = torch.cuda.current_stream(self.device)
                if self._ev_offload_ready is not None:
                    cur_s.wait_event(self._ev_offload_ready)
                else:
                    cur_s.wait_stream(self._copy_stream)
            return self._offload_slot_gpu, True

        if self._prefetched_layer != layer_idx or self._prefetched_gpu is None:
            self._enqueue_prefetch(layer_idx)
        gpu_pack = self._prefetched_gpu
        if self._copy_stream is not None:
            cur_s = torch.cuda.current_stream(self.device)
            cur_s.wait_stream(self._copy_stream)
            # CRITICAL: gpu_pack tensors were allocated on _copy_stream and will be consumed on cur_s.
            # Recording cur_s prevents PyTorch's caching allocator from recycling their storage into
            # the next _enqueue_prefetch on _copy_stream while cur_s kernels are still reading them!
            for t in gpu_pack.values():
                if isinstance(t, Tensor) and t.is_cuda:
                    t.record_stream(cur_s)
        self._prefetched_layer = None
        self._prefetched_gpu = None
        self._enqueue_prefetch(layer_idx + 1)
        return gpu_pack, True

    def _release_moe_gpu_pack(self, layer_idx: int, release_after: bool) -> None:
        """v0.6 Track F2: record slot-free event and immediately prefetch layer_idx+1 into the single slot."""
        if release_after and self._single_slot_offload and self._offload_slot_gpu is not None:
            if self._ev_offload_free is not None and self.device.type == "cuda":
                cur_s = torch.cuda.current_stream(self.device)
                self._ev_offload_free.record(cur_s)
                self._offload_free_pending = True
            self._enqueue_prefetch(layer_idx + 1)

    def _get_w4a8_act_ws(self, m: int, k: int) -> tuple[Tensor, Tensor]:
        """v0.6 Track F4: per-stream reusable W4A8 activation INT8 workspace (aux never aliases MoE scratch)."""
        m = int(m)
        k = int(k)
        on_aux = False
        if self.device.type == "cuda" and self._aux_stream is not None:
            on_aux = torch.cuda.current_stream(self.device) == self._aux_stream
        if on_aux:
            if self._w4a8_x_i8_ws_aux is None or self._w4a8_x_i8_ws_aux.numel() < m * k:
                self._w4a8_x_i8_ws_aux = torch.empty(
                    (max(1, m * k),), dtype=torch.int8, device=self.device
                )
            if self._w4a8_x_sc_ws_aux is None or self._w4a8_x_sc_ws_aux.numel() < m:
                self._w4a8_x_sc_ws_aux = torch.empty(
                    (max(1, m),), dtype=torch.float32, device=self.device
                )
            return (
                self._w4a8_x_i8_ws_aux.view(-1)[: m * k].view(m, k),
                self._w4a8_x_sc_ws_aux.view(-1)[:m],
            )
        if self._w4a8_x_sc_ws_main is None or self._w4a8_x_sc_ws_main.numel() < m:
            self._w4a8_x_sc_ws_main = torch.empty(
                (max(1, m),), dtype=torch.float32, device=self.device
            )
        if self._moe_hrot_scratch is not None and self._moe_hrot_scratch.nbytes >= m * k:
            i8 = self._moe_hrot_scratch.view(torch.int8)[: m * k].view(m, k)
            # Aliasing _moe_hrot_scratch makes the dedicated main INT8 workspace redundant.
            self._w4a8_x_i8_ws_main = None
            return i8, self._w4a8_x_sc_ws_main.view(-1)[:m]
        if self._w4a8_x_i8_ws_main is None or self._w4a8_x_i8_ws_main.numel() < m * k:
            self._w4a8_x_i8_ws_main = torch.empty(
                (max(1, m * k),), dtype=torch.int8, device=self.device
            )
        return (
            self._w4a8_x_i8_ws_main.view(-1)[: m * k].view(m, k),
            self._w4a8_x_sc_ws_main.view(-1)[:m],
        )

    def _linear_video_w4a8_cpp(
        self,
        rows: Tensor,
        q: Tensor,
        sr: Tensor,
        sc: Tensor,
        cb: Tensor,
        rot: int,
        *,
        reuse_x_i8: bool = False,
        out_buf: Optional[Tensor] = None,
        beta: float = 0.0,
    ) -> Tensor:
        """v0.6 Track F4 native SM80 W4A8 INT8 dense linear wrapper with per-stream workspace."""
        rows_c = rows if rows.is_contiguous() else rows.contiguous()
        m = int(rows_c.shape[0])
        k = int(q.shape[1]) * 2
        n = int(q.shape[0])
        x_i8, x_sc = self._get_w4a8_act_ws(m, k)
        valid_out = (
            out_buf is not None
            and out_buf.is_contiguous()
            and out_buf.dtype == torch.bfloat16
            and out_buf.device == q.device
            and out_buf.numel() >= m * n
        )
        if beta != 0.0 and not valid_out:
            raise RuntimeError(
                "_linear_video_w4a8_cpp beta accumulation requires valid contiguous bf16 out_buf"
            )
        use_out = out_buf if valid_out else None
        res = sm80_ext.w4a8_linear_i8_bf16_cpp(
            rows_c,
            q.contiguous(),
            sr.contiguous(),
            sc.contiguous(),
            cb.contiguous(),
            rot_size=int(rot),
            reuse_x_i8=bool(reuse_x_i8),
            beta=float(beta),
            x_i8_ws=x_i8,
            x_sc_ws=x_sc,
            out_buf=use_out,
        )
        if not reuse_x_i8:
            on_aux = (
                self.device.type == "cuda"
                and self._aux_stream is not None
                and torch.cuda.current_stream(self.device) == self._aux_stream
            )
            if not on_aux:
                self._w4a8_last_main_mk = (m, k)
        if out_buf is not None and res.data_ptr() != out_buf.data_ptr():
            out_buf.copy_(res)
            return out_buf
        return res

    def _sage_mask_plan(
        self,
        ctx,
        layer_idx: int,
        ci: int,
        q_cnt: int,
        top_p: float,
        loc_rad: int,
        prot_tail: int,
    ) -> tuple[int, Optional[Tensor]]:
        """v0.6 Track F5b: decide sparse block-mask save/reuse mode and cached packed-mask buffer."""
        if self._sage_mask_valid != int(ctx.valid):
            self._sage_mask_cache.clear()
            self._sage_mask_saved_step.clear()
            self._sage_mask_keys.clear()
            self._sage_mask_valid = int(ctx.valid)
        entry_key = (
            int(ctx.valid),
            round(float(top_p), 5),
            int(loc_rad),
            int(prot_tail),
            int(q_cnt),
        )
        start_s = sm80_ext.sm80_sage_mask_reuse_start()
        interval = sm80_ext.sm80_sage_mask_reuse_interval()
        ckey = (int(layer_idx), int(ci))
        if self._sage_mask_keys.get(ckey) != entry_key:
            self._sage_mask_saved_step.pop(ckey, None)
            self._sage_mask_keys[ckey] = entry_key
        if self._step_idx < start_s:
            return 0, None
        saved_step = self._sage_mask_saved_step.get(ckey, -9999)
        if (
            ckey not in self._sage_mask_cache
            or self._step_idx < saved_step
            or (self._step_idx - saved_step) >= interval
        ):
            nbytes = sm80_ext.sage_attn_v4_mask_bytes(int(ctx.valid), int(q_cnt))
            if nbytes <= 0:
                return 0, None
            buf = self._sage_mask_cache.get(ckey)
            if (
                buf is None
                or buf.numel() < nbytes
                or not buf.is_cuda
                or buf.device != self.device
            ):
                buf = torch.empty((nbytes,), dtype=torch.uint8, device=self.device)
                self._sage_mask_cache[ckey] = buf
            self._sage_mask_saved_step[ckey] = self._step_idx
            return 1, buf
        return 2, self._sage_mask_cache[ckey]

    def _bind_quantized_linear(
        self,
        layer,
        local_prefix: str,
        q: Tensor,
        sr: Tensor,
        sc: Tensor,
        cb: Optional[Tensor],
        gs: int,
        rot: int,
        bits: int,
    ) -> None:
        w4a8_ops = self.w4a8_ops
        mod = layer.get_submodule(local_prefix)
        if bits != 4:
            w = w4a8_ops.dequant_w4a8(
                q, sr, sc, cb, group_size=gs, convrot_groupsize=rot, bits=bits, out_dtype=torch.bfloat16
            )
            _set_module_param(layer, f"{local_prefix}.weight", w)
            return

        cb_f = cb.float() if cb is not None else None
        ck = self._ck
        use_ck = self.linear_mode == "hybrid" and ck is not None and q.is_cuda

        def _w4a8_ok(rows: Tensor, qp: Tensor, srp: Tensor) -> bool:
            if not (self._use_w4a8_cpp and use_ck and not self._force_w4a16):
                return False
            if not (gs == 16 and rot in (0, 256) and cb_f is not None):
                return False
            if not (rows.is_cuda and rows.ndim == 2 and rows.dtype == torch.bfloat16):
                return False
            if srp.element_size() != 1 or not qp.is_cuda:
                return False
            k = int(qp.shape[1]) * 2
            if k < 128 or k % 64 != 0 or int(rows.shape[1]) != k:
                return False
            if rot == 256 and k % 256 != 0:
                return False
            return True

        def _clear_w4a8_main_mk() -> None:
            if self.device.type == "cuda" and self._aux_stream is not None:
                if torch.cuda.current_stream(self.device) == self._aux_stream:
                    return
            self._w4a8_last_main_mk = None

        # v0.4 Track D3: zero-extra-VRAM split W_qkv ('qkv'/'all') / W_split ('all' only).
        if self._use_split_proj and bits == 4 and mod.num_modality == 1:
            n_rows_q = int(q.shape[0])
            split_kind = None
            if local_prefix == "attention.linear_qkv" and n_rows_q == 80 * 128:
                split_kind = "qkv"
            elif (
                self._split_proj_mode == "all"
                and local_prefix == "mlp.split_linear"
                and n_rows_q == 16 * 512
            ):
                split_kind = "split"
            if split_kind is not None:
                dev_q = q.device
                if split_kind == "qkv":
                    d_h = 128
                    heads_c0 = (
                        [r * 16 + h for r in range(4) for h in range(4)]
                        + [64 + r * 2 + 0 for r in range(4)]
                        + [72 + r * 2 + 0 for r in range(4)]
                    )
                    heads_rest = (
                        [r * 16 + h for r in range(4) for h in range(4, 16)]
                        + [64 + r * 2 + 1 for r in range(4)]
                        + [72 + r * 2 + 1 for r in range(4)]
                    )
                    n_rows = 80 * d_h
                else:
                    d_h = 512
                    heads_c0 = [r * 4 + 0 for r in range(4)]
                    heads_rest = [r * 4 + h for r in range(4) for h in range(1, 4)]
                    n_rows = 16 * d_h
                offs = torch.arange(d_h, dtype=torch.int64, device=dev_q).unsqueeze(0)
                idx_c0 = (
                    torch.tensor(heads_c0, dtype=torch.int64, device=dev_q).unsqueeze(1) * d_h + offs
                ).reshape(-1).contiguous()
                idx_rest = (
                    torch.tensor(heads_rest, dtype=torch.int64, device=dev_q).unsqueeze(1) * d_h + offs
                ).reshape(-1).contiguous()
                assert int(idx_c0.numel()) + int(idx_rest.numel()) == n_rows_q
                q_c0 = q.index_select(0, idx_c0).contiguous()
                sr_c0 = sr.index_select(0, idx_c0).contiguous()
                sc_c0 = sc.index_select(0, idx_c0).contiguous()
                q_rest = q.index_select(0, idx_rest).contiguous()
                sr_rest = sr.index_select(0, idx_rest).contiguous()
                sc_rest = sc.index_select(0, idx_rest).contiguous()
                # Immediately drop full-weight references so 0.00 MiB extra VRAM is held.
                del q, sr, sc

                def _make_part_fwd(qp: Tensor, srp: Tensor, scp: Tensor):
                    def _linear_video_p(
                        rows: Tensor,
                        out_buf: Optional[Tensor] = None,
                        *,
                        reuse_x_i8: bool = False,
                    ) -> Tensor:
                        if use_ck and not self._force_w4a16:
                            if _w4a8_ok(rows, qp, srp):
                                do_reuse = bool(
                                    reuse_x_i8
                                    and int(rows.shape[0]) > 0
                                    and self._w4a8_last_main_mk
                                    == (int(rows.shape[0]), int(qp.shape[1]) * 2)
                                )
                                return self._linear_video_w4a8_cpp(
                                    rows,
                                    qp,
                                    srp,
                                    scp,
                                    cb_f,
                                    rot,
                                    reuse_x_i8=do_reuse,
                                    out_buf=out_buf,
                                    beta=0.0,
                                )
                            _clear_w4a8_main_mk()
                            res = ck.w4a8_int8_linear(
                                rows,
                                qp,
                                srp,
                                scp,
                                codebook=cb_f,
                                group_size=gs,
                                convrot_groupsize=rot,
                                out_dtype=rows.dtype,
                            )
                            if out_buf is not None:
                                out_buf.copy_(res)
                                return out_buf
                            return res
                        return _triton_w4a16_linear(
                            rows, qp, srp, scp, cb_f, gs, rot, w4a8_ops, out_buf=out_buf
                        )

                    def _fwd_p(
                        x: Tensor,
                        sizes: Optional[list[int]] = None,
                        *,
                        reuse_x_i8: bool = False,
                    ) -> Tensor:
                        if self._force_w4a16 or not use_ck:
                            return _triton_w4a16_linear(
                                x, qp, srp, scp, cb_f, gs, rot, w4a8_ops
                            )
                        v_len = self._cur_v_len
                        if v_len is not None and self._cur_total_s == x.shape[0]:
                            if v_len <= 0:
                                # All local rows on this SP rank are audio/text -> full W4A16!
                                return _triton_w4a16_linear(
                                    x, qp, srp, scp, cb_f, gs, rot, w4a8_ops
                                )
                            if v_len < x.shape[0]:
                                out = x.new_empty(x.shape[0], qp.shape[0])
                                _linear_video_p(
                                    x[:v_len], out_buf=out[:v_len], reuse_x_i8=reuse_x_i8
                                )
                                _triton_w4a16_linear(
                                    x[v_len:],
                                    qp,
                                    srp,
                                    scp,
                                    cb_f,
                                    gs,
                                    rot,
                                    w4a8_ops,
                                    out_buf=out[v_len:],
                                )
                                return out
                            return _linear_video_p(x, reuse_x_i8=reuse_x_i8)
                        return _linear_video_p(x)

                    return _fwd_p

                _fwd_part0 = _make_part_fwd(q_c0, sr_c0, sc_c0)
                _fwd_part1 = _make_part_fwd(q_rest, sr_rest, sc_rest)
                mod._fwd_split_pair = (_fwd_part0, _fwd_part1)
                self._patched_modules.append((mod, "_fwd_split_pair"))

                def _fwd_split(x: Tensor, sizes: Optional[list[int]] = None) -> Tensor:
                    c0 = _fwd_part0(x, sizes)
                    c1 = _fwd_part1(
                        x, sizes, reuse_x_i8=self._use_w4a8_cpp
                    )
                    out = x.new_empty((x.shape[0], n_rows))
                    out.index_copy_(1, idx_c0, c0)
                    out.index_copy_(1, idx_rest, c1)
                    return out

                mod.forward = _fwd_split
                self._patched_modules.append((mod, "forward"))
                return

        # v0.5 Track E1B: zero-extra-VRAM tail-split W_proj / W_merge along output columns.
        # Heads 0..2 (6144 cols) and Head 3 (2048 cols) are disjoint column slices of the same
        # [8192, 8192] weight; both parts share sc [N] and cb, so dropping q/sr immediately
        # holds 0.00 MiB extra VRAM while letting Chunk 2 / Head 2 projection overlap the final H2S DMA.
        if (
            self._use_split_out
            and bits == 4
            and mod.num_modality == 1
            and gs == 16
            and rot == 256
            and q.is_cuda
            and sr.element_size() == 1
        ):
            d_h = 0
            heads_012: list[int] = []
            heads_3: list[int] = []
            if local_prefix == "attention.linear_proj" and int(q.shape[1]) * 2 == 64 * 128:
                d_h = 128
                heads_012 = [rk * 16 + h for rk in range(4) for h in range(0, 12)]
                heads_3 = [rk * 16 + h for rk in range(4) for h in range(12, 16)]
            elif local_prefix == "mlp.merge_linear" and int(q.shape[1]) * 2 == 16 * 512:
                d_h = 512
                heads_012 = [rk * 4 + h for rk in range(4) for h in range(0, 3)]
                heads_3 = [rk * 4 + 3 for rk in range(4)]
            if d_h > 0:
                dev_q = q.device
                offs_q = torch.arange(d_h // 2, dtype=torch.int64, device=dev_q).unsqueeze(0)
                offs_sr = torch.arange(d_h // 16, dtype=torch.int64, device=dev_q).unsqueeze(0)
                offs_x = torch.arange(d_h, dtype=torch.int64, device=dev_q).unsqueeze(0)
                t_h012 = torch.tensor(heads_012, dtype=torch.int64, device=dev_q).unsqueeze(1)
                t_h3 = torch.tensor(heads_3, dtype=torch.int64, device=dev_q).unsqueeze(1)
                idx_q012 = (t_h012 * (d_h // 2) + offs_q).reshape(-1).contiguous()
                idx_sr012 = (t_h012 * (d_h // 16) + offs_sr).reshape(-1).contiguous()
                idx_x012 = (t_h012 * d_h + offs_x).reshape(-1).contiguous()
                idx_q3 = (t_h3 * (d_h // 2) + offs_q).reshape(-1).contiguous()
                idx_sr3 = (t_h3 * (d_h // 16) + offs_sr).reshape(-1).contiguous()
                idx_x3 = (t_h3 * d_h + offs_x).reshape(-1).contiguous()
                assert int(idx_x012.numel()) + int(idx_x3.numel()) == int(q.shape[1]) * 2
                q_012 = q.index_select(1, idx_q012).contiguous()
                sr_012 = sr.contiguous().view(torch.uint8).index_select(1, idx_sr012).view(sr.dtype).contiguous()
                q_3 = q.index_select(1, idx_q3).contiguous()
                sr_3 = sr.contiguous().view(torch.uint8).index_select(1, idx_sr3).view(sr.dtype).contiguous()
                # Immediately drop full-weight references so 0.00 MiB extra VRAM is held.
                del q, sr

                def _make_part_fwd(qp: Tensor, srp: Tensor):
                    def _linear_video_p(
                        rows: Tensor, out_buf: Optional[Tensor] = None
                    ) -> Tensor:
                        if use_ck and not self._force_w4a16:
                            if _w4a8_ok(rows, qp, srp):
                                return self._linear_video_w4a8_cpp(
                                    rows,
                                    qp,
                                    srp,
                                    sc,
                                    cb_f,
                                    rot,
                                    out_buf=out_buf,
                                    beta=0.0,
                                )
                            _clear_w4a8_main_mk()
                            res = ck.w4a8_int8_linear(
                                rows,
                                qp,
                                srp,
                                sc,
                                codebook=cb_f,
                                group_size=gs,
                                convrot_groupsize=rot,
                                out_dtype=rows.dtype,
                            )
                            if out_buf is not None:
                                out_buf.copy_(res)
                                return out_buf
                            return res
                        return _triton_w4a16_linear(
                            rows, qp, srp, sc, cb_f, gs, rot, w4a8_ops, out_buf=out_buf
                        )

                    def _fwd_p(
                        x: Tensor,
                        sizes: Optional[list[int]] = None,
                        *,
                        accum_out: Optional[Tensor] = None,
                    ) -> Tensor:
                        if accum_out is not None:
                            if self._force_w4a16 or not use_ck:
                                res = _triton_w4a16_linear(
                                    x, qp, srp, sc, cb_f, gs, rot, w4a8_ops
                                )
                                accum_out.add_(res)
                                return accum_out
                            v_len = self._cur_v_len
                            if v_len is not None and self._cur_total_s == x.shape[0]:
                                if v_len <= 0:
                                    res = _triton_w4a16_linear(
                                        x, qp, srp, sc, cb_f, gs, rot, w4a8_ops
                                    )
                                    accum_out.add_(res)
                                    return accum_out
                                if v_len < x.shape[0]:
                                    if _w4a8_ok(x[:v_len], qp, srp):
                                        self._linear_video_w4a8_cpp(
                                            x[:v_len],
                                            qp,
                                            srp,
                                            sc,
                                            cb_f,
                                            rot,
                                            out_buf=accum_out[:v_len],
                                            beta=1.0,
                                        )
                                    else:
                                        accum_out[:v_len].add_(_linear_video_p(x[:v_len]))
                                    res_a = _triton_w4a16_linear(
                                        x[v_len:], qp, srp, sc, cb_f, gs, rot, w4a8_ops
                                    )
                                    accum_out[v_len:].add_(res_a)
                                    return accum_out
                                if _w4a8_ok(x, qp, srp):
                                    self._linear_video_w4a8_cpp(
                                        x,
                                        qp,
                                        srp,
                                        sc,
                                        cb_f,
                                        rot,
                                        out_buf=accum_out,
                                        beta=1.0,
                                    )
                                    return accum_out
                                accum_out.add_(_linear_video_p(x))
                                return accum_out
                            accum_out.add_(_linear_video_p(x))
                            return accum_out
                        if self._force_w4a16 or not use_ck:
                            return _triton_w4a16_linear(
                                x, qp, srp, sc, cb_f, gs, rot, w4a8_ops
                            )
                        v_len = self._cur_v_len
                        if v_len is not None and self._cur_total_s == x.shape[0]:
                            if v_len <= 0:
                                return _triton_w4a16_linear(
                                    x, qp, srp, sc, cb_f, gs, rot, w4a8_ops
                                )
                            if v_len < x.shape[0]:
                                out = x.new_empty(x.shape[0], qp.shape[0])
                                _linear_video_p(x[:v_len], out_buf=out[:v_len])
                                _triton_w4a16_linear(
                                    x[v_len:],
                                    qp,
                                    srp,
                                    sc,
                                    cb_f,
                                    gs,
                                    rot,
                                    w4a8_ops,
                                    out_buf=out[v_len:],
                                )
                                return out
                        return _linear_video_p(x)

                    return _fwd_p

                _fwd_012 = _make_part_fwd(q_012, sr_012)
                _fwd_3 = _make_part_fwd(q_3, sr_3)
                mod._fwd_split_k_pair = (_fwd_012, _fwd_3)
                self._patched_modules.append((mod, "_fwd_split_k_pair"))

                def _fwd_split_k(x: Tensor, sizes: Optional[list[int]] = None) -> Tensor:
                    x_012 = x.index_select(1, idx_x012).contiguous()
                    y = _fwd_012(x_012, sizes)
                    del x_012
                    x_3 = x.index_select(1, idx_x3).contiguous()
                    _fwd_3(x_3, sizes, accum_out=y)
                    del x_3
                    return y

                mod.forward = _fwd_split_k
                self._patched_modules.append((mod, "forward"))
                return

        def _linear_video(
            rows: Tensor, q_: Tensor, sr_: Tensor, sc_: Tensor, out_buf: Optional[Tensor] = None
        ) -> Tensor:
            if use_ck and not self._force_w4a16:
                if _w4a8_ok(rows, q_, sr_):
                    return self._linear_video_w4a8_cpp(
                        rows, q_, sr_, sc_, cb_f, rot, out_buf=out_buf, beta=0.0
                    )
                _clear_w4a8_main_mk()
                res = ck.w4a8_int8_linear(
                    rows,
                    q_,
                    sr_,
                    sc_,
                    codebook=cb_f,
                    group_size=gs,
                    convrot_groupsize=rot,
                    out_dtype=rows.dtype,
                )
                if out_buf is not None:
                    out_buf.copy_(res)
                    return out_buf
                return res
            return _triton_w4a16_linear(
                rows, q_, sr_, sc_, cb_f, gs, rot, w4a8_ops, out_buf=out_buf
            )

        def _fwd(x: Tensor, sizes: Optional[list[int]] = None) -> Tensor:
            if mod.num_modality == 1:
                if self._force_w4a16 or not use_ck:
                    return _triton_w4a16_linear(x, q, sr, sc, cb_f, gs, rot, w4a8_ops)
                v_len = self._cur_v_len
                if v_len is not None and self._cur_total_s == x.shape[0]:
                    if v_len <= 0:
                        # All local rows on this SP rank are audio/text (~35x outliers) -> full W4A16!
                        return _triton_w4a16_linear(x, q, sr, sc, cb_f, gs, rot, w4a8_ops)
                    if v_len < x.shape[0]:
                        out = x.new_empty(x.shape[0], q.shape[0])
                        _linear_video(x[:v_len], q, sr, sc, out_buf=out[:v_len])
                        _triton_w4a16_linear(
                            x[v_len:], q, sr, sc, cb_f, gs, rot, w4a8_ops, out_buf=out[v_len:]
                        )
                        return out
                return _linear_video(x, q, sr, sc)

            out = x.new_empty(x.shape[0], mod.out_features)
            for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
                if rows.shape[0]:
                    r0, r1 = i * mod.out_features, (i + 1) * mod.out_features
                    if i == 0 and use_ck and not self._force_w4a16:
                        _linear_video(rows, q[r0:r1], sr[r0:r1], sc[r0:r1], out_buf=out_rows)
                    else:
                        _triton_w4a16_linear(
                            rows,
                            q[r0:r1],
                            sr[r0:r1],
                            sc[r0:r1],
                            cb_f,
                            gs,
                            rot,
                            w4a8_ops,
                            out_buf=out_rows,
                        )
            return out

        mod.forward = _fwd
        self._patched_modules.append((mod, "forward"))

    def _bind_chunked_ffns(self, layer_idx: int) -> None:
        layer = self.model.block.layers[layer_idx]
        w4a8_ops = self.w4a8_ops
        tchunk = self.token_chunk

        if hasattr(layer.mlp, "moe_mlp"):
            mlp_mod = layer.mlp
            moe_mod = mlp_mod.moe_mlp

            def _run_shared_mod_ffn(x_norm: Tensor, sizes: list[int], target: Tensor, accumulate: bool) -> None:
                n_all = x_norm.shape[0]
                v_split = max(0, min(int(sizes[0]), n_all)) if sizes else n_all
                for c0 in range(0, v_split, tchunk):
                    c1 = min(c0 + tchunk, v_split)
                    gu = mlp_mod.shared_gate_up_proj(x_norm[c0:c1])
                    h = w4a8_ops._swiglu7_fast(gu).to(x_norm.dtype)
                    del gu
                    dn = mlp_mod.shared_down_proj(h)
                    del h
                    if accumulate:
                        target[c0:c1].add_(dn)
                    else:
                        target[c0:c1].copy_(dn)
                if v_split < n_all:
                    prev_f = self._force_w4a16
                    self._force_w4a16 = True
                    try:
                        for c0 in range(v_split, n_all, tchunk):
                            c1 = min(c0 + tchunk, n_all)
                            gu = mlp_mod.shared_gate_up_proj(x_norm[c0:c1])
                            h = w4a8_ops._swiglu7_fast(gu).to(x_norm.dtype)
                            del gu
                            dn = mlp_mod.shared_down_proj(h)
                            del h
                            if accumulate:
                                target[c0:c1].add_(dn)
                            else:
                                target[c0:c1].copy_(dn)
                    finally:
                        self._force_w4a16 = prev_f

                num_mod = len(sizes)
                offset = 0
                for j, sz in enumerate(sizes):
                    if sz <= 0:
                        continue
                    for c0 in range(0, sz, tchunk):
                        c1 = min(c0 + tchunk, sz)
                        n = c1 - c0
                        sub_sizes = [n if k == j else 0 for k in range(num_mod)]
                        gu = mlp_mod.modality_gate_up_proj(x_norm[offset + c0 : offset + c1], sub_sizes)
                        h = w4a8_ops._swiglu7_fast(gu).to(x_norm.dtype)
                        del gu
                        target[offset + c0 : offset + c1].add_(mlp_mod.modality_down_proj(h, sub_sizes))
                        del h
                    offset += sz

            def _chunked_moe_mlp(x: Tensor, ctx) -> Tensor:
                from inference.infra import parallel

                sizes = list(ctx.sizes)
                x_norm = mlp_mod.pre_norm(x, sizes)

                if self._use_sm80_cpp and self._aux_stream is not None and parallel.world_size() > 1:
                    main_s = torch.cuda.current_stream(self.device)
                    aux_s = self._aux_stream
                    d_head = moe_mod.d_head
                    use_pipe = (
                        sm80_ext.sm80_pipe_a2a_enabled()
                        and self._use_dual_island_a2a
                        and moe_mod.local_heads == 4
                        and moe_mod.padded_heads == moe_mod.num_heads == 16
                        and getattr(moe_mod, "num_experts", 0) == 256
                        and (d_head % 256 == 0)
                        and (int(moe_mod.d_expert) % 256 == 0)
                        and hasattr(moe_mod, "_sm80_route_w")
                    )
                    split_pair = getattr(mlp_mod.split_linear, "_fwd_split_pair", None)
                    merge_k_pair = getattr(mlp_mod.merge_linear, "_fwd_split_k_pair", None)
                    if use_pipe:
                        s_rows = int(x_norm.shape[0])
                        head_elems = 4 * s_rows * d_head
                        pool = self._ensure_a2a_pool(9 * head_elems)
                        s_in_pool = [
                            pool[0:head_elems].view(4, s_rows, d_head),
                            pool[head_elems : 2 * head_elems].view(4, s_rows, d_head),
                        ]
                        r_in_pool = [
                            pool[2 * head_elems : 3 * head_elems].view(4, s_rows, d_head),
                            pool[3 * head_elems : 4 * head_elems].view(4, s_rows, d_head),
                            pool[4 * head_elems : 5 * head_elems].view(4, s_rows, d_head),
                        ]
                        s_out_pool = [
                            pool[5 * head_elems : 6 * head_elems].view(4, s_rows, d_head),
                            pool[6 * head_elems : 7 * head_elems].view(4, s_rows, d_head),
                        ]
                        r_out_pool = [
                            pool[7 * head_elems : 8 * head_elems].view(4, s_rows, d_head),
                            pool[8 * head_elems : 9 * head_elems].view(4, s_rows, d_head),
                        ]

                        if split_pair is not None:
                            # v0.4 Track D3: split W_split part0 (Head 0 for all ranks, 2048 rows)
                            # -> enqueue its S2H DMA immediately, then compute part1 (Heads 1..3, 6144 rows)
                            # while Head 0 crosses PCIe.
                            x_h0 = split_pair[0](x_norm)
                            sm80_ext.moe_extract_head_s2h_cpp(
                                x_h0.view(s_rows, 4, d_head), s_in_pool[0], 0
                            )
                            if not self._a2a_async(
                                r_in_pool[0], s_in_pool[0], 0, order="moe"
                            ):
                                raise RuntimeError(
                                    "Dual-Island async A2A unavailable (MoE S2H slot 0)"
                                )
                            x_h0 = None

                            if self._use_w4a8_cpp:
                                x_rest = split_pair[1](x_norm, reuse_x_i8=True)
                            else:
                                x_rest = split_pair[1](x_norm)
                            # Start shared/modality FFN on aux_s AFTER split_linear finishes so it
                            # never steals SMs from split_linear, overlapped with Heads 0-3 MoE.
                            aux_s.wait_stream(main_s)
                            x_norm.record_stream(aux_s)
                            with torch.cuda.stream(aux_s):
                                aux_out = torch.empty_like(x_norm)
                                _run_shared_mod_ffn(x_norm, sizes, aux_out, accumulate=False)
                                aux_out.record_stream(main_s)

                            sm80_ext.moe_extract_head_s2h_cpp(
                                x_rest.view(s_rows, 12, d_head), s_in_pool[1], 0
                            )
                            if not self._a2a_async(
                                r_in_pool[1], s_in_pool[1], 1, order="moe"
                            ):
                                raise RuntimeError(
                                    "Dual-Island async A2A unavailable (MoE S2H slot 1)"
                                )

                            def _enq_moe_in(idx: int, drop_x: bool = False) -> None:
                                nonlocal x_rest
                                # idx in (2, 3): x_rest has lH=3 per rank (local heads 1..3).
                                sb = s_in_pool[idx & 1]
                                sm80_ext.moe_extract_head_s2h_cpp(
                                    x_rest.view(s_rows, 12, d_head), sb, idx - 1
                                )
                                if drop_x:
                                    x_rest = None
                                rb = r_in_pool[idx % 3]
                                if not self._a2a_async(rb, sb, idx, order="moe"):
                                    raise RuntimeError(
                                        f"Dual-Island async A2A unavailable (MoE S2H slot {idx})"
                                    )
                        else:
                            # Launch critical-path split_linear FIRST, then make aux stream wait on it so
                            # shared/mod FFN never competes for SMs with split_linear.
                            x_sp = mlp_mod.split_linear(x_norm)
                            aux_s.wait_stream(main_s)
                            x_norm.record_stream(aux_s)
                            with torch.cuda.stream(aux_s):
                                aux_out = torch.empty_like(x_norm)
                                _run_shared_mod_ffn(x_norm, sizes, aux_out, accumulate=False)
                                aux_out.record_stream(main_s)

                            x_shd = x_sp.view(s_rows, moe_mod.num_heads, d_head)

                            def _enq_moe_in(idx: int, drop_x: bool = False) -> None:
                                nonlocal x_sp, x_shd
                                sb = s_in_pool[idx & 1]
                                sm80_ext.moe_extract_head_s2h_cpp(x_shd, sb, idx)
                                if drop_x:
                                    x_sp = None
                                    x_shd = None
                                rb = r_in_pool[idx % 3]
                                if not self._a2a_async(rb, sb, idx, order="moe"):
                                    raise RuntimeError(
                                        f"Dual-Island async A2A unavailable (MoE S2H slot {idx})"
                                    )

                            _enq_moe_in(0)
                            _enq_moe_in(1)

                        pack, release_after = self._acquire_moe_gpu_pack(layer_idx)
                        out_shd: Optional[Tensor] = None
                        out_012: Optional[Tensor] = (
                            torch.empty((s_rows, 12, d_head), dtype=torch.bfloat16, device=self.device)
                            if merge_k_pair is not None
                            else None
                        )
                        try:
                            for h in range(4):
                                sm80_ext.dual_island_all_to_all_wait(h, self.device)
                                if h + 2 < 4:
                                    _enq_moe_in(h + 2, drop_x=(h + 2 == 3))
                                if h >= 2:
                                    # Drain H2S from head h-2 (already finished during head h-1) before reusing s_out/r_out[h&1].
                                    sm80_ext.dual_island_all_to_all_wait(4 + (h - 2), self.device)
                                    if merge_k_pair is not None:
                                        sm80_ext.moe_insert_head_h2s_cpp(
                                            r_out_pool[(h - 2) & 1], out_012, h - 2
                                        )
                                    else:
                                        if out_shd is None:
                                            out_shd = torch.empty(
                                                (s_rows, moe_mod.num_heads, d_head),
                                                dtype=torch.bfloat16,
                                                device=self.device,
                                            )
                                        sm80_ext.moe_insert_head_h2s_cpp(r_out_pool[(h - 2) & 1], out_shd, h - 2)
                                s_out = s_out_pool[h & 1]
                                self._run_moe_single_head(
                                    layer_idx,
                                    h,
                                    r_in_pool[h % 3].view(4 * s_rows, d_head),
                                    pack,
                                    s_out.view(4 * s_rows, d_head),
                                )
                                r_out = r_out_pool[h & 1]
                                if not self._a2a_async(
                                    r_out, s_out, 4 + h, is_h2s=True, order="moe"
                                ):
                                    raise RuntimeError("Dual-Island async A2A unavailable (MoE H2S)")
                            if merge_k_pair is None:
                                if out_shd is None:
                                    out_shd = torch.empty(
                                        (s_rows, moe_mod.num_heads, d_head),
                                        dtype=torch.bfloat16,
                                        device=self.device,
                                    )
                                for h in (2, 3):
                                    sm80_ext.dual_island_all_to_all_wait(4 + h, self.device)
                                    sm80_ext.moe_insert_head_h2s_cpp(r_out_pool[h & 1], out_shd, h)
                        finally:
                            self._release_moe_gpu_pack(layer_idx, release_after)
                            if release_after:
                                del pack
                        if split_pair is not None:
                            del x_rest
                        else:
                            del x_sp, x_shd
                        if merge_k_pair is not None:
                            # Head 3 H2S (slot 7) is in flight; insert Head 2 and launch the
                            # 6144-col merge projection immediately so it overlaps that final DMA.
                            sm80_ext.dual_island_all_to_all_wait(6, self.device)
                            sm80_ext.moe_insert_head_h2s_cpp(r_out_pool[0], out_012, 2)
                            main_s.wait_stream(aux_s)
                            routed = merge_k_pair[0](out_012.view(s_rows, -1))
                            del out_012
                            sm80_ext.dual_island_all_to_all_wait(7, self.device)
                            out_3 = torch.empty(
                                (s_rows, 4, d_head), dtype=torch.bfloat16, device=self.device
                            )
                            sm80_ext.moe_insert_head_h2s_cpp(r_out_pool[1], out_3, 0)
                            merge_k_pair[1](out_3.view(s_rows, -1), accum_out=routed)
                            del out_3
                            routed.add_(aux_out)
                            del aux_out
                            return routed
                        # aux_s runs shared/modality FFN (may call w4a16_linear_bf16_cpp);
                        # wait BEFORE merge_linear so main_s never races on its cuBLAS/scratch state.
                        main_s.wait_stream(aux_s)
                        routed = mlp_mod.merge_linear(out_shd.view(s_rows, -1))
                        del out_shd
                        routed.add_(aux_out)
                        del aux_out
                        return routed

                    # Non-pipelined v0.1 path (bugfix: aux_s.wait_stream(main_s) happens AFTER split_linear)
                    x_sp = mlp_mod.split_linear(x_norm)
                    s_rows = x_sp.shape[0]
                    aux_s.wait_stream(main_s)
                    heads = x_sp.view(s_rows, moe_mod.num_heads, d_head)
                    if moe_mod.padded_heads > moe_mod.num_heads:
                        heads = torch.cat(
                            [heads, heads.new_zeros(s_rows, moe_mod.padded_heads - moe_mod.num_heads, d_head)],
                            dim=1,
                        )
                    # Non-pipelined MoE A2A operates on modality-order tensors
                    # ([0,v_len)=video, [v_len,s_rows)=audio/text), so mixed-precision
                    # spans must use the MoE video span, never the sequence-order attn span.
                    prev_ord = self._parallel_a2a_order
                    self._parallel_a2a_order = "moe"
                    try:
                        heads = parallel.seq_to_head(heads)
                        del x_sp

                        x_norm.record_stream(aux_s)
                        with torch.cuda.stream(aux_s):
                            aux_out = torch.empty_like(x_norm)
                            _run_shared_mod_ffn(x_norm, sizes, aux_out, accumulate=False)
                            aux_out.record_stream(main_s)

                        out_e = moe_mod._experts(heads, *moe_mod._route(heads))
                        del heads
                        out_e = parallel.head_to_seq(out_e)
                    finally:
                        self._parallel_a2a_order = prev_ord
                    main_s.wait_stream(aux_s)
                    routed = mlp_mod.merge_linear(out_e[:, : moe_mod.num_heads].reshape(s_rows, -1))
                    del out_e

                    routed.add_(aux_out)
                    del aux_out
                    return routed

                routed = mlp_mod.merge_linear(mlp_mod.moe_mlp(mlp_mod.split_linear(x_norm)))
                _run_shared_mod_ffn(x_norm, sizes, routed, accumulate=True)
                return routed

            mlp_mod.forward = _chunked_moe_mlp
            self._patched_modules.append((mlp_mod, "forward"))
        elif hasattr(layer.mlp, "gate_up_proj") and hasattr(layer.mlp, "down_proj"):
            mlp_mod = layer.mlp

            def _chunked_dense_mlp(x: Tensor, ctx) -> Tensor:
                sizes = list(ctx.sizes)
                num_mod = len(sizes)
                x_norm = mlp_mod.pre_norm(x, sizes)
                out = torch.empty_like(x_norm)
                offset = 0
                for j, sz in enumerate(sizes):
                    if sz <= 0:
                        continue
                    for c0 in range(0, sz, tchunk):
                        c1 = min(c0 + tchunk, sz)
                        n = c1 - c0
                        sub_sizes = [n if k == j else 0 for k in range(num_mod)]
                        gu = mlp_mod.gate_up_proj(x_norm[offset + c0 : offset + c1], sub_sizes)
                        h = w4a8_ops._swiglu7_fast(gu).to(x_norm.dtype)
                        del gu
                        out[offset + c0 : offset + c1] = mlp_mod.down_proj(h, sub_sizes)
                        del h
                    offset += sz
                return out

            mlp_mod.forward = _chunked_dense_mlp
            self._patched_modules.append((mlp_mod, "forward"))

    def _run_moe_single_head(
        self,
        layer_idx: int,
        h: int,
        x_h_sd: Tensor,
        pack: dict,
        out_h_bf16: Tensor,
        pre_routed: Optional[tuple[Tensor, Tensor]] = None,
    ) -> None:
        """Route + expert compute + scatter for ONE local MoE head (4-head pipeline & INT8 path)."""
        moe = self.model.block.layers[layer_idx].mlp.moe_mlp
        x_sd = x_h_sd if x_h_sd.is_contiguous() else x_h_sd.contiguous()
        s_len, d_head = int(x_sd.shape[0]), int(x_sd.shape[1])
        e_num = int(moe.num_experts)
        d_exp = int(moe.d_expert)
        dev = self.device
        epb = self.experts_per_batch
        hot_limit = self._moe_hot_limit
        self._ensure_pipeline_moe_scratch(s_len, d_head, d_exp, epb, hot_limit)

        if pre_routed is not None:
            probs = pre_routed[0].float().contiguous()
            ids = pre_routed[1].long().contiguous()
        else:
            route_w = getattr(moe, "_sm80_route_w", None)
            if route_w is None:
                raise RuntimeError("MoE router weights not bound for single-head pipeline")
            w_hi_all, w_mid_all, w_lo_all, bias_all, r_scale = route_w
            logits_buf = self._moe_route_logits_scratch[: s_len * e_num].view(s_len, e_num)
            probs, ids = sm80_ext.moe_route_exact_1head_cpp(
                x_sd,
                w_hi_all[h],
                w_mid_all[h],
                w_lo_all[h],
                bias_all[h],
                r_scale,
                logits_buf,
                self._moe_probs_buf[: s_len * 8].view(s_len, 8),
                self._moe_ids_buf[: s_len * 8].view(s_len, 8),
            )
        sorted_toks = self._moe_sorted_toks[: s_len * 8]
        sorted_wts = self._moe_sorted_wts[: s_len * 8]
        sm80_ext.moe_count_and_perm_e256_cpp(
            ids,
            probs,
            self._moe_counts_gpu,
            self._moe_offsets_gpu,
            sorted_toks,
            sorted_wts,
        )
        # Opt-in v3 GPU plan slices by slice_cap=hot_limit and covers at most 50% of routed
        # tokens per expert group; gate it off on long sequences / large epb where that bound
        # cannot hold, falling back to exact host slicing (never silently drop routed tokens).
        v3_gpu_plan = bool(
            self.moe_int8
            and self._use_sm80_cpp
            and self._use_moe_v3
            and self._use_moe_v3_gpu_plan
            and s_len * min(8, epb) <= 4 * hot_limit
        )
        if not v3_gpu_plan:
            # Overlap async D2H copy of counts with out_h_f32.zero_() + FWHT-256!
            self._moe_counts_pin.copy_(
                self._moe_counts_gpu, non_blocking=(self._ev_counts is not None)
            )
            if self._ev_counts is not None:
                self._ev_counts.record(torch.cuda.current_stream(dev))

        out_h_f32 = self._moe_out_h_f32[: s_len * d_head].view(s_len, d_head)
        out_h_f32.zero_()

        gu_q, gu_sr, gu_sc, gu_cb = pack["gu_q"], pack["gu_sr"], pack["gu_sc"], pack["gu_cb"]
        dn_q, dn_sr, dn_sc, dn_cb = pack["dn_q"], pack["dn_sr"], pack["dn_sc"], pack["dn_cb"]
        base = h * e_num

        if self.moe_int8 and self._use_sm80_cpp:
            head_x_i8 = self._moe_head_x_i8_scratch[: s_len * d_head].view(s_len, d_head)
            head_x_sc = self._moe_head_x_sc_scratch[:s_len]
            sm80_ext.fwht256_to_i8_blk256_cpp(x_sd, out_i8=head_x_i8, out_scales=head_x_sc)
            if self._use_moe_v3:
                if v3_gpu_plan:
                    # v0.4 Track D1: ZERO host sync — counts stay on GPU, GPU builds BM=64 plan per slice.
                    # n_slices guarantees even 50% of ALL routed tokens landing in one epb group is covered.
                    slice_cap = hot_limit
                    total_routed = s_len * 8
                    n_slices = max(
                        2,
                        min(4, ((total_routed // 2) + slice_cap - 1) // slice_cap),
                    )
                    for lo in range(0, e_num, epb):
                        hi = min(lo + epb, e_num)
                        w_gu_i8: Optional[Tensor] = None
                        w_dn_i8: Optional[Tensor] = None
                        max_batch_tiles = (slice_cap + 63) // 64 + (hi - lo)
                        tile_tbl_buf = self._moe_plan_tiles[:max_batch_tiles]
                        for slice_idx in range(n_slices):
                            slice_off = slice_idx * slice_cap
                            e_ids, tile_table, num_tiles_gpu, slice_meta = (
                                sm80_ext.moe_build_batch_plan_gpu_v2_cpp(
                                    self._moe_counts_gpu,
                                    base,
                                    lo,
                                    hi,
                                    64,
                                    slice_off,
                                    slice_cap,
                                    self._moe_plan_eids,
                                    tile_tbl_buf,
                                    self._moe_plan_ntiles,
                                    self._moe_plan_meta,
                                )
                            )
                            if slice_idx == 0:
                                w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                    gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                                )
                            h_i8, h_sc_grp = sm80_ext.moe_gate_up_swiglu_fwht_i8_v3_cpp(
                                head_x_i8,
                                head_x_sc,
                                w_gu_i8,
                                gu_sc,
                                e_ids,
                                tile_table,
                                out_h_i8=self._moe_h_i8_scratch,
                                out_h_scales_grp256=self._moe_h_sc_grp256_scratch,
                                tok_idx=sorted_toks,
                                tok_off_gpu=slice_meta,
                                num_tiles_gpu=num_tiles_gpu,
                                max_rows=slice_cap,
                            )
                            if slice_idx == 0:
                                w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                    dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                                )
                            sm80_ext.moe_down_scatter_i8_v3_cpp(
                                h_i8,
                                h_sc_grp,
                                w_dn_i8,
                                dn_sc,
                                e_ids,
                                tile_table,
                                out_buf=out_h_f32,
                                tok_idx=sorted_toks,
                                wts=sorted_wts,
                                tok_off_gpu=slice_meta,
                                num_tiles_gpu=num_tiles_gpu,
                                mode_tile=self._moe_v3_down_tile,
                            )
                else:
                    # v0.4 Track D1 host-driven exact slicing (MAGI2_MOE_V3_GPU_PLAN=0).
                    if self._ev_counts is not None:
                        self._ev_counts.synchronize()
                    counts_list = self._moe_counts_pin.tolist()
                    tok_offset = 0
                    for lo in range(0, e_num, epb):
                        hi = min(lo + epb, e_num)
                        c_slice = counts_list[lo:hi]
                        n_tok = sum(c_slice)
                        if n_tok == 0:
                            continue
                        sub_toks = sorted_toks[tok_offset : tok_offset + n_tok]
                        sub_wts = sorted_wts[tok_offset : tok_offset + n_tok]
                        tok_offset += n_tok
                        e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                        w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                            gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                        )
                        w_dn_i8: Optional[Tensor] = None
                        for s_off in range(0, n_tok, hot_limit):
                            s_end = min(s_off + hot_limit, n_tok)
                            sl_toks = sub_toks[s_off:s_end]
                            sl_wts = sub_wts[s_off:s_end]
                            if s_off == 0 and s_end == n_tok:
                                s_counts = batch_counts
                            else:
                                s_counts = []
                                cursor = 0
                                for n in batch_counts:
                                    s_counts.append(
                                        max(0, min(cursor + n, s_end) - max(cursor, s_off))
                                    )
                                    cursor += n
                            tile_table = build_tile_table_bm64_fast(s_counts, dev, bm=64)
                            if int(tile_table.shape[0]) == 0:
                                continue
                            n_slice = s_end - s_off
                            h_i8, h_sc_grp = sm80_ext.moe_gate_up_swiglu_fwht_i8_v3_cpp(
                                head_x_i8,
                                head_x_sc,
                                w_gu_i8,
                                gu_sc,
                                e_ids,
                                tile_table,
                                out_h_i8=self._moe_h_i8_scratch,
                                out_h_scales_grp256=self._moe_h_sc_grp256_scratch,
                                tok_idx=sl_toks,
                                max_rows=n_slice,
                            )
                            if w_dn_i8 is None:
                                w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                    dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                                )
                            sm80_ext.moe_down_scatter_i8_v3_cpp(
                                h_i8,
                                h_sc_grp,
                                w_dn_i8,
                                dn_sc,
                                e_ids,
                                tile_table,
                                out_buf=out_h_f32,
                                tok_idx=sl_toks,
                                wts=sl_wts,
                                mode_tile=self._moe_v3_down_tile,
                            )
            else:
                if self._ev_counts is not None:
                    self._ev_counts.synchronize()
                counts_list = self._moe_counts_pin.tolist()
                active_batches: list[tuple[int, int, list[int], int, int]] = []
                tok_offset = 0
                for lo in range(0, e_num, epb):
                    hi = min(lo + epb, e_num)
                    c_slice = counts_list[lo:hi]
                    n_tok = sum(c_slice)
                    if n_tok > 0:
                        active_batches.append((lo, hi, c_slice, n_tok, tok_offset))
                        tok_offset += n_tok
                prefetched_gu: Optional[tuple[int, Tensor, list[int], Tensor]] = None
                main_s_head = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
                try:
                  for bi, (lo, hi, c_slice, n_tok, b_tok_off) in enumerate(active_batches):
                    sub_toks = sorted_toks[b_tok_off : b_tok_off + n_tok]
                    sub_wts = sorted_wts[b_tok_off : b_tok_off + n_tok]
                    use_w4_fused = self._use_moe_w4_fused
                    if use_w4_fused:
                        # v0.6 Track F3: fused on-the-fly W4A8->INT8 MoE (0 unpack_w4a8_to_i8 calls!)
                        e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                        if n_tok <= hot_limit:
                            tile_table = build_tile_table_bm64_fast(batch_counts, dev, bm=128)
                            if int(tile_table.shape[0]) == 0:
                                continue
                            h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_w4_sim64_cpp(
                                head_x_i8,
                                head_x_sc,
                                gu_q,
                                gu_sr,
                                gu_sc,
                                gu_cb,
                                e_ids,
                                tile_table,
                                tok_idx=sub_toks,
                                tmp_h_bf16=self._moe_hrot_scratch,
                                out_h_i8=self._moe_h_i8_scratch,
                                out_h_scales=self._moe_h_sc_scratch,
                            )
                            sm80_ext.moe_down_scatter_w4_64x256_pertok_cpp(
                                h_i8,
                                h_sc,
                                dn_q,
                                dn_sr,
                                dn_sc,
                                dn_cb,
                                e_ids,
                                tile_table,
                                out_buf=out_h_f32,
                                tok_idx=sub_toks,
                                wts=sub_wts,
                            )
                        else:
                            for s_off in range(0, n_tok, hot_limit):
                                s_end = min(s_off + hot_limit, n_tok)
                                sl_toks = sub_toks[s_off:s_end]
                                sl_wts = sub_wts[s_off:s_end]
                                if s_off == 0 and s_end == n_tok:
                                    s_counts = batch_counts
                                else:
                                    s_counts = []
                                    cursor = 0
                                    for n in batch_counts:
                                        s_counts.append(
                                            max(0, min(cursor + n, s_end) - max(cursor, s_off))
                                        )
                                        cursor += n
                                tile_table = build_tile_table_bm64_fast(s_counts, dev, bm=128)
                                if int(tile_table.shape[0]) == 0:
                                    continue
                                h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_w4_sim64_cpp(
                                    head_x_i8,
                                    head_x_sc,
                                    gu_q,
                                    gu_sr,
                                    gu_sc,
                                    gu_cb,
                                    e_ids,
                                    tile_table,
                                    tok_idx=sl_toks,
                                    tmp_h_bf16=self._moe_hrot_scratch,
                                    out_h_i8=self._moe_h_i8_scratch,
                                    out_h_scales=self._moe_h_sc_scratch,
                                )
                                sm80_ext.moe_down_scatter_w4_64x256_pertok_cpp(
                                    h_i8,
                                    h_sc,
                                    dn_q,
                                    dn_sr,
                                    dn_sc,
                                    dn_cb,
                                    e_ids,
                                    tile_table,
                                    out_buf=out_h_f32,
                                    tok_idx=sl_toks,
                                    wts=sl_wts,
                                )
                    elif self._use_moe_v2:
                        # v0.3 Track C2: exact BM=128 tile table (0 GPU plan launch overhead, 0 dummy CTAs)
                        # + L2-friendly sequential unpack when n_tok <= hot_limit.
                        e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                        if n_tok <= hot_limit:
                            tile_table = build_tile_table_bm64_fast(batch_counts, dev, bm=128)
                            if int(tile_table.shape[0]) == 0:
                                continue
                            w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                            )
                            x_i8, x_sc = sm80_ext.gather_rows_i8_blk256_cpp(
                                head_x_i8,
                                head_x_sc,
                                sub_toks,
                                dst_i8=self._moe_x_i8_scratch,
                                dst_scales=self._moe_x_sc_scratch,
                            )
                            h_i8, h_sc_grp = sm80_ext.moe_gate_up_swiglu_fwht_i8_v2_cpp(
                                x_i8,
                                x_sc,
                                w_gu_i8,
                                gu_sc,
                                e_ids,
                                tile_table,
                                out_h_i8=self._moe_h_i8_scratch,
                                out_h_scales_grp256=self._moe_h_sc_grp256_scratch,
                            )
                            w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_w_i8_scratch
                            )
                            dn_out = sm80_ext.moe_down_i8_grp256_cpp(
                                h_i8,
                                h_sc_grp,
                                w_dn_i8,
                                dn_sc,
                                e_ids,
                                tile_table,
                                out_bf16=self._moe_x_scratch,
                            )
                            sm80_ext.weighted_scatter_add_i32_cpp(dn_out, sub_toks, sub_wts, out_h_f32)
                        else:
                            # Large-token slicing: both unpacked weight matrices stay resident.
                            w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                            )
                            need_wdn = max(epb, int(e_ids.numel())) * d_head * d_exp
                            if (
                                self._moe_wdn_i8_scratch is None
                                or self._moe_wdn_i8_scratch.numel() < need_wdn
                            ):
                                self._moe_wdn_i8_scratch = torch.empty(
                                    (need_wdn,), dtype=torch.int8, device=dev
                                )
                            w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                            )
                            for s_off in range(0, n_tok, hot_limit):
                                s_end = min(s_off + hot_limit, n_tok)
                                s_counts = []
                                cursor = 0
                                for n in batch_counts:
                                    s_counts.append(max(0, min(cursor + n, s_end) - max(cursor, s_off)))
                                    cursor += n
                                tile_table = build_tile_table_bm64_fast(s_counts, dev, bm=128)
                                if int(tile_table.shape[0]) == 0:
                                    continue
                                sl_toks = sub_toks[s_off:s_end]
                                sl_wts = sub_wts[s_off:s_end]
                                x_i8, x_sc = sm80_ext.gather_rows_i8_blk256_cpp(
                                    head_x_i8,
                                    head_x_sc,
                                    sl_toks,
                                    dst_i8=self._moe_x_i8_scratch,
                                    dst_scales=self._moe_x_sc_scratch,
                                )
                                h_i8, h_sc_grp = sm80_ext.moe_gate_up_swiglu_fwht_i8_v2_cpp(
                                    x_i8,
                                    x_sc,
                                    w_gu_i8,
                                    gu_sc,
                                    e_ids,
                                    tile_table,
                                    out_h_i8=self._moe_h_i8_scratch,
                                    out_h_scales_grp256=self._moe_h_sc_grp256_scratch,
                                )
                                dn_out = sm80_ext.moe_down_i8_grp256_cpp(
                                    h_i8,
                                    h_sc_grp,
                                    w_dn_i8,
                                    dn_sc,
                                    e_ids,
                                    tile_table,
                                    out_bf16=self._moe_x_scratch,
                                )
                                sm80_ext.weighted_scatter_add_i32_cpp(
                                    dn_out, sl_toks, sl_wts, out_h_f32
                                )
                    elif self._use_moe_v32:
                        # v0.5 Track E2: INT8-staged W_gu + SwiGLU7 -> FWHT-256 -> per-token INT8 H.
                        v32_mode = 1 if self._use_moe_gu_sim64 else 0
                        e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                        if n_tok <= hot_limit:
                            tile_table = build_tile_table_bm64_fast(batch_counts, dev, bm=128)
                            if int(tile_table.shape[0]) == 0:
                                continue
                            w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                            )
                            do_async = bool(
                                self._use_moe_async_unpack
                                and self._moe_is_resident.get(layer_idx, False)
                                and self._unpack_stream is not None
                                and self._ev_unpack_start is not None
                                and self._ev_unpack_done is not None
                            )
                            if do_async:
                                need_wdn = max(epb, int(e_ids.numel())) * d_head * d_exp
                                if (
                                    self._moe_wdn_i8_scratch is None
                                    or self._moe_wdn_i8_scratch.numel() < need_wdn
                                ):
                                    self._moe_wdn_i8_scratch = torch.empty(
                                        (need_wdn,), dtype=torch.int8, device=dev
                                    )
                                main_s = torch.cuda.current_stream(dev)
                                self._ev_unpack_start.record(main_s)
                                self._unpack_stream.wait_event(self._ev_unpack_start)
                                # e_ids lives in the 64-slot event-fenced ring (or _iota_e);
                                # record_stream keeps it alive until the unpack stream finishes.
                                e_ids.record_stream(self._unpack_stream)
                                self._moe_wdn_i8_scratch.record_stream(self._unpack_stream)
                                with torch.cuda.stream(self._unpack_stream):
                                    w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                        dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                                    )
                                    self._ev_unpack_done.record(self._unpack_stream)
                            try:
                                h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                                    head_x_i8,
                                    head_x_sc,
                                    w_gu_i8,
                                    gu_sc,
                                    e_ids,
                                    tile_table,
                                    tok_idx=sub_toks,
                                    tmp_h_i8=self._moe_tmp_h_i8_scratch,
                                    tmp_h_sc_f16=self._moe_tmp_h_sc_f16_scratch,
                                    out_h_i8=self._moe_h_i8_scratch,
                                    out_h_scales=self._moe_h_sc_scratch,
                                    mode=v32_mode,
                                )
                            finally:
                                if do_async:
                                    main_s.wait_event(self._ev_unpack_done)
                            if not do_async:
                                w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                    dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_w_i8_scratch
                                )
                            sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
                                h_i8,
                                h_sc,
                                w_dn_i8,
                                dn_sc,
                                e_ids,
                                tile_table,
                                out_buf=out_h_f32,
                                tok_idx=sub_toks,
                                wts=sub_wts,
                            )
                        else:
                            # Large-token slicing: both unpacked weight matrices stay resident.
                            w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                            )
                            need_wdn = max(epb, int(e_ids.numel())) * d_head * d_exp
                            if (
                                self._moe_wdn_i8_scratch is None
                                or self._moe_wdn_i8_scratch.numel() < need_wdn
                            ):
                                self._moe_wdn_i8_scratch = torch.empty(
                                    (need_wdn,), dtype=torch.int8, device=dev
                                )
                            w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                            )
                            for s_off in range(0, n_tok, hot_limit):
                                s_end = min(s_off + hot_limit, n_tok)
                                sl_toks = sub_toks[s_off:s_end]
                                sl_wts = sub_wts[s_off:s_end]
                                if s_off == 0 and s_end == n_tok:
                                    s_counts = batch_counts
                                else:
                                    s_counts = []
                                    cursor = 0
                                    for n in batch_counts:
                                        s_counts.append(max(0, min(cursor + n, s_end) - max(cursor, s_off)))
                                        cursor += n
                                tile_table = build_tile_table_bm64_fast(s_counts, dev, bm=128)
                                if int(tile_table.shape[0]) == 0:
                                    continue
                                h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                                    head_x_i8,
                                    head_x_sc,
                                    w_gu_i8,
                                    gu_sc,
                                    e_ids,
                                    tile_table,
                                    tok_idx=sl_toks,
                                    tmp_h_i8=self._moe_tmp_h_i8_scratch,
                                    tmp_h_sc_f16=self._moe_tmp_h_sc_f16_scratch,
                                    out_h_i8=self._moe_h_i8_scratch,
                                    out_h_scales=self._moe_h_sc_scratch,
                                    mode=v32_mode,
                                )
                                sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
                                    h_i8,
                                    h_sc,
                                    w_dn_i8,
                                    dn_sc,
                                    e_ids,
                                    tile_table,
                                    out_buf=out_h_f32,
                                    tok_idx=sl_toks,
                                    wts=sl_wts,
                                )
                    elif self._use_moe_v31:
                        # v0.4.0 Track D1-v3.1 + v0.5 sim64_bf16 + v0.6 Ping-Pong Async W_gu/W_dn Unpack:
                        # Overlaps W_dn[bi] unpack with W_gu[bi] compute AND W_gu[bi+1] unpack with W_dn[bi] compute!
                        do_async = bool(
                            self._use_moe_async_unpack
                            and self._moe_is_resident.get(layer_idx, False)
                            and self._unpack_stream is not None
                            and self._ev_unpack_start is not None
                            and self._ev_unpack_done is not None
                            and self._ev_gu_free is not None
                            and self._ev_gu_done is not None
                            and main_s_head is not None
                        )
                        if n_tok <= hot_limit:
                            if prefetched_gu is not None and prefetched_gu[0] == bi:
                                _, e_ids, batch_counts, w_gu_i8 = prefetched_gu
                                prefetched_gu = None
                                main_s_head.wait_event(self._ev_gu_done)
                            else:
                                if prefetched_gu is not None and main_s_head is not None:
                                    main_s_head.wait_event(self._ev_gu_done)
                                    prefetched_gu = None
                                e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                                w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                    gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                                )
                            tile_table = build_tile_table_bm64_fast(batch_counts, dev, bm=128)
                            if int(tile_table.shape[0]) == 0:
                                continue
                            if do_async:
                                need_wdn = max(epb, int(e_ids.numel())) * d_head * d_exp
                                if (
                                    self._moe_wdn_i8_scratch is None
                                    or self._moe_wdn_i8_scratch.numel() < need_wdn
                                ):
                                    self._moe_wdn_i8_scratch = torch.empty(
                                        (need_wdn,), dtype=torch.int8, device=dev
                                    )
                                self._ev_unpack_start.record(main_s_head)
                                self._unpack_stream.wait_event(self._ev_unpack_start)
                                e_ids.record_stream(self._unpack_stream)
                                self._moe_wdn_i8_scratch.record_stream(self._unpack_stream)
                                with torch.cuda.stream(self._unpack_stream):
                                    w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                        dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                                    )
                                    self._ev_unpack_done.record(self._unpack_stream)
                            try:
                                if self._use_moe_gu_sim64:
                                    h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                                        head_x_i8,
                                        head_x_sc,
                                        w_gu_i8,
                                        gu_sc,
                                        e_ids,
                                        tile_table,
                                        tok_idx=sub_toks,
                                        tmp_h_bf16=self._moe_hrot_scratch,
                                        out_h_i8=self._moe_h_i8_scratch,
                                        out_h_scales=self._moe_h_sc_scratch,
                                        mode=2,
                                    )
                                else:
                                    h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v31_cpp(
                                        head_x_i8,
                                        head_x_sc,
                                        w_gu_i8,
                                        gu_sc,
                                        e_ids,
                                        tile_table,
                                        tok_idx=sub_toks,
                                        tmp_h_bf16=self._moe_hrot_scratch,
                                        out_h_i8=self._moe_h_i8_scratch,
                                        out_h_scales=self._moe_h_sc_scratch,
                                    )
                            finally:
                                if do_async:
                                    main_s_head.wait_event(self._ev_unpack_done)
                            if not do_async:
                                w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                    dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_w_i8_scratch
                                )
                            elif (bi + 1) < len(active_batches):
                                n_lo, n_hi, n_cslice, n_ntok, _ = active_batches[bi + 1]
                                if n_ntok <= hot_limit:
                                    n_eids, n_bcounts = self._select_batch_eids(
                                        base, n_lo, n_hi, n_cslice
                                    )
                                    # Record AFTER W_gu[bi] AND n_eids ring H2D copy on main_s_head.
                                    self._ev_gu_free.record(main_s_head)
                                    self._unpack_stream.wait_event(self._ev_gu_free)
                                    n_eids.record_stream(self._unpack_stream)
                                    self._moe_w_i8_scratch.record_stream(self._unpack_stream)
                                    with torch.cuda.stream(self._unpack_stream):
                                        w_gu_next = sm80_ext.unpack_w4a8_to_i8_cpp(
                                            gu_q, gu_sr, gu_cb, n_eids, out_buf=self._moe_w_i8_scratch
                                        )
                                        self._ev_gu_done.record(self._unpack_stream)
                                    prefetched_gu = (bi + 1, n_eids, n_bcounts, w_gu_next)
                            sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
                                h_i8,
                                h_sc,
                                w_dn_i8,
                                dn_sc,
                                e_ids,
                                tile_table,
                                out_buf=out_h_f32,
                                tok_idx=sub_toks,
                                wts=sub_wts,
                            )
                        else:
                            if prefetched_gu is not None and main_s_head is not None:
                                main_s_head.wait_event(self._ev_gu_done)
                                prefetched_gu = None
                            e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                            # Large-token slicing: both unpacked weight matrices stay resident.
                            w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                            )
                            need_wdn = max(epb, int(e_ids.numel())) * d_head * d_exp
                            if (
                                self._moe_wdn_i8_scratch is None
                                or self._moe_wdn_i8_scratch.numel() < need_wdn
                            ):
                                self._moe_wdn_i8_scratch = torch.empty(
                                    (need_wdn,), dtype=torch.int8, device=dev
                                )
                            w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                                dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                            )
                            for s_off in range(0, n_tok, hot_limit):
                                s_end = min(s_off + hot_limit, n_tok)
                                sl_toks = sub_toks[s_off:s_end]
                                sl_wts = sub_wts[s_off:s_end]
                                if s_off == 0 and s_end == n_tok:
                                    s_counts = batch_counts
                                else:
                                    s_counts = []
                                    cursor = 0
                                    for n in batch_counts:
                                        s_counts.append(max(0, min(cursor + n, s_end) - max(cursor, s_off)))
                                        cursor += n
                                tile_table = build_tile_table_bm64_fast(s_counts, dev, bm=128)
                                if int(tile_table.shape[0]) == 0:
                                    continue
                                if self._use_moe_gu_sim64:
                                    h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                                        head_x_i8,
                                        head_x_sc,
                                        w_gu_i8,
                                        gu_sc,
                                        e_ids,
                                        tile_table,
                                        tok_idx=sl_toks,
                                        tmp_h_bf16=self._moe_hrot_scratch,
                                        out_h_i8=self._moe_h_i8_scratch,
                                        out_h_scales=self._moe_h_sc_scratch,
                                        mode=2,
                                    )
                                else:
                                    h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v31_cpp(
                                        head_x_i8,
                                        head_x_sc,
                                        w_gu_i8,
                                        gu_sc,
                                        e_ids,
                                        tile_table,
                                        tok_idx=sl_toks,
                                        tmp_h_bf16=self._moe_hrot_scratch,
                                        out_h_i8=self._moe_h_i8_scratch,
                                        out_h_scales=self._moe_h_sc_scratch,
                                    )
                                sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
                                    h_i8,
                                    h_sc,
                                    w_dn_i8,
                                    dn_sc,
                                    e_ids,
                                    tile_table,
                                    out_buf=out_h_f32,
                                    tok_idx=sl_toks,
                                    wts=sl_wts,
                                )
                    else:
                        e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                        w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                            gu_q, gu_sr, gu_cb, e_ids, out_buf=self._moe_w_i8_scratch
                        )
                        w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(
                            dn_q, dn_sr, dn_cb, e_ids, out_buf=self._moe_wdn_i8_scratch
                        )
                        for s_off in range(0, n_tok, hot_limit):
                            s_end = min(s_off + hot_limit, n_tok)
                            sl_toks = sub_toks[s_off:s_end]
                            sl_wts = sub_wts[s_off:s_end]
                            if s_off == 0 and s_end == n_tok:
                                s_counts = batch_counts
                            else:
                                s_counts = []
                                cursor = 0
                                for n in batch_counts:
                                    s_counts.append(max(0, min(cursor + n, s_end) - max(cursor, s_off)))
                                    cursor += n
                            x_i8, x_sc = sm80_ext.gather_rows_i8_blk256_cpp(
                                head_x_i8,
                                head_x_sc,
                                sl_toks,
                                dst_i8=self._moe_x_i8_scratch,
                                dst_scales=self._moe_x_sc_scratch,
                            )
                            tile_table = build_tile_table_bm64_fast(s_counts, dev, bm=128)
                            if int(tile_table.shape[0]) == 0:
                                continue
                            h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
                                x_i8,
                                x_sc,
                                w_gu_i8,
                                gu_sc,
                                e_ids,
                                tile_table,
                                out_h_i8=self._moe_h_i8_scratch,
                                out_h_scales=self._moe_h_sc_scratch,
                                tmp_h_bf16=self._moe_hrot_scratch,
                            )
                            dn_out = sm80_ext.moe_down_i8_blk256_cpp(
                                h_i8,
                                h_sc,
                                w_dn_i8,
                                dn_sc,
                                e_ids,
                                tile_table,
                                out_bf16=self._moe_x_scratch,
                            )
                            sm80_ext.weighted_scatter_add_i32_cpp(dn_out, sl_toks, sl_wts, out_h_f32)
                finally:
                    if prefetched_gu is not None and main_s_head is not None and self._ev_gu_done is not None:
                        main_s_head.wait_event(self._ev_gu_done)
                        prefetched_gu = None
        else:
            head_x_rot = sm80_ext.fwht256_cpp(x_sd, out_buf=self._moe_head_rot_scratch)
            if self._ev_counts is not None:
                self._ev_counts.synchronize()
            counts_list = self._moe_counts_pin.tolist()
            tok_offset = 0
            for lo in range(0, e_num, epb):
                hi = min(lo + epb, e_num)
                c_slice = counts_list[lo:hi]
                n_tok = sum(c_slice)
                if n_tok == 0:
                    continue
                sub_toks = sorted_toks[tok_offset : tok_offset + n_tok]
                sub_wts = sorted_wts[tok_offset : tok_offset + n_tok]
                tok_offset += n_tok
                e_ids, batch_counts = self._select_batch_eids(base, lo, hi, c_slice)
                if n_tok <= hot_limit:
                    rows_rot = sm80_ext.gather_rows_i32_cpp(
                        head_x_rot, sub_toks, out_buf=self._moe_x_scratch
                    )
                    w_gu = sm80_ext.unpack_w4a8_indexed_cpp(
                        gu_q, gu_sr, gu_sc, gu_cb, e_ids, out_buf=self._moe_w_scratch
                    )
                    gu_out = sm80_ext.moe_gemm_4stream_cpp(
                        rows_rot, w_gu, batch_counts, out_buf=self._moe_gu_out_scratch
                    )
                    h_rot = sm80_ext.swiglu7_fwht256_cpp(gu_out, out_buf=self._moe_hrot_scratch)
                    w_dn = sm80_ext.unpack_w4a8_indexed_cpp(
                        dn_q, dn_sr, dn_sc, dn_cb, e_ids, out_buf=self._moe_w_scratch
                    )
                    dn_out = sm80_ext.moe_gemm_4stream_cpp(
                        h_rot, w_dn, batch_counts, out_buf=self._moe_dn_out_scratch
                    )
                    sm80_ext.weighted_scatter_add_i32_cpp(dn_out, sub_toks, sub_wts, out_h_f32)
                else:
                    w_gu = sm80_ext.unpack_w4a8_indexed_cpp(
                        gu_q, gu_sr, gu_sc, gu_cb, e_ids, out_buf=self._moe_w_scratch
                    )
                    w_dn = sm80_ext.unpack_w4a8_indexed_cpp(
                        dn_q, dn_sr, dn_sc, dn_cb, e_ids, out_buf=self._moe_wdn_scratch
                    )
                    for s_off in range(0, n_tok, hot_limit):
                        s_end = min(s_off + hot_limit, n_tok)
                        sl_toks = sub_toks[s_off:s_end]
                        sl_wts = sub_wts[s_off:s_end]
                        s_counts = []
                        cursor = 0
                        for n in batch_counts:
                            s_counts.append(max(0, min(cursor + n, s_end) - max(cursor, s_off)))
                            cursor += n
                        rows_rot = sm80_ext.gather_rows_i32_cpp(
                            head_x_rot, sl_toks, out_buf=self._moe_x_scratch
                        )
                        gu_out = sm80_ext.moe_gemm_4stream_cpp(
                            rows_rot, w_gu, s_counts, out_buf=self._moe_gu_out_scratch
                        )
                        h_rot = sm80_ext.swiglu7_fwht256_cpp(gu_out, out_buf=self._moe_hrot_scratch)
                        dn_out = sm80_ext.moe_gemm_4stream_cpp(
                            h_rot, w_dn, s_counts, out_buf=self._moe_dn_out_scratch
                        )
                        sm80_ext.weighted_scatter_add_i32_cpp(dn_out, sl_toks, sl_wts, out_h_f32)

        out_contig = out_h_bf16 if out_h_bf16.is_contiguous() else torch.empty_like(x_sd)
        sm80_ext.f32_to_bf16_cpp(out_h_f32, out_contig)
        if out_contig is not out_h_bf16:
            out_h_bf16.copy_(out_contig)

    def _linear_g_2part(self, attn, x_n: Tensor, sizes: list[int]) -> Tensor:
        whi = getattr(attn, "_sm80_g_whi", None)
        wlo = getattr(attn, "_sm80_g_wlo", None)
        if whi is not None and wlo is not None and x_n.dtype == torch.bfloat16:
            rows = int(x_n.shape[0])
            bias = getattr(attn, "_sm80_g_bias", None)
            if whi.shape[0] == 1:
                return sm80_ext.linear_2part_bf16_cpp(x_n, whi[0], wlo[0], bias=bias)
            out = torch.empty((rows, int(whi.shape[1])), dtype=torch.float32, device=x_n.device)
            offset = 0
            for j, sz in enumerate(sizes):
                sz = int(sz)
                if sz <= 0:
                    continue
                st, en = offset, offset + sz
                b_j = None
                if bias is not None:
                    b_j = bias if bias.numel() == int(whi.shape[1]) else bias[j * int(whi.shape[1]) : (j + 1) * int(whi.shape[1])]
                sm80_ext.linear_2part_bf16_cpp(x_n[st:en], whi[j], wlo[j], bias=b_j, out_buf=out[st:en])
                offset = en
            return out
        return attn.linear_g(x_n.float(), sizes)

    def _bind_fused_attention(self, layer_idx: int) -> None:
        if not self._use_sm80_cpp:
            return
        from inference.infra import parallel
        import inference.model.magi2 as magi2_mod  # type: ignore

        layer = self.model.block.layers[layer_idx]
        attn = layer.attention
        if attn.head_dim != 128 or parallel.world_size() != 4:
            return
        if (attn.num_heads_q % 4 != 0) or (attn.num_heads_kv % 4 != 0):
            return

        hq = attn.num_heads_q // 4
        hkv = attn.num_heads_kv // 4
        rank = parallel.rank()
        sinks_local = attn.sinks.chunk(4, dim=-1)[rank].float().contiguous()
        attn_mod = self.attn_mod

        def _fused_attn_forward(x: Tensor, rope: Tensor, ctx) -> Tensor:
            rows, H, G, D = x.shape[0], attn.num_heads_q, attn.num_heads_kv, attn.head_dim
            mode = attn_mod.backend.get()
            x_n = attn.pre_norm(x, ctx.sizes)
            # Kick off 2-part BF16-TC linear_g on aux stream, overlapped with S2H + Attention!
            aux_s = self._aux_stream
            main_s = torch.cuda.current_stream(self.device) if x.is_cuda else None

            use_sage_v4 = (mode == "Sage H8") and sm80_ext.sm80_sage_v4_enabled()
            # Keep leading dense input layers (layer_idx < _moe_first, i.e., layers 0 & 1) dense:
            # protects global layout/audio alignment and eliminates block-mask jitter in First-Block Cache h2.
            sparse_on = (
                use_sage_v4
                and sm80_ext.sm80_sage_sparse_enabled()
                and (self._moe_first is None or layer_idx >= self._moe_first)
            )
            top_p = sm80_ext.sm80_sage_top_p() if sparse_on else 1.0
            loc_rad = sm80_ext.sm80_sage_local_radius()
            if sparse_on and sm80_ext.sm80_sage_step_schedule_enabled() and self._step_idx >= 4:
                top_p = min(top_p, 0.88)
                loc_rad = min(loc_rad, 8)
            if sparse_on and sm80_ext.sm80_sage_layer_schedule_enabled():
                # Keep outer layers (<8 and >=34) at full top_p/loc_rad for global motion & audio sync;
                # tighten middle semantic/texture layers (8..33) to cut active KV blocks by ~20-25%.
                if 8 <= layer_idx <= 33:
                    top_p = min(top_p, 0.86)
                    loc_rad = min(loc_rad, 12)
            prot_tail = max(1024, int(ctx.valid * 0.12)) if sparse_on else 0

            use_pipe = (
                sm80_ext.sm80_pipe_a2a_enabled()
                and self._use_dual_island_a2a
                and hq == 16
                and hkv == 2
                and mode in ("Flash H8", "Sage H8")
                and ctx.valid > 0
                and aux_s is not None
                and x.is_cuda
            )
            split_pair = getattr(attn.linear_qkv, "_fwd_split_pair", None)
            proj_k_pair = getattr(attn.linear_proj, "_fwd_split_k_pair", None)

            def _call_sage_packed(
                recv_c: Tensor,
                sinks_c: Tensor,
                out_c: Tensor,
                q_cnt: int,
                kv_cnt: int,
                ci: int,
            ) -> None:
                if sparse_on and sm80_ext.sm80_sage_mask_reuse_enabled():
                    mask_mode, mbuf = self._sage_mask_plan(
                        ctx, layer_idx, ci, q_cnt, top_p, loc_rad, prot_tail
                    )
                    if mask_mode != 0 and mbuf is not None:
                        sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
                            recv_c,
                            sinks_c,
                            out_c,
                            self._sage_ws,
                            ctx.valid,
                            q_cnt,
                            kv_cnt,
                            ext_mask_bits=mbuf,
                            mask_mode=mask_mode,
                            kv_shared_reuse=(kv_cnt == 0),
                            out_h_lo=0,
                            sparse_top_p=top_p,
                            sparse_local_radius=loc_rad,
                            sparse_protected_tail=prot_tail,
                        )
                        return
                sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
                    recv_c,
                    sinks_c,
                    out_c,
                    self._sage_ws,
                    ctx.valid,
                    q_cnt,
                    kv_cnt,
                    kv_shared_reuse=(kv_cnt == 0),
                    out_h_lo=0,
                    sparse_top_p=top_p,
                    sparse_local_radius=loc_rad,
                    sparse_protected_tail=prot_tail,
                )

            if (
                use_pipe
                and use_sage_v4
                and sm80_ext.sm80_attn_4chunk_enabled()
                and split_pair is not None
            ):
                # v0.4 Track D3: split W_qkv part0 (Q chunk0 + K0 + V0, 3072 rows) -> enqueue
                # Chunk 0 S2H DMA immediately, then compute part1 (7168 rows) while Chunk 0
                # crosses PCIe, hiding the W_qkv startup bubble with zero extra VRAM.
                rope_f = rope.float().contiguous()
                qw = attn.q_norm.weight.contiguous()
                kw = attn.k_norm.weight.contiguous()
                chunks = ((0, 4, 0, 1), (4, 4, 0, 0), (8, 4, 1, 1), (12, 4, 0, 0))
                rest_chunks = {2: (4, 4, 0, 1), 3: (8, 4, 0, 0)}
                qkv6_elems = 4 * rows * 6 * D
                o4_elems = 4 * rows * 4 * D
                pool = self._ensure_a2a_pool(5 * qkv6_elems + 4 * o4_elems)
                s_qkv_pool = [
                    pool[i * qkv6_elems : (i + 1) * qkv6_elems].view(4, rows, 6, D)
                    for i in range(2)
                ]
                r_qkv_pool = [
                    pool[(2 + i) * qkv6_elems : (3 + i) * qkv6_elems].view(4, rows, 6, D)
                    for i in range(3)
                ]
                o_base = 5 * qkv6_elems
                s_o_pool = [
                    pool[o_base + i * o4_elems : o_base + (i + 1) * o4_elems].view(4, rows, 4, D)
                    for i in range(2)
                ]
                r_o_pool = [
                    pool[o_base + (2 + i) * o4_elems : o_base + (3 + i) * o4_elems].view(4, rows, 4, D)
                    for i in range(2)
                ]

                qkv_c0 = split_pair[0](x_n, ctx.sizes)
                sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
                    qkv_c0,
                    qw,
                    kw,
                    ctx.inv_perm,
                    rope_f,
                    s_qkv_pool[0],
                    4,
                    1,
                    0,
                    4,
                    0,
                    1,
                    ctx.sizes,
                    attn.q_norm.eps,
                    attn.k_norm.eps,
                )
                if not self._a2a_async(r_qkv_pool[0], s_qkv_pool[0], 0):
                    raise RuntimeError("Dual-Island async A2A unavailable (attn S2H slot 0)")
                qkv_c0 = None

                if self._use_w4a8_cpp:
                    qkv_rest = split_pair[1](x_n, ctx.sizes, reuse_x_i8=True)
                else:
                    qkv_rest = split_pair[1](x_n, ctx.sizes)
                # Chunk 1 has q_cnt=4, kv_cnt=0 -> 4-head S2H slice (not the full 6-head slot).
                sb1 = s_qkv_pool[1].reshape(-1)[: 4 * rows * 4 * D].view(4, rows, 4, D)
                rb1 = r_qkv_pool[1].reshape(-1)[: 4 * rows * 4 * D].view(4, rows, 4, D)
                sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
                    qkv_rest,
                    qw,
                    kw,
                    ctx.inv_perm,
                    rope_f,
                    sb1,
                    12,
                    1,
                    0,
                    4,
                    0,
                    0,
                    ctx.sizes,
                    attn.q_norm.eps,
                    attn.k_norm.eps,
                )
                if not self._a2a_async(rb1, sb1, 1):
                    raise RuntimeError("Dual-Island async A2A unavailable (attn S2H slot 1)")

                # Kick off linear_g on aux_s AFTER qkv_c0/qkv_rest + Chunk 0/1 DMA enqueue so it
                # never steals SMs from critical-path W_qkv projections (overlaps with Chunk 0 wait/Sage).
                g_pre = getattr(attn, "_sm80_g_whi", None) is not None
                if g_pre and aux_s is not None and x.is_cuda:
                    x_n.record_stream(aux_s)
                    aux_s.wait_stream(main_s)
                    with torch.cuda.stream(aux_s):
                        g = self._linear_g_2part(attn, x_n, ctx.sizes)
                        g.record_stream(main_s)
                else:
                    g = self._linear_g_2part(attn, x_n, ctx.sizes)

                def _pack_enqueue(ci: int, drop_qkv: bool = False) -> None:
                    nonlocal qkv_rest
                    q_lo, q_cnt, kv_lo, kv_cnt = rest_chunks[ci]
                    sb = s_qkv_pool[ci & 1]
                    rb = r_qkv_pool[ci % 3]
                    if kv_cnt == 0:
                        sb = sb.reshape(-1)[: 4 * rows * 4 * D].view(4, rows, 4, D)
                        rb = rb.reshape(-1)[: 4 * rows * 4 * D].view(4, rows, 4, D)
                    sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
                        qkv_rest,
                        qw,
                        kw,
                        ctx.inv_perm,
                        rope_f,
                        sb,
                        12,
                        1,
                        q_lo,
                        q_cnt,
                        kv_lo,
                        kv_cnt,
                        ctx.sizes,
                        attn.q_norm.eps,
                        attn.k_norm.eps,
                    )
                    if drop_qkv:
                        qkv_rest = None
                    if not self._a2a_async(rb, sb, ci):
                        raise RuntimeError(f"Dual-Island async A2A unavailable (attn S2H slot {ci})")

                s_tot = 4 * rows
                self._ensure_sage_v4_ws(ctx.valid, 4, 1, sparse_on)
                out: Optional[Tensor] = None
                out_012: Optional[Tensor] = None
                for ci in range(4):
                    q_lo, q_cnt, kv_lo, kv_cnt = chunks[ci]
                    sm80_ext.dual_island_all_to_all_wait(ci, self.device)
                    if ci + 2 < 4:
                        _pack_enqueue(ci + 2, drop_qkv=(ci + 2 == 3))
                    if ci >= 2:
                        sm80_ext.dual_island_all_to_all_wait(4 + (ci - 2), self.device)
                        if g_pre and aux_s is not None and x.is_cuda:
                            main_s.wait_stream(aux_s)
                            g_pre = False
                        if proj_k_pair is not None:
                            if ci == 2:
                                out_012 = torch.empty(
                                    (rows, 4 * 12 * D), dtype=torch.bfloat16, device=x.device
                                )
                            sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
                                r_o_pool[(ci - 2) & 1],
                                ctx.perm,
                                g,
                                out_012,
                                gate_h_loc_tot=hq,
                                gate_h_lo=chunks[ci - 2][0],
                                out_h_loc_tot=12,
                                out_h_lo=chunks[ci - 2][0],
                            )
                        else:
                            if out is None:
                                out = torch.empty(
                                    (rows, 4 * hq * D), dtype=torch.bfloat16, device=x.device
                                )
                            sm80_ext.h2s_perm_sigmoid_gate_chunk_cpp(
                                r_o_pool[(ci - 2) & 1],
                                ctx.perm,
                                g,
                                out,
                                h_loc_tot=hq,
                                h_lo=chunks[ci - 2][0],
                            )
                    rb_full = r_qkv_pool[ci % 3]
                    if kv_cnt == 0:
                        recv_c = rb_full.reshape(-1)[: 4 * rows * 4 * D].view(4 * rows, 4, D)
                    else:
                        recv_c = rb_full.view(4 * rows, q_cnt + 2 * kv_cnt, D)
                    sinks_c = sinks_local[q_lo : q_lo + q_cnt].contiguous()
                    out_c = s_o_pool[ci & 1].view(s_tot, q_cnt, D)
                    _call_sage_packed(recv_c, sinks_c, out_c, q_cnt, kv_cnt, ci)
                    if ctx.valid < s_tot:
                        out_c[ctx.valid:].zero_()
                    if not self._a2a_async(r_o_pool[ci & 1], s_o_pool[ci & 1], 4 + ci, is_h2s=True):
                        raise RuntimeError(
                            f"Dual-Island async A2A unavailable (attn H2S slot {4 + ci})"
                        )

                if g_pre and aux_s is not None and x.is_cuda:
                    main_s.wait_stream(aux_s)
                if proj_k_pair is not None:
                    # Chunk 3 H2S (slot 7) is in flight; gate Chunk 2 and launch the 6144-col
                    # projection immediately so it overlaps 100% with that final DMA.
                    sm80_ext.dual_island_all_to_all_wait(6, self.device)
                    sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
                        r_o_pool[0],
                        ctx.perm,
                        g,
                        out_012,
                        gate_h_loc_tot=hq,
                        gate_h_lo=8,
                        out_h_loc_tot=12,
                        out_h_lo=8,
                    )
                    y = proj_k_pair[0](out_012, ctx.sizes)
                    del out_012
                    sm80_ext.dual_island_all_to_all_wait(7, self.device)
                    out_3 = torch.empty((rows, 4 * 4 * D), dtype=torch.bfloat16, device=x.device)
                    sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
                        r_o_pool[1],
                        ctx.perm,
                        g,
                        out_3,
                        gate_h_loc_tot=hq,
                        gate_h_lo=12,
                        out_h_loc_tot=4,
                        out_h_lo=0,
                    )
                    proj_k_pair[1](out_3, ctx.sizes, accum_out=y)
                    del out_3, x_n, g, rope_f
                    return y
                if out is None:
                    out = torch.empty((rows, 4 * hq * D), dtype=torch.bfloat16, device=x.device)
                for ci in (2, 3):
                    sm80_ext.dual_island_all_to_all_wait(4 + ci, self.device)
                    sm80_ext.h2s_perm_sigmoid_gate_chunk_cpp(
                        r_o_pool[ci & 1], ctx.perm, g, out, h_loc_tot=hq, h_lo=chunks[ci][0]
                    )
                del x_n, g, rope_f
                return attn.linear_proj(out, ctx.sizes)

            qkv = attn.linear_qkv(x_n, ctx.sizes)
            g_pre = getattr(attn, "_sm80_g_whi", None) is not None
            if g_pre and aux_s is not None and x.is_cuda:
                x_n.record_stream(aux_s)
                aux_s.wait_stream(main_s)
                with torch.cuda.stream(aux_s):
                    g = self._linear_g_2part(attn, x_n, ctx.sizes)
                    g.record_stream(main_s)
            else:
                g = self._linear_g_2part(attn, x_n, ctx.sizes)

            if use_pipe and use_sage_v4 and sm80_ext.sm80_attn_4chunk_enabled():
                # v0.3 Track C1/C4a: 4-chunk pipeline with direct packed-QKV SageAttention v4.
                # Zero-hazard pool: 2 s_qkv + 3 r_qkv (ci%3) + 2 s_o + 2 r_o slots.
                rope_f = rope.float().contiguous()
                qw = attn.q_norm.weight.contiguous()
                kw = attn.k_norm.weight.contiguous()
                chunks = ((0, 4, 0, 1), (4, 4, 0, 0), (8, 4, 1, 1), (12, 4, 0, 0))
                qkv6_elems = 4 * rows * 6 * D
                o4_elems = 4 * rows * 4 * D
                pool = self._ensure_a2a_pool(5 * qkv6_elems + 4 * o4_elems)
                s_qkv_pool = [
                    pool[i * qkv6_elems : (i + 1) * qkv6_elems].view(4, rows, 6, D)
                    for i in range(2)
                ]
                r_qkv_pool = [
                    pool[(2 + i) * qkv6_elems : (3 + i) * qkv6_elems].view(4, rows, 6, D)
                    for i in range(3)
                ]
                o_base = 5 * qkv6_elems
                s_o_pool = [
                    pool[o_base + i * o4_elems : o_base + (i + 1) * o4_elems].view(4, rows, 4, D)
                    for i in range(2)
                ]
                r_o_pool = [
                    pool[o_base + (2 + i) * o4_elems : o_base + (3 + i) * o4_elems].view(4, rows, 4, D)
                    for i in range(2)
                ]

                def _pack_enqueue(ci: int, drop_qkv: bool = False) -> None:
                    nonlocal qkv
                    q_lo, q_cnt, kv_lo, kv_cnt = chunks[ci]
                    sb = s_qkv_pool[ci & 1]
                    rb = r_qkv_pool[ci % 3]
                    if kv_cnt == 0:
                        sb = sb.reshape(-1)[: 4 * rows * 4 * D].view(4, rows, 4, D)
                        rb = rb.reshape(-1)[: 4 * rows * 4 * D].view(4, rows, 4, D)
                    sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
                        qkv,
                        qw,
                        kw,
                        ctx.inv_perm,
                        rope_f,
                        sb,
                        hq,
                        hkv,
                        q_lo,
                        q_cnt,
                        kv_lo,
                        kv_cnt,
                        ctx.sizes,
                        attn.q_norm.eps,
                        attn.k_norm.eps,
                    )
                    if drop_qkv:
                        qkv = None
                    if not self._a2a_async(rb, sb, ci):
                        raise RuntimeError(f"Dual-Island async A2A unavailable (attn S2H slot {ci})")

                _pack_enqueue(0)
                _pack_enqueue(1)

                s_tot = 4 * rows
                self._ensure_sage_v4_ws(ctx.valid, 4, 1, sparse_on)
                out: Optional[Tensor] = None
                out_012: Optional[Tensor] = None
                for ci in range(4):
                    q_lo, q_cnt, kv_lo, kv_cnt = chunks[ci]
                    sm80_ext.dual_island_all_to_all_wait(ci, self.device)
                    if ci + 2 < 4:
                        _pack_enqueue(ci + 2, drop_qkv=(ci + 2 == 3))
                    if ci >= 2:
                        sm80_ext.dual_island_all_to_all_wait(4 + (ci - 2), self.device)
                        if g_pre and aux_s is not None and x.is_cuda:
                            main_s.wait_stream(aux_s)
                            g_pre = False
                        if proj_k_pair is not None:
                            if ci == 2:
                                out_012 = torch.empty(
                                    (rows, 4 * 12 * D), dtype=torch.bfloat16, device=x.device
                                )
                            sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
                                r_o_pool[(ci - 2) & 1],
                                ctx.perm,
                                g,
                                out_012,
                                gate_h_loc_tot=hq,
                                gate_h_lo=chunks[ci - 2][0],
                                out_h_loc_tot=12,
                                out_h_lo=chunks[ci - 2][0],
                            )
                        else:
                            if out is None:
                                out = torch.empty(
                                    (rows, 4 * hq * D), dtype=torch.bfloat16, device=x.device
                                )
                            sm80_ext.h2s_perm_sigmoid_gate_chunk_cpp(
                                r_o_pool[(ci - 2) & 1],
                                ctx.perm,
                                g,
                                out,
                                h_loc_tot=hq,
                                h_lo=chunks[ci - 2][0],
                            )
                    rb_full = r_qkv_pool[ci % 3]
                    if kv_cnt == 0:
                        recv_c = rb_full.reshape(-1)[: 4 * rows * 4 * D].view(4 * rows, 4, D)
                    else:
                        recv_c = rb_full.view(4 * rows, q_cnt + 2 * kv_cnt, D)
                    sinks_c = sinks_local[q_lo : q_lo + q_cnt].contiguous()
                    out_c = s_o_pool[ci & 1].view(s_tot, q_cnt, D)
                    _call_sage_packed(recv_c, sinks_c, out_c, q_cnt, kv_cnt, ci)
                    if ctx.valid < s_tot:
                        out_c[ctx.valid:].zero_()
                    if not self._a2a_async(r_o_pool[ci & 1], s_o_pool[ci & 1], 4 + ci, is_h2s=True):
                        raise RuntimeError(
                            f"Dual-Island async A2A unavailable (attn H2S slot {4 + ci})"
                        )

                if g_pre and aux_s is not None and x.is_cuda:
                    main_s.wait_stream(aux_s)
                if proj_k_pair is not None:
                    sm80_ext.dual_island_all_to_all_wait(6, self.device)
                    sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
                        r_o_pool[0],
                        ctx.perm,
                        g,
                        out_012,
                        gate_h_loc_tot=hq,
                        gate_h_lo=8,
                        out_h_loc_tot=12,
                        out_h_lo=8,
                    )
                    y = proj_k_pair[0](out_012, ctx.sizes)
                    del out_012
                    sm80_ext.dual_island_all_to_all_wait(7, self.device)
                    out_3 = torch.empty((rows, 4 * 4 * D), dtype=torch.bfloat16, device=x.device)
                    sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
                        r_o_pool[1],
                        ctx.perm,
                        g,
                        out_3,
                        gate_h_loc_tot=hq,
                        gate_h_lo=12,
                        out_h_loc_tot=4,
                        out_h_lo=0,
                    )
                    proj_k_pair[1](out_3, ctx.sizes, accum_out=y)
                    del out_3, x_n, qkv, g, rope_f
                    return y
                if out is None:
                    out = torch.empty((rows, 4 * hq * D), dtype=torch.bfloat16, device=x.device)
                for ci in (2, 3):
                    sm80_ext.dual_island_all_to_all_wait(4 + ci, self.device)
                    sm80_ext.h2s_perm_sigmoid_gate_chunk_cpp(
                        r_o_pool[ci & 1], ctx.perm, g, out, h_loc_tot=hq, h_lo=chunks[ci][0]
                    )
                del x_n, qkv, g, rope_f
                return attn.linear_proj(out, ctx.sizes)

            if use_pipe:
                rope_f = rope.float().contiguous()
                qw = attn.q_norm.weight.contiguous()
                kw = attn.k_norm.weight.contiguous()
                # 2-chunk pipeline (8 Q + 1 KV heads per chunk): preserves full GQA 8:1 L2 reuse
                # in Flash H8 / Sage H8 while 100% overlapping chunk 1 S2H and chunk 0 H2S!
                # Zero-alloc reuse of _a2a_pool eliminates ~3.2 ms/layer cudaMallocAsync/allocator overhead!
                chunks = ((0, 8, 0, 1), (8, 8, 1, 1))
                qkv_elems = 4 * rows * 10 * D
                o_elems = 4 * rows * 8 * D
                pool = self._ensure_a2a_pool(4 * qkv_elems)
                s_qkv_pool = [
                    pool[0:qkv_elems].view(4, rows, 10, D),
                    pool[qkv_elems : 2 * qkv_elems].view(4, rows, 10, D),
                ]
                r_qkv_pool = [
                    pool[2 * qkv_elems : 3 * qkv_elems].view(4, rows, 10, D),
                    pool[3 * qkv_elems : 4 * qkv_elems].view(4, rows, 10, D),
                ]
                s_o_pool = [
                    pool[0:o_elems].view(4, rows, 8, D),
                    pool[qkv_elems : qkv_elems + o_elems].view(4, rows, 8, D),
                ]
                r_o_pool = [
                    pool[2 * qkv_elems : 2 * qkv_elems + o_elems].view(4, rows, 8, D),
                    pool[3 * qkv_elems : 3 * qkv_elems + o_elems].view(4, rows, 8, D),
                ]

                def _pack_enqueue(ci: int, drop_qkv: bool = False) -> None:
                    nonlocal qkv
                    q_lo, q_cnt, kv_lo, kv_cnt = chunks[ci]
                    sb = s_qkv_pool[ci]
                    sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
                        qkv,
                        qw,
                        kw,
                        ctx.inv_perm,
                        rope_f,
                        sb,
                        hq,
                        hkv,
                        q_lo,
                        q_cnt,
                        kv_lo,
                        kv_cnt,
                        ctx.sizes,
                        attn.q_norm.eps,
                        attn.k_norm.eps,
                    )
                    if drop_qkv:
                        qkv = None
                    rb = r_qkv_pool[ci]
                    if not self._a2a_async(rb, sb, ci):
                        raise RuntimeError(f"Dual-Island async A2A unavailable (attn S2H slot {ci})")

                _pack_enqueue(0)
                _pack_enqueue(1, drop_qkv=True)

                s_tot = 4 * rows
                for ci in range(2):
                    q_lo, q_cnt, kv_lo, kv_cnt = chunks[ci]
                    sm80_ext.dual_island_all_to_all_wait(ci, self.device)
                    recv_c = r_qkv_pool[ci].view(4 * rows, q_cnt + 2 * kv_cnt, D)
                    sinks_c = sinks_local[q_lo : q_lo + q_cnt].contiguous()
                    out_c = s_o_pool[ci].view(s_tot, q_cnt, D)
                    if use_sage_v4:
                        self._ensure_sage_v4_ws(ctx.valid, q_cnt, kv_cnt, sparse_on)
                        _call_sage_packed(recv_c, sinks_c, out_c, q_cnt, kv_cnt, ci)
                        if ctx.valid < s_tot:
                            out_c[ctx.valid:].zero_()
                    else:
                        q_hnd, k_hnd, v_hnd = sm80_ext.unpack_qkv_hnd_cpp(
                            recv_c, ctx.valid, q_cnt, kv_cnt, D
                        )
                        if mode == "Sage H8":
                            self._ensure_sage_ws(ctx.valid, q_cnt, kv_cnt)
                            sm80_ext.sage_attn_d128_cpp(
                                q_hnd, k_hnd, v_hnd, sinks_c, out_c, self._sage_ws, out_h_lo=0
                            )
                            if ctx.valid < s_tot:
                                out_c[ctx.valid:].zero_()
                        else:
                            self._flash_h8_hnd(
                                q_hnd, k_hnd, v_hnd, sinks_c, ctx.valid, s_tot, out_buf=out_c
                            )
                        del q_hnd, k_hnd, v_hnd
                    if not self._a2a_async(r_o_pool[ci], s_o_pool[ci], 4 + ci, is_h2s=True):
                        raise RuntimeError(
                            f"Dual-Island async A2A unavailable (attn H2S slot {4 + ci})"
                        )

                if g_pre and aux_s is not None and x.is_cuda:
                    main_s.wait_stream(aux_s)
                out = torch.empty((rows, 4 * hq * D), dtype=torch.bfloat16, device=x.device)
                for ci in range(2):
                    q_lo = chunks[ci][0]
                    sm80_ext.dual_island_all_to_all_wait(4 + ci, self.device)
                    sm80_ext.h2s_perm_sigmoid_gate_chunk_cpp(
                        r_o_pool[ci], ctx.perm, g, out, h_loc_tot=hq, h_lo=q_lo
                    )
                del x_n, qkv, g, rope_f
                return attn.linear_proj(out, ctx.sizes)

            # Non-pipelined path (supports Flash H8 / Sage H8 / Default / Sol Sparse)
            q_raw, k_raw, v_raw = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=1)
            rope_f = rope.float().contiguous()
            q = sm80_ext.qk_norm_invperm_rope_cpp(
                q_raw.reshape(rows, H, D).contiguous(),
                attn.q_norm.weight.contiguous(),
                ctx.inv_perm,
                rope_f,
                ctx.sizes,
                attn.q_norm.eps,
            )
            k = sm80_ext.qk_norm_invperm_rope_cpp(
                k_raw.reshape(rows, G, D).contiguous(),
                attn.k_norm.weight.contiguous(),
                ctx.inv_perm,
                rope_f,
                ctx.sizes,
                attn.k_norm.eps,
            )
            v_mod = v_raw.reshape(rows, G, D).contiguous()
            del qkv, q_raw, k_raw, v_raw

            # Pack Q+K+V (fusing v[inv_perm]) into ONE all_to_all!
            send_qkv = torch.empty((4, rows, hq + 2 * hkv, D), dtype=torch.bfloat16, device=x.device)
            sm80_ext.pack_qkv_s2h_cpp(q, k, v_mod, ctx.inv_perm, send_qkv)
            del q, k, v_mod
            recv_qkv = torch.empty_like(send_qkv)
            self._attn_a2a(recv_qkv, send_qkv, is_s2h=True)
            del send_qkv

            s_tot = 4 * rows
            if mode == "Sage H8" and ctx.valid > 0 and (hq % hkv == 0):
                q_hnd, k_hnd, v_hnd = sm80_ext.unpack_qkv_hnd_cpp(recv_qkv, ctx.valid, hq, hkv, D)
                del recv_qkv
                out_h = torch.empty((s_tot, hq, D), dtype=torch.bfloat16, device=x.device)
                if use_sage_v4:
                    self._ensure_sage_v4_ws(ctx.valid, hq, hkv, sparse_on)
                    sm80_ext.sage_attn_v4_d128_cpp(
                        q_hnd,
                        k_hnd,
                        v_hnd,
                        sinks_local,
                        out_h,
                        self._sage_ws,
                        out_h_lo=0,
                        sparse_top_p=top_p,
                        sparse_local_radius=loc_rad,
                        sparse_protected_tail=prot_tail,
                    )
                else:
                    self._ensure_sage_ws(ctx.valid, hq, hkv)
                    sm80_ext.sage_attn_d128_cpp(
                        q_hnd, k_hnd, v_hnd, sinks_local, out_h, self._sage_ws, out_h_lo=0
                    )
                if ctx.valid < s_tot:
                    out_h[ctx.valid:].zero_()
                del q_hnd, k_hnd, v_hnd
            elif mode == "Flash H8" and ctx.valid > 0 and (hq % hkv == 0):
                q_hnd, k_hnd, v_hnd = sm80_ext.unpack_qkv_hnd_cpp(recv_qkv, ctx.valid, hq, hkv, D)
                del recv_qkv
                out_h = self._flash_h8_hnd(q_hnd, k_hnd, v_hnd, sinks_local, ctx.valid, s_tot)
                del q_hnd, k_hnd, v_hnd
            else:
                q_shd, k_shd, v_shd = sm80_ext.unpack_qkv_shd_cpp(recv_qkv, s_tot, hq, hkv, D)
                del recv_qkv
                out_h = magi2_mod.attention_with_sinks(q_shd, k_shd, v_shd, sinks_local, ctx.valid)
                del q_shd, k_shd, v_shd

            send_o = out_h.view(4, rows, hq, D)
            recv_o = torch.empty_like(send_o)
            self._attn_a2a(recv_o, send_o, is_s2h=False)
            del out_h, send_o

            if g_pre and aux_s is not None and x.is_cuda:
                main_s.wait_stream(aux_s)
            out = sm80_ext.h2s_perm_sigmoid_gate_cpp(recv_o, ctx.perm, g.contiguous())
            del recv_o, g, x_n
            return attn.linear_proj(out, ctx.sizes)

        attn.forward = _fused_attn_forward
        self._patched_modules.append((attn, "forward"))

    def _attn_a2a(self, recv: Tensor, send: Tensor, is_s2h: bool = True) -> None:
        if not (
            self._use_dual_island_a2a
            and self._a2a_sync(recv, send, is_h2s=(not is_s2h), order="attn")
        ):
            dist.all_to_all_single(recv, send)

    def _flash_h8_hnd(
        self,
        q_hnd: Tensor,
        k_hnd: Tensor,
        v_hnd: Tensor,
        sinks_local: Tensor,
        valid: int,
        s_tot: int,
        out_buf: Optional[Tensor] = None,
    ) -> Tensor:
        hq, _, d = int(q_hnd.shape[0]), int(q_hnd.shape[1]), int(q_hnd.shape[2])
        hkv = int(k_hnd.shape[0])
        repeat = hq // hkv
        out_h = (
            out_buf
            if out_buf is not None
            else torch.empty((s_tot, hq, d), dtype=torch.bfloat16, device=q_hnd.device)
        )
        if valid < s_tot:
            out_h[valid:].zero_()
        for lo in range(0, hq, 8):
            hi = min(lo + 8, hq)
            qx = q_hnd[lo:hi].unsqueeze(0)
            if repeat == 8:
                kx = k_hnd[lo // 8 : lo // 8 + 1].expand(hi - lo, -1, -1).unsqueeze(0)
                vx = v_hnd[lo // 8 : lo // 8 + 1].expand(hi - lo, -1, -1).unsqueeze(0)
            else:
                start, stop = lo // repeat, (hi + repeat - 1) // repeat
                kx = k_hnd[start:stop].repeat_interleave(repeat, 0)[lo - start * repeat : hi - start * repeat].unsqueeze(0)
                vx = v_hnd[start:stop].repeat_interleave(repeat, 0)[lo - start * repeat : hi - start * repeat].unsqueeze(0)
            y, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(qx, kx, vx, 0.0, False, False)
            sm80_ext.flash_sink_rescale_cpp(y[0].contiguous(), lse[0].contiguous(), sinks_local[lo:hi], out_h, lo)
        return out_h

    def _bind_ep4_moe_router(self, layer_idx: int) -> None:
        if not self._use_sm80_cpp:
            return
        layer = self.model.block.layers[layer_idx]
        moe = layer.mlp.moe_mlp
        lH, E, d = moe.local_heads, moe.num_experts, moe.d_head
        if E not in (128, 256) or moe.top_k != 8 or (d % 8 != 0):
            return
        rows = slice(moe.head_start * E, (moe.head_start + lH) * E)
        gate_fp32 = moe.router.weight[rows].view(lH, E, d).float()
        w_hi, w_mid, w_lo = sm80_ext.split_fp32_to_bf16_3part(gate_fp32)
        bias_loc = moe.router.expert_bias[rows].view(lH, E).float().contiguous()
        r_scale = float(moe.route_scale)
        moe._sm80_route_w = (w_hi, w_mid, w_lo, bias_loc, r_scale)
        self._patched_modules.append((moe, "_sm80_route_w"))

        def _cpp_route(x: Tensor) -> tuple[Tensor, Tensor]:
            s_len = int(x.shape[0])
            # Alias temporary router buffers onto idle _moe_gu_out_scratch / _moe_hrot_scratch (0 extra VRAM at 720p!)
            need_x_bf16 = lH * s_len * d
            need_l_bf16 = lH * s_len * E * 2  # fp32 = 2x bf16 elements
            if self._moe_hrot_scratch is not None and self._moe_hrot_scratch.numel() >= need_x_bf16:
                x_buf = self._moe_hrot_scratch[:need_x_bf16]
            else:
                if (
                    self._moe_route_x_scratch is None
                    or self._moe_route_x_scratch.numel() < need_x_bf16
                ):
                    self._moe_route_x_scratch = torch.empty(
                        need_x_bf16, dtype=torch.bfloat16, device=self.device
                    )
                x_buf = self._moe_route_x_scratch[:need_x_bf16]
            need_l = lH * s_len * E
            if self._moe_gu_out_scratch is not None and self._moe_gu_out_scratch.numel() >= need_l_bf16:
                l_buf = self._moe_gu_out_scratch[:need_l_bf16].view(torch.float32)
            else:
                if (
                    self._moe_route_logits_scratch is None
                    or self._moe_route_logits_scratch.numel() < need_l
                ):
                    self._moe_route_logits_scratch = torch.empty(
                        need_l, dtype=torch.float32, device=self.device
                    )
                l_buf = self._moe_route_logits_scratch[:need_l]
            return sm80_ext.moe_route_exact_cpp(
                x.contiguous(), w_hi, w_mid, w_lo, bias_loc, r_scale, x_buf, l_buf
            )

        moe._route = _cpp_route
        self._patched_modules.append((moe, "_route"))

    def _bind_ep4_moe_experts(
        self,
        layer_idx: int,
        gu_gs: int,
        dn_gs: int,
        gu_rot: int,
        dn_rot: int,
    ) -> None:
        layer = self.model.block.layers[layer_idx]
        moe = layer.mlp.moe_mlp
        w4a8_ops = self.w4a8_ops
        epb = self.experts_per_batch
        hot_limit = self._moe_hot_limit
        dev = self.device
        use_cpp = self._use_sm80_cpp and gu_gs == 16 and dn_gs == 16 and dn_rot == 256

        def _ep4_experts(x: Tensor, probs: Tensor, ids: Tensor) -> Tensor:
            # x: [S_total, local_heads, d_head] (already EP-sharded by parallel.seq_to_head)
            S, lH, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            E = moe.num_experts
            d_exp = moe.d_expert
            active_heads = [h for h in range(lH) if moe.head_start + h < moe.num_heads]
            if self.moe_int8 and use_cpp and E == 256 and hasattr(moe, "_sm80_route_w"):
                # Non-pipelined fallback with Track B1 INT8 engine (still avoids 393 MiB BF16 scratch!)
                if not active_heads:
                    return torch.zeros((S, lH, d), dtype=x.dtype, device=dev)
                pack, release_after = self._acquire_moe_gpu_pack(layer_idx)
                try:
                    out_bf = torch.zeros((S, lH, d), dtype=x.dtype, device=dev)
                    for h in active_heads:
                        self._run_moe_single_head(
                            layer_idx,
                            h,
                            x[:, h].contiguous(),
                            pack,
                            out_bf[:, h],
                            pre_routed=(probs[h], ids[h]),
                        )
                    return out_bf.to(x.dtype)
                finally:
                    self._release_moe_gpu_pack(layer_idx, release_after)
                    if release_after:
                        del pack

            self._ensure_moe_scratch(min(epb, E), hot_limit, d, d_exp)
            if use_cpp and (self._moe_head_rot_scratch is None or self._moe_head_rot_scratch.numel() < S * d):
                self._moe_head_rot_scratch = torch.empty(S * d, dtype=torch.bfloat16, device=dev)

            out = torch.zeros((S, lH, d), dtype=torch.float32, device=dev)
            if not active_heads:
                return out.to(x.dtype)

            # Compute routing & expert histograms for ALL local heads in ONE GPU->CPU sync!
            orders: list[Tensor] = []
            counts_gpu = torch.empty((len(active_heads), E), dtype=torch.int32, device=dev)
            for idx_h, h in enumerate(active_heads):
                flat = ids[h].flatten()
                orders.append(torch.argsort(flat, stable=False))
                counts_gpu[idx_h] = torch.bincount(flat, minlength=E)
            counts_all_cpu: list[list[int]] = counts_gpu.cpu().tolist()

            pack, release_after = self._acquire_moe_gpu_pack(layer_idx)
            try:
                gu_q, gu_sr, gu_sc, gu_cb = pack["gu_q"], pack["gu_sr"], pack["gu_sc"], pack["gu_cb"]
                dn_q, dn_sr, dn_sc, dn_cb = pack["dn_q"], pack["dn_sr"], pack["dn_sc"], pack["dn_cb"]

                for idx_h, h in enumerate(active_heads):
                    base = h * E
                    order = orders[idx_h]
                    tokens = order // moe.top_k
                    weights = probs[h].flatten()[order]
                    counts = counts_all_cpu[idx_h]

                    # Rotate x[:, h] ONCE per head before routing (top_k=8x less Hadamard work!)
                    if use_cpp and gu_rot == 256 and (d % 256 == 0):
                        head_x_rot = sm80_ext.fwht256_cpp(x[:, h], out_buf=self._moe_head_rot_scratch)
                    else:
                        head_x_rot = (
                            w4a8_ops.rotate_groups(x[:, h], gu_rot).contiguous() if gu_rot else x[:, h].contiguous()
                        )
                    tok_offset = 0
                    out_h = out[:, h]

                    for lo in range(0, E, epb):
                        hi = min(lo + epb, E)
                        c_slice = counts[lo:hi]
                        n_tok = sum(c_slice)
                        if n_tok == 0:
                            continue
                        sub_toks = tokens[tok_offset : tok_offset + n_tok]
                        sub_wts = weights[tok_offset : tok_offset + n_tok]
                        tok_offset += n_tok

                        e_ids, active_counts = self._select_batch_eids(base, lo, hi, c_slice)

                        if n_tok <= hot_limit:
                            if use_cpp:
                                rows_rot = sm80_ext.gather_rows_cpp(head_x_rot, sub_toks, out_buf=self._moe_x_scratch)
                                w_gu = sm80_ext.unpack_w4a8_indexed_cpp(
                                    gu_q, gu_sr, gu_sc, gu_cb, e_ids, out_buf=self._moe_w_scratch
                                )
                                gu_out = sm80_ext.moe_gemm_4stream_cpp(
                                    rows_rot, w_gu, active_counts, out_buf=self._moe_gu_out_scratch
                                )
                                h_rot = sm80_ext.swiglu7_fwht256_cpp(gu_out, out_buf=self._moe_hrot_scratch)
                                w_dn = sm80_ext.unpack_w4a8_indexed_cpp(
                                    dn_q, dn_sr, dn_sc, dn_cb, e_ids, out_buf=self._moe_w_scratch
                                )
                                dn_out = sm80_ext.moe_gemm_4stream_cpp(
                                    h_rot, w_dn, active_counts, out_buf=self._moe_dn_out_scratch
                                )
                                sm80_ext.weighted_scatter_add_cpp(dn_out, sub_toks, sub_wts, out_h)
                            else:
                                tile_table, bm = build_tile_table_fast(active_counts, dev)
                                rows_rot = head_x_rot.index_select(0, sub_toks).contiguous()
                                w_gu = unpack_w4a8_indexed_triton(
                                    gu_q, gu_sr, gu_sc, gu_cb, e_ids, group_size=gu_gs, out_buf=self._moe_w_scratch
                                )
                                gu_out = grouped_mm_sm80(rows_rot, w_gu, tile_table, bm, out_buf=self._moe_gu_out_scratch)
                                del rows_rot
                                h_rot = fused_swiglu7_hadamard_triton(
                                    gu_out, rot_size=dn_rot, out_buf=self._moe_hrot_scratch
                                )
                                w_dn = unpack_w4a8_indexed_triton(
                                    dn_q, dn_sr, dn_sc, dn_cb, e_ids, group_size=dn_gs, out_buf=self._moe_w_scratch
                                )
                                dn_out = grouped_mm_sm80(h_rot, w_dn, tile_table, bm, out_buf=self._moe_dn_out_scratch)
                                weighted_scatter_add_triton(dn_out, sub_toks, sub_wts, out_h)
                        else:
                            # Large-token path (720p): reuse persistent _moe_wdn_scratch (only 64 MiB for epb=32!)
                            need_wdn = int(e_ids.numel()) * d * d_exp
                            if self._moe_wdn_scratch is None or self._moe_wdn_scratch.numel() < need_wdn:
                                self._moe_wdn_scratch = torch.empty(need_wdn, dtype=torch.bfloat16, device=dev)
                            if use_cpp:
                                w_gu = sm80_ext.unpack_w4a8_indexed_cpp(
                                    gu_q, gu_sr, gu_sc, gu_cb, e_ids, out_buf=self._moe_w_scratch
                                )
                                w_dn = sm80_ext.unpack_w4a8_indexed_cpp(
                                    dn_q, dn_sr, dn_sc, dn_cb, e_ids, out_buf=self._moe_wdn_scratch
                                )
                            else:
                                w_gu = unpack_w4a8_indexed_triton(
                                    gu_q, gu_sr, gu_sc, gu_cb, e_ids, group_size=gu_gs, out_buf=self._moe_w_scratch
                                )
                                w_dn = unpack_w4a8_indexed_triton(
                                    dn_q, dn_sr, dn_sc, dn_cb, e_ids, group_size=dn_gs, out_buf=self._moe_wdn_scratch
                                )
                            for s_off in range(0, n_tok, hot_limit):
                                s_end = min(s_off + hot_limit, n_tok)
                                s_counts: list[int] = []
                                cursor = 0
                                for n in active_counts:
                                    s_counts.append(max(0, min(cursor + n, s_end) - max(cursor, s_off)))
                                    cursor += n
                                sl_toks = sub_toks[s_off:s_end]
                                sl_wts = sub_wts[s_off:s_end]
                                if use_cpp:
                                    rows_rot = sm80_ext.gather_rows_cpp(head_x_rot, sl_toks, out_buf=self._moe_x_scratch)
                                    gu_out = sm80_ext.moe_gemm_4stream_cpp(
                                        rows_rot, w_gu, s_counts, out_buf=self._moe_gu_out_scratch
                                    )
                                    h_rot = sm80_ext.swiglu7_fwht256_cpp(gu_out, out_buf=self._moe_hrot_scratch)
                                    dn_out = sm80_ext.moe_gemm_4stream_cpp(
                                        h_rot, w_dn, s_counts, out_buf=self._moe_dn_out_scratch
                                    )
                                    sm80_ext.weighted_scatter_add_cpp(dn_out, sl_toks, sl_wts, out_h)
                                else:
                                    tile_table, bm = build_tile_table_fast(s_counts, dev)
                                    rows_rot = head_x_rot.index_select(0, sl_toks).contiguous()
                                    gu_out = grouped_mm_sm80(rows_rot, w_gu, tile_table, bm, out_buf=self._moe_gu_out_scratch)
                                    del rows_rot
                                    h_rot = fused_swiglu7_hadamard_triton(
                                        gu_out, rot_size=dn_rot, out_buf=self._moe_hrot_scratch
                                    )
                                    dn_out = grouped_mm_sm80(h_rot, w_dn, tile_table, bm, out_buf=self._moe_dn_out_scratch)
                                    weighted_scatter_add_triton(dn_out, sl_toks, sl_wts, out_h)
            finally:
                self._release_moe_gpu_pack(layer_idx, release_after)
                if release_after:
                    del pack
            return out.to(x.dtype)

        moe._experts = _ep4_experts
        self._patched_modules.append((moe, "_experts"))

    def _decide_cache_vram(self, nbytes: int, taylor_order: int) -> None:
        """4-rank MIN consensus on INT8 VRAM cache (with hybrid pinned-CPU history spill) headroom."""
        i8_cap = bool(
            sm80_ext.sm80_cache_i8_vram_enabled()
            and self._use_sm80_cpp
            and self.device.type == "cuda"
        )
        free_b, _ = torch.cuda.mem_get_info(self.device)
        cached_free = max(
            0,
            torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device),
        )
        avail = free_b + cached_free
        # Account for lazy _sage_ws (~0.6 GiB at 720p) if Step 0 is Flash H8 warmup before Sage H8 runs.
        sage_reserve = 0 if self._sage_ws is not None else (
            int(0.8 * (1024 ** 3)) if nbytes >= 500 * (1024 ** 2) else int(0.4 * (1024 ** 3))
        )
        wdn_reserve = (
            0
            if self._use_moe_w4_fused
            else (
                (self.experts_per_batch * 512 * 2048)
                if (self._use_moe_async_unpack and self._moe_wdn_i8_scratch is None)
                else 0
            )
        )
        i8_buf = nbytes // 2
        # Full 4-buf INT8 VRAM (h2 + r0 + r1 + r2) vs tight 2-buf INT8 VRAM (h2 + r0 in VRAM, r1/r2 pinned CPU).
        # Reserve 3.2 GiB for full 4-buf so 720p (~5.2 GiB free at Step 0 before peak activations) cleanly uses
        # 2-buf VRAM + pinned CPU history spill without allocator retries, while 540p keeps all 4 buffers in VRAM.
        i8_full_need = (2 if taylor_order == 0 else 4) * i8_buf + int(3.2 * (1024 ** 3)) + sage_reserve + wdn_reserve
        i8_min_need = 2 * i8_buf + int(1.8 * (1024 ** 3)) + sage_reserve + wdn_reserve
        bf16_need = 3 * nbytes + int(3.5 * (1024 ** 3)) + sage_reserve + wdn_reserve
        i8_tier = 2 if (i8_cap and avail >= i8_full_need) else (1 if (i8_cap and avail >= i8_min_need) else 0)
        ok = torch.tensor(
            [
                i8_tier,
                1 if (sm80_ext.sm80_vram_cache_enabled() and avail >= bf16_need) else 0,
            ],
            dtype=torch.int32,
            device=self.device,
        )
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        i8_min_tier, bf16_ok = ok.tolist()
        self._use_i8_vram_cache = i8_min_tier > 0
        self._i8_vram_hist_cap = 3 if i8_min_tier >= 2 else 1
        self._vram_cache_decision = bool(bf16_ok or self._use_i8_vram_cache)

    def _global_modality_rel_l1(self, cur: Tensor, prev: Tensor, ctx, chunk: int = 1024) -> tuple[float, float]:
        """Compute global (video_rel_l1, audio_rel_l1) across SP ranks."""
        sizes = getattr(ctx, "sizes", None) if ctx is not None else None
        dev = cur.device
        n_rows = int(cur.shape[0])

        if self._use_i8_vram_cache and self._h2_i8_buf is not None and self._h2_sc_buf is not None:
            # Single-pass GPU L1 check (<1 ms, zero chunked PyTorch loop).
            # mHC state tensor is 3D [T, 4, C]; flatten to [T*4, C] for per-stream INT8 scales.
            prev_i8, prev_sc = self._h2_i8_buf, self._h2_sc_buf
            cur_c = cur if cur.is_contiguous() else cur.contiguous()
            if cur_c.ndim == 3:
                mult = int(cur_c.shape[1])
                cur_2d = cur_c.view(n_rows * mult, int(cur_c.shape[2]))
            else:
                mult = 1
                cur_2d = cur_c.view(n_rows, int(cur_c.numel()) // max(n_rows, 1))
            if self._num_den_buf is None or self._num_den_buf.numel() < 2:
                self._num_den_buf = torch.empty((2,), dtype=torch.float64, device=dev)
            v_num = v_den = a_num = a_den = 0.0
            if sizes and len(sizes) >= 1 and 0 <= int(sizes[0]) <= n_rows:
                v_len = int(sizes[0])
                if v_len > 0:
                    sm80_ext.cache_rel_l1_i8_cpp(
                        cur_2d, prev_i8, prev_sc, 0, v_len * mult, out_num_den=self._num_den_buf
                    )
                    v_num, v_den = self._num_den_buf.tolist()
                if len(sizes) >= 2 and int(sizes[1]) > 0 and v_len + int(sizes[1]) <= n_rows:
                    a_len = int(sizes[1])
                    sm80_ext.cache_rel_l1_i8_cpp(
                        cur_2d,
                        prev_i8,
                        prev_sc,
                        v_len * mult,
                        (v_len + a_len) * mult,
                        out_num_den=self._num_den_buf,
                    )
                    a_num, a_den = self._num_den_buf.tolist()
            else:
                sm80_ext.cache_rel_l1_i8_cpp(
                    cur_2d, prev_i8, prev_sc, 0, n_rows * mult, out_num_den=self._num_den_buf
                )
                v_num, v_den = self._num_den_buf.tolist()
            stats = torch.tensor([v_num, v_den, a_num, a_den], dtype=torch.float64, device=self.device)
            if dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            vn, vd, an, ad = stats.tolist()
            return vn / max(vd, 1e-6), (an / max(ad, 1e-6)) if ad > 1e-6 else 0.0

        def _range_l1(r0: int, r1: int) -> tuple[float, float]:
            if r1 <= r0:
                return 0.0, 0.0
            num = torch.zeros((), dtype=torch.float64, device=dev)
            den = torch.zeros((), dtype=torch.float64, device=dev)
            for c0 in range(r0, r1, chunk):
                c1 = min(c0 + chunk, r1)
                c_f = cur[c0:c1].float()
                p_s = prev[c0:c1]
                if p_s.is_cuda and p_s.device == dev:
                    p_f = p_s.float()
                else:
                    p_f = p_s.to(device=dev, non_blocking=_is_pinned_cpu(prev)).float()
                num.add_((c_f - p_f).abs().sum(dtype=torch.float64))
                den.add_(p_f.abs().sum(dtype=torch.float64))
            return float(num.item()), float(den.item())

        v_num = v_den = a_num = a_den = 0.0
        if sizes and len(sizes) >= 1 and 0 <= int(sizes[0]) <= n_rows:
            v_len = int(sizes[0])
            if v_len > 0:
                v_num, v_den = _range_l1(0, v_len)
            if len(sizes) >= 2 and int(sizes[1]) > 0 and v_len + int(sizes[1]) <= n_rows:
                a_len = int(sizes[1])
                a_num, a_den = _range_l1(v_len, v_len + a_len)
        else:
            v_num, v_den = _range_l1(0, n_rows)

        stats = torch.tensor([v_num, v_den, a_num, a_den], dtype=torch.float64, device=self.device)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        vn, vd, an, ad = stats.tolist()
        v_delta = vn / max(vd, 1e-6)
        a_delta = (an / max(ad, 1e-6)) if ad > 1e-6 else 0.0
        return v_delta, a_delta

    def _maybe_skip_moe(self, x_in: Tensor, ctx) -> Optional[Tensor]:
        if self.cache_mode not in _CACHE_PRESETS or self._moe_first is None or self._moe_last is None:
            return None
        warmup, tail, max_consec, v_thr, a_thr, v_cscale, a_cscale, taylor_order = _CACHE_PRESETS[self.cache_mode]
        ov_c = sm80_ext.sm80_cache_consec_scale()
        if ov_c > 0.0:
            v_cscale = ov_c
            if a_cscale > v_cscale:
                a_cscale = min(a_cscale, v_cscale)
        ov_a = sm80_ext.sm80_cache_audio_ratio()
        if ov_a > 0.0:
            a_thr = v_thr * ov_a
        step = self._step_idx
        has_prev = (
            (self._use_i8_vram_cache and self._h2_i8_buf is not None and len(self._r_hist_i8) > 0)
            or (self._prev_h2_cpu is not None and self._prev_r_cpu is not None)
        )
        can_check = (
            step >= warmup
            and step < (self.total_steps - tail)
            and self._consec_skips < max_consec
            and has_prev
        )
        if not can_check:
            return None

        v_delta, a_delta = self._global_modality_rel_l1(x_in, self._prev_h2_cpu, ctx)
        if self._consec_skips == 0:
            eff_v_thr = v_thr
            eff_a_thr = a_thr
        else:
            eff_v_thr = v_thr * (v_cscale ** self._consec_skips)
            eff_a_thr = a_thr * (a_cscale ** self._consec_skips)
        if v_delta > eff_v_thr or a_delta > eff_a_thr:
            if (not dist.is_initialized() or dist.get_rank() == 0) and os.environ.get("MAGI2_CACHE_DEBUG", "0") == "1":
                print(
                    f"[magi2-4gpu]   Step {step + 1:02d}/{self.total_steps:02d}: First-Block Cache MISS "
                    f"(v_delta={v_delta:.4f} vs {eff_v_thr:.3f}, a_delta={a_delta:.4f} vs {eff_a_thr:.3f}, "
                    f"consec={self._consec_skips}, i8_vram={self._use_i8_vram_cache}, hist={len(self._r_hist_i8)})",
                    flush=True,
                )
            return None

        self._skip_moe_this_step = True
        self._consec_skips += 1
        self._total_skips += 1
        self._hit_steps.append(step + 1)
        self._last_step_was_hit = True
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[magi2-4gpu]   Step {step + 1:02d}/{self.total_steps:02d}: First-Block Cache HIT "
                f"(v_delta={v_delta:.4f}<={eff_v_thr:.3f}, a_delta={a_delta:.4f}<={eff_a_thr:.3f}, "
                f"consec={self._consec_skips}, skips={self._total_skips})",
                flush=True,
            )
        if self._use_i8_vram_cache and self._r_hist_i8:
            # TaylorSeer damped 1st/2nd-order residual forecast in ONE fused INT8 kernel.
            # Any older history entries spilled to pinned CPU RAM (at tight 720p VRAM headroom)
            # are staged transiently on GPU in 4096-row chunks (<64 MiB peak) only on an actual Cache HIT.
            w0, w1, w2 = _taylor_weights(step, self._r_hist_i8, taylor_order)
            dev = x_in.device
            hist = self._r_hist_i8
            r0_i8, r0_sc = hist[0][1], hist[0][2]
            r1_i8 = hist[1][1] if len(hist) > 1 else None
            r1_sc = hist[1][2] if len(hist) > 1 else None
            r2_i8 = hist[2][1] if len(hist) > 2 else None
            r2_sc = hist[2][2] if len(hist) > 2 else None
            rows_flat, d_flat = int(r0_i8.shape[0]), int(r0_i8.shape[1])
            x_c = x_in if x_in.is_contiguous() else x_in.contiguous()
            x_2d = x_c.view(rows_flat, d_flat)
            any_cpu = any(t is not None and not t.is_cuda for t in (r0_i8, r1_i8, r2_i8))
            if not any_cpu:
                sm80_ext.cache_taylor_add_i8_inplace_cpp(
                    x_2d,
                    r0_i8, r0_sc, w0, r1_i8, r1_sc, w1, r2_i8, r2_sc, w2,
                )
            else:
                chunk_rows = 4096
                for c0 in range(0, rows_flat, chunk_rows):
                    c1 = min(c0 + chunk_rows, rows_flat)
                    s0 = r0_i8[c0:c1] if r0_i8.is_cuda else r0_i8[c0:c1].to(dev, non_blocking=False)
                    sc0 = r0_sc[c0:c1] if r0_sc.is_cuda else r0_sc[c0:c1].to(dev, non_blocking=False)
                    s1 = s1c = s2 = s2c = None
                    if r1_i8 is not None:
                        s1 = r1_i8[c0:c1] if r1_i8.is_cuda else r1_i8[c0:c1].to(dev, non_blocking=False)
                        s1c = r1_sc[c0:c1] if r1_sc.is_cuda else r1_sc[c0:c1].to(dev, non_blocking=False)
                    if r2_i8 is not None:
                        s2 = r2_i8[c0:c1] if r2_i8.is_cuda else r2_i8[c0:c1].to(dev, non_blocking=False)
                        s2c = r2_sc[c0:c1] if r2_sc.is_cuda else r2_sc[c0:c1].to(dev, non_blocking=False)
                    sm80_ext.cache_taylor_add_i8_inplace_cpp(
                        x_2d[c0:c1],
                        s0, sc0, w0, s1, s1c, w1, s2, s2c, w2,
                    )
                    del s0, sc0, s1, s1c, s2, s2c
            if x_c is not x_in:
                x_in.copy_(x_c)
            del r0_i8, r0_sc, r1_i8, r1_sc, r2_i8, r2_sc
            return x_in
        # In-place chunked FP32 residual add on GPU (<300 MiB peak instead of 4.7 GiB full-tensor FP32 spike at 720p!)
        r_cpu = self._prev_r_cpu
        n_rows = int(x_in.shape[0])
        chunk = 1024
        r_on_vram = r_cpu.is_cuda and r_cpu.device == x_in.device
        for c0 in range(0, n_rows, chunk):
            c1 = min(c0 + chunk, n_rows)
            r_s = r_cpu[c0:c1]
            if r_on_vram:
                r_c = r_s.float()
            else:
                r_c = r_s.to(device=x_in.device, non_blocking=_is_pinned_cpu(r_cpu)).float()
            x_in[c0:c1] = (x_in[c0:c1].float() + r_c).to(x_in.dtype)
        return x_in

    def _install_layer_hooks(self) -> None:
        total_layers = len(self.model.block.layers)

        for i, layer in enumerate(self.model.block.layers):
            orig_fwd = layer.forward

            def _make_wrapped(idx: int, fn: Callable):
                def _wrapped(*args, **kwargs):
                    cache_on = (
                        self.cache_mode in _CACHE_PRESETS
                        and self._moe_first is not None
                        and self._moe_last is not None
                    )
                    if cache_on:
                        warmup, tail, _, _, _, _, _, taylor_order = _CACHE_PRESETS[self.cache_mode]
                    else:
                        warmup, tail, taylor_order = 0, 0, 0
                    if idx == 0:
                        self._last_step_was_hit = False
                    ctx_arg = args[2] if len(args) >= 3 else kwargs.get("ctx")
                    if ctx_arg is not None and (idx == 0 or self._a2a_moe_v_span is None):
                        self._refresh_a2a_video_spans(ctx_arg, int(args[0].shape[0]))

                    if cache_on and idx == self._moe_first:
                        self._skip_moe_this_step = False
                        skipped = self._maybe_skip_moe(args[0], ctx_arg)
                        if skipped is not None:
                            return skipped
                        self._last_step_was_hit = False
                        self._consec_skips = 0
                        # Only snapshot h2/residual on steps whose cached residual can actually be checked by a later step.
                        # For TaylorSeer (taylor_order>0), start saving earlier so 2nd-order history is primed by warmup.
                        save_start = max(0, warmup - 1 - taylor_order)
                        need_save = (
                            save_start <= self._step_idx < (self.total_steps - tail - 1)
                            and (warmup < self.total_steps - tail)
                        )
                        if need_save:
                            if self._vram_cache_decision is None:
                                self._decide_cache_vram(int(args[0].nbytes), taylor_order)
                            if self._use_i8_vram_cache:
                                x_h2 = args[0] if args[0].is_contiguous() else args[0].contiguous()
                                if x_h2.ndim == 3:
                                    rows_f = int(x_h2.shape[0]) * int(x_h2.shape[1])
                                    d_f = int(x_h2.shape[2])
                                else:
                                    rows_f = int(x_h2.shape[0])
                                    d_f = int(x_h2.numel()) // max(rows_f, 1)
                                x_h2_2d = x_h2.view(rows_f, d_f)
                                if (
                                    self._h2_i8_buf is None
                                    or self._h2_i8_buf.shape != (rows_f, d_f)
                                ):
                                    if self._i8_vram_hist_cap < 3 and self.device.type == "cuda":
                                        torch.cuda.empty_cache()
                                    self._h2_i8_buf = torch.empty(
                                        (rows_f, d_f), dtype=torch.int8, device=self.device
                                    )
                                    self._h2_sc_buf = torch.empty(
                                        (rows_f,), dtype=torch.float32, device=self.device
                                    )
                                sm80_ext.cache_quant_bf16_to_i8_cpp(
                                    x_h2_2d,
                                    out_i8=self._h2_i8_buf,
                                    out_scales=self._h2_sc_buf,
                                )
                                self._cur_h2_cpu = None
                            else:
                                slot = self._pin_h2_idx & 1
                                self._pin_h2_idx += 1
                                buf = self._pin_h2_slots[slot]
                                use_vram = self._vram_cache_decision is True
                                if use_vram:
                                    if buf is None or buf.shape != args[0].shape or not buf.is_cuda:
                                        buf = torch.empty_like(args[0])
                                        self._pin_h2_slots[slot] = buf
                                    buf.copy_(args[0].detach(), non_blocking=True)
                                else:
                                    if (
                                        buf is None
                                        or buf.shape != args[0].shape
                                        or buf.is_cuda
                                    ):
                                        buf = torch.empty(
                                            args[0].shape,
                                            dtype=torch.bfloat16,
                                            pin_memory=(self.device.type == "cuda"),
                                        )
                                        self._pin_h2_slots[slot] = buf
                                    buf.copy_(args[0].detach(), non_blocking=False)
                                self._cur_h2_cpu = buf
                        else:
                            self._cur_h2_cpu = None
                            if self._use_i8_vram_cache:
                                self._h2_i8_buf = None
                                self._h2_sc_buf = None
                    elif cache_on and self._skip_moe_this_step and self._moe_first < idx <= self._moe_last:
                        return args[0]

                    prev_v, prev_s = self._cur_v_len, self._cur_total_s
                    if ctx_arg is not None and getattr(ctx_arg, "sizes", None):
                        self._cur_v_len = int(ctx_arg.sizes[0])
                        self._cur_total_s = int(args[0].shape[0])
                    try:
                        res = fn(*args, **kwargs)
                    finally:
                        self._cur_v_len, self._cur_total_s = prev_v, prev_s

                    if cache_on and idx == self._moe_last and not self._skip_moe_this_step and (
                        self._cur_h2_cpu is not None
                        or (self._use_i8_vram_cache and self._h2_i8_buf is not None)
                    ):
                        if self._use_i8_vram_cache and self._h2_i8_buf is not None:
                            res_c = res if res.is_contiguous() else res.contiguous()
                            rows_f, d_f = int(self._h2_i8_buf.shape[0]), int(self._h2_i8_buf.shape[1])
                            res_2d = res_c.view(rows_f, d_f)
                            max_hist = 1 if taylor_order <= 0 else 3
                            # When VRAM headroom is tight (720p), demote older history slots beyond
                            # _i8_vram_hist_cap to pinned CPU RAM and recycle the freed GPU buffer in-place.
                            vram_cap = min(max_hist, max(1, int(self._i8_vram_hist_cap)))
                            r_i8 = r_sc = None
                            if len(self._r_hist_i8) >= vram_cap and vram_cap < max_hist:
                                for hi_idx in range(vram_cap - 1, len(self._r_hist_i8)):
                                    st_h, hi_i8, hi_sc = self._r_hist_i8[hi_idx]
                                    if hi_i8.is_cuda:
                                        # Reuse 2 alternating pinned CPU slots so demotion never churns
                                        # cudaHostAlloc/cudaFreeHost on every MISS step.
                                        slot = self._pin_r_hist_idx & 1
                                        pin = self._pin_r_hist_i8[slot]
                                        if pin is not None and any(
                                            t is pin[0] for _, t, _ in self._r_hist_i8
                                        ):
                                            pin = None  # both slots live; replace slot with a fresh pinned pair
                                        if pin is None or pin[0].shape != hi_i8.shape:
                                            pin = (
                                                torch.empty(
                                                    hi_i8.shape,
                                                    dtype=torch.int8,
                                                    pin_memory=(self.device.type == "cuda"),
                                                ),
                                                torch.empty(
                                                    hi_sc.shape,
                                                    dtype=torch.float32,
                                                    pin_memory=(self.device.type == "cuda"),
                                                ),
                                            )
                                            self._pin_r_hist_i8[slot] = pin
                                        self._pin_r_hist_idx += 1
                                        pin[0].copy_(hi_i8, non_blocking=False)
                                        pin[1].copy_(hi_sc, non_blocking=False)
                                        self._r_hist_i8[hi_idx] = (st_h, pin[0], pin[1])
                                        if r_i8 is None and hi_i8.shape == (rows_f, d_f):
                                            r_i8, r_sc = hi_i8, hi_sc
                                        del hi_i8, hi_sc
                            # Recycle oldest GPU slot when full on GPU; otherwise allocate new r0 GPU slot.
                            if len(self._r_hist_i8) >= max_hist:
                                _, old_i8, old_sc = self._r_hist_i8.pop()
                                if r_i8 is None and old_i8.is_cuda and old_i8.shape == (rows_f, d_f):
                                    r_i8, r_sc = old_i8, old_sc
                            if r_i8 is None:
                                if self._i8_vram_hist_cap < 3 and self.device.type == "cuda":
                                    torch.cuda.empty_cache()
                                r_i8 = torch.empty((rows_f, d_f), dtype=torch.int8, device=self.device)
                                r_sc = torch.empty((rows_f,), dtype=torch.float32, device=self.device)
                            sm80_ext.cache_sub_to_i8_cpp(
                                res_2d,
                                self._h2_i8_buf,
                                self._h2_sc_buf,
                                out_r_i8=r_i8,
                                out_r_scales=r_sc,
                            )
                            self._r_hist_i8.insert(0, (self._step_idx, r_i8, r_sc))
                            del self._r_hist_i8[max_hist:]
                            self._cur_h2_cpu = None
                        else:
                            self._save_bf16_residual(res)

                    if idx == total_layers - 1:
                        self._skip_moe_this_step = False
                        self._step_idx += 1
                    return res

                return _wrapped

            layer.forward = _make_wrapped(i, orig_fwd)
            self._patched_modules.append((layer, "forward"))

    def _save_bf16_residual(self, res: Tensor) -> None:
        # Compute residual chunked on GPU (<200 MiB peak) into reusable VRAM (if cache fits) or pinned CPU buf
        h2_cpu = self._cur_h2_cpu
        n_rows = int(res.shape[0])
        use_vram_r = self._vram_cache_decision is True
        h2_on_vram = use_vram_r and h2_cpu.is_cuda and h2_cpu.device == res.device
        r_new = self._pin_r_buf
        if use_vram_r:
            if r_new is None or r_new.shape != res.shape or not r_new.is_cuda:
                r_new = torch.empty_like(res)
                self._pin_r_buf = r_new
        else:
            if r_new is None or r_new.shape != res.shape or r_new.is_cuda:
                r_new = torch.empty(
                    res.shape,
                    dtype=torch.bfloat16,
                    pin_memory=(self.device.type == "cuda"),
                )
                self._pin_r_buf = r_new
        chunk = 1024
        for c0 in range(0, n_rows, chunk):
            c1 = min(c0 + chunk, n_rows)
            h2_s = h2_cpu[c0:c1]
            if h2_on_vram:
                h2_c = h2_s.float()
            else:
                h2_c = h2_s.to(
                    device=res.device, non_blocking=_is_pinned_cpu(h2_cpu)
                ).float()
            r_new[c0:c1].copy_(
                (res[c0:c1].float() - h2_c).to(torch.bfloat16),
                non_blocking=h2_on_vram,
            )
        self._prev_h2_cpu = h2_cpu
        self._cur_h2_cpu = None
        self._prev_r_cpu = r_new

    def release(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
            if self._ev_offload_free is not None:
                self._ev_offload_free.synchronize()
        if self._copy_stream is not None:
            self._copy_stream.synchronize()
        if self._unpack_stream is not None:
            self._unpack_stream.synchronize()
            self._unpack_stream = None
        if self._aux_stream is not None:
            self._aux_stream.synchronize()
        if self._orig_parallel_fns is not None:
            from inference.infra import parallel

            parallel.seq_to_head, parallel.head_to_seq = self._orig_parallel_fns
            self._orig_parallel_fns = None
        if self._use_sm80_cpp:
            sm80_ext.shutdown_sm80_ext()
        # Break all closure reference cycles so ~11 GiB of non-MoE GPU tensors free deterministically
        for mod, attr in self._patched_modules:
            if attr in mod.__dict__:
                delattr(mod, attr)
        self._patched_modules.clear()
        self._moe_packs.clear()
        self._moe_w_scratch = None
        self._moe_wdn_scratch = None
        self._moe_x_scratch = None
        self._moe_head_rot_scratch = None
        self._moe_gu_out_scratch = None
        self._moe_hrot_scratch = None
        self._moe_dn_out_scratch = None
        self._moe_counts_gpu = None
        self._moe_offsets_gpu = None
        self._moe_counts_pin = None
        self._moe_sorted_toks = None
        self._moe_sorted_wts = None
        self._moe_out_h_f32 = None
        self._moe_route_logits_scratch = None
        self._moe_route_x_scratch = None
        self._moe_probs_buf = None
        self._moe_ids_buf = None
        self._moe_head_x_i8_scratch = None
        self._moe_head_x_sc_scratch = None
        self._moe_w_i8_scratch = None
        self._moe_wdn_i8_scratch = None
        self._moe_x_i8_scratch = None
        self._moe_x_sc_scratch = None
        self._moe_h_i8_scratch = None
        self._moe_h_sc_scratch = None
        self._moe_tmp_h_i8_scratch = None
        self._moe_tmp_h_sc_f16_scratch = None
        self._moe_h_sc_grp256_scratch = None
        self._moe_plan_eids = None
        self._moe_plan_tiles = None
        self._moe_plan_ntiles = None
        self._moe_plan_meta = None
        self._w4a8_x_i8_ws_main = None
        self._w4a8_x_sc_ws_main = None
        self._w4a8_x_i8_ws_aux = None
        self._w4a8_x_sc_ws_aux = None
        self._w4a8_last_main_mk = None
        self._offload_slot_gpu = None
        self._offload_slot_layer = None
        self._offload_free_pending = False
        self._parallel_a2a_order = "exact"
        self._ev_offload_free = None
        self._ev_offload_ready = None
        self._a2a_span_key = None
        self._a2a_moe_v_span = None
        self._a2a_attn_v_span = None
        self._a2a_cur_rows = 0
        self._sage_mask_cache.clear()
        self._sage_mask_saved_step.clear()
        self._sage_mask_keys.clear()
        self._sage_mask_valid = -1
        self._sage_ws = None
        self._a2a_pool = None
        self._eids_pin_ring = None
        self._eids_gpu_ring = None
        self._eids_slot_events = None
        self._eids_slot_used = None
        self._eids_ring_idx = 0
        self._ev_counts = None
        self._ev_unpack_start = None
        self._ev_unpack_done = None
        self._ev_gu_free = None
        self._ev_gu_done = None
        self._iota_e = None
        self._prefetched_layer = None
        self._prefetched_gpu = None
        self._prev_h2_cpu = None
        self._prev_r_cpu = None
        self._cur_h2_cpu = None
        self._pin_h2_slots = [None, None]
        self._pin_r_buf = None
        self._pin_h2_idx = 0
        self._vram_cache_decision = None
        self._use_i8_vram_cache = False
        self._i8_vram_hist_cap = 3
        self._h2_i8_buf = None
        self._h2_sc_buf = None
        self._r_hist_i8 = []
        self._pin_r_hist_i8 = [None, None]
        self._pin_r_hist_idx = 0
        self._num_den_buf = None
        clear_tile_cache()
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @classmethod
    @torch.no_grad()
    def load(
        cls,
        arch_config,
        sharded_dir: str | Path,
        comfy_dir: str | Path,
        device: torch.device,
        *,
        resident_moe_layers: int = 36,
        experts_per_batch: int = 32,
        token_chunk: int = 8192,
        linear_mode: str = "hybrid",
        cache_mode: str = "Off",
        total_steps: int = 16,
        moe_int8: Optional[bool] = None,
        load_workers: int = 4,
    ) -> "DistributedW4A8Magi2":
        from inference.infra import parallel
        from inference.model.magi2 import Magi2Transformer

        t0 = time.time()
        sharded_dir = Path(sharded_dir).expanduser().resolve()
        index_path = sharded_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing {index_path}")
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

        with torch.device("meta"):
            model = Magi2Transformer(arch_config)

        holder = cls(
            model,
            comfy_dir,
            device,
            resident_moe_layers=resident_moe_layers,
            experts_per_batch=experts_per_batch,
            token_chunk=token_chunk,
            linear_mode=linear_mode,
            cache_mode=cache_mode,
            total_steps=total_steps,
            moe_int8=moe_int8,
        )

        by_shard: dict[str, list[str]] = defaultdict(list)
        layer_markers: dict[int, dict[str, dict]] = defaultdict(dict)
        for k, shard_name in weight_map.items():
            by_shard[shard_name].append(k)

        for shard_name, keys in sorted(by_shard.items()):
            qkeys = [k for k in keys if k.endswith(".comfy_quant")]
            if not qkeys:
                continue
            with safe_open(str(sharded_dir / shard_name), framework="pt") as f:
                for k in qkeys:
                    if k.startswith("block.layers."):
                        li = int(k.split(".")[2])
                        prefix = k.removesuffix(".comfy_quant")
                        layer_markers[li][prefix] = _read_comfy_quant(f, k)

        consumed_keys: set[str] = set()
        for li, markers in layer_markers.items():
            for prefix in markers:
                for sfx in _ALL_QUANT_SUFFIXES:
                    consumed_keys.add(f"{prefix}.{sfx}")

        moe_layer_rank = {li: idx for idx, li in enumerate(holder._moe_indices)}
        moe_meta: dict[int, tuple[int, int, int, int, bool]] = {}
        for li in holder._moe_indices:
            moe = model.block.layers[li].mlp.moe_mlp
            E = moe.num_experts
            e0 = moe.head_start * E
            e1 = min(moe.head_start + moe.local_heads, moe.num_heads) * E
            moe_meta[li] = (e0, e1, moe.padded_heads * E, E, moe_layer_rank[li] < holder.resident_moe_layers)

        def _read_one_shard(item: tuple[str, list[str]]):
            shard_name, keys = item
            shard_path = str(sharded_dir / shard_name)
            adapters: list[tuple[str, Tensor]] = []
            unquant: list[tuple[int, str, Tensor]] = []
            non_moe_q: list[tuple[int, str, str, Tensor]] = []
            moe_q: list[tuple[int, str, Tensor, bool]] = []
            with safe_open(shard_path, framework="pt") as f:
                for key in keys:
                    if key.endswith(".comfy_quant"):
                        continue
                    if key.startswith(("pre_adapter.", "post_adapter.")):
                        adapters.append((key, f.get_tensor(key)))
                        continue
                    if not key.startswith("block.layers."):
                        continue
                    li = int(key.split(".")[2])
                    local_key = key.split(f"block.layers.{li}.", 1)[1]
                    if key not in consumed_keys:
                        t = f.get_tensor(key)
                        if local_key in ("mlp.moe_mlp.router.weight", "mlp.moe_mlp.router.expert_bias"):
                            target_rows = moe_meta[li][2]
                            if t.shape[0] < target_rows:
                                t = torch.cat([t, t.new_zeros(target_rows - t.shape[0], *t.shape[1:])])
                        unquant.append((li, local_key, t))
                        continue

                    prefix, _, sfx = key.rpartition(".")
                    local_prefix = prefix.split(f"block.layers.{li}.", 1)[1]
                    if local_prefix in ("mlp.moe_mlp.W_gate_up", "mlp.moe_mlp.W_down"):
                        e0, e1, _, _, is_res = moe_meta[li]
                        tag = "gu" if local_prefix.endswith("W_gate_up") else "dn"
                        if sfx == "weight_codebook":
                            moe_q.append((li, f"{tag}_cb", f.get_tensor(key).float(), True))
                        else:
                            t = f.get_slice(key)[e0:e1].contiguous()
                            short = {"weight": "q", "weight_s_rel": "sr", "weight_s_channel": "sc"}[sfx]
                            moe_q.append((li, f"{tag}_{short}", t, is_res))
                    else:
                        non_moe_q.append((li, local_prefix, sfx, f.get_tensor(key)))
            return adapters, unquant, non_moe_q, moe_q

        non_moe_qbuf: dict[tuple[int, str], dict[str, Tensor]] = defaultdict(dict)
        moe_qbuf: dict[int, dict[str, Tensor]] = defaultdict(dict)
        vram_moe_bytes = 0
        ram_moe_bytes = 0
        non_moe_bytes = 0

        # Bounded-window parallel NVMe shard reading (caps CPU RAM to <= load_workers shards in flight)
        shard_items = sorted(by_shard.items())
        n_workers = max(1, int(load_workers))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            inflight: deque = deque()
            it = iter(shard_items)
            for _ in range(min(n_workers, len(shard_items))):
                inflight.append(pool.submit(_read_one_shard, next(it)))
            while inflight:
                fut = inflight.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    inflight.append(pool.submit(_read_one_shard, nxt))
                adapters, unquant, non_moe_q, moe_q = fut.result()
                for key, t in adapters:
                    td = t.to(device)
                    _set_module_param(model, key, td)
                    non_moe_bytes += td.numel() * td.element_size()
                for li, local_key, t in unquant:
                    td = t.to(device)
                    _set_module_param(model.block.layers[li], local_key, td)
                    non_moe_bytes += td.numel() * td.element_size()
                for li, local_prefix, sfx, t in non_moe_q:
                    td = t.to(device)
                    non_moe_bytes += td.numel() * td.element_size()
                    non_moe_qbuf[(li, local_prefix)][sfx] = td
                for li, mkey, t, to_gpu in moe_q:
                    nbytes = t.numel() * t.element_size()
                    if to_gpu:
                        td = t.to(device)
                        if not mkey.endswith("_cb"):
                            vram_moe_bytes += nbytes
                        moe_qbuf[li][mkey] = td
                    else:
                        tp = t.pin_memory() if device.type == "cuda" else t
                        ram_moe_bytes += nbytes
                        moe_qbuf[li][mkey] = tp

        model.pre_adapter.rope.to_empty(device=device)
        model.reset_buffers()

        for (li, local_prefix) in list(non_moe_qbuf.keys()):
            qdict = non_moe_qbuf.pop((li, local_prefix))
            prefix = f"block.layers.{li}.{local_prefix}"
            marker = layer_markers[li][prefix]
            bits = _BITS_BY_FORMAT[marker["format"]]
            gs = int(marker.get("group_size", 16))
            rot = int(marker.get("convrot_groupsize", 256))
            q_w = qdict.pop("weight")
            q_sr = qdict.pop("weight_s_rel")
            q_sc = qdict.pop("weight_s_channel")
            q_cb = qdict.pop("weight_codebook", None)
            holder._bind_quantized_linear(
                model.block.layers[li],
                local_prefix,
                q_w,
                q_sr,
                q_sc,
                q_cb,
                gs,
                rot,
                bits,
            )
            del q_w, q_sr, q_sc, q_cb, qdict
        del non_moe_qbuf
        if (holder._use_split_proj or holder._use_split_out) and device.type == "cuda":
            torch.cuda.empty_cache()

        # Initialize Dual-Island NV12+DMA all_to_all (4-GPU) & pre-split mHC proj weights (0 extra VRAM!)
        if holder._use_sm80_cpp:
            sm80_ext.ensure_lut_init(device)
            sm80_ext.get_cublas_pool(device)
            if parallel.world_size() == 4 and sm80_ext.sm80_a2a_enabled():
                sess_id = parallel.broadcast_object(f"m2_{os.getpid()}_{time.time_ns()}")
                if sm80_ext.init_dual_island_a2a(parallel.rank(), parallel.world_size(), device, sess_id):
                    holder._use_dual_island_a2a = True
                    orig_s2h, orig_h2s = parallel.seq_to_head, parallel.head_to_seq
                    holder._orig_parallel_fns = (orig_s2h, orig_h2s)

                    def _fast_s2h(x: Tensor) -> Tensor:
                        s, h_tot = int(x.shape[0]), int(x.shape[1])
                        h_loc = h_tot // 4
                        tail = x.shape[2:]
                        if (
                            x.ndim == 3
                            and x.is_contiguous()
                            and x.element_size() == 2
                            and (int(x.shape[2]) % 8 == 0)
                        ):
                            send = torch.empty(
                                (4, s, h_loc, int(x.shape[2])), dtype=x.dtype, device=x.device
                            )
                            sm80_ext.transpose_s2h_u4_cpp(x, send)
                        else:
                            send = x.reshape(s, 4, h_loc, *tail).transpose(0, 1).contiguous()
                        recv = torch.empty_like(send)
                        if not holder._a2a_sync(recv, send, order=holder._parallel_a2a_order):
                            dist.all_to_all_single(recv, send)
                        return recv.reshape(4 * s, h_loc, *tail)

                    def _fast_h2s(x: Tensor) -> Tensor:
                        s = int(x.shape[0]) // 4
                        tail = x.shape[1:]
                        if (
                            x.ndim == 3
                            and x.is_contiguous()
                            and x.element_size() == 2
                            and (int(x.shape[2]) % 8 == 0)
                        ):
                            send = x.view(4, s, int(x.shape[1]), int(x.shape[2]))
                            recv = torch.empty_like(send)
                            if not holder._a2a_sync(
                                recv, send, is_h2s=True, order=holder._parallel_a2a_order
                            ):
                                dist.all_to_all_single(recv, send)
                            out = torch.empty(
                                (s, 4 * int(x.shape[1]), int(x.shape[2])),
                                dtype=x.dtype,
                                device=x.device,
                            )
                            sm80_ext.transpose_h2s_u4_cpp(recv, out)
                            return out
                        send = x.reshape(4, s, *tail).contiguous()
                        recv = torch.empty_like(send)
                        if not holder._a2a_sync(
                            recv, send, is_h2s=True, order=holder._parallel_a2a_order
                        ):
                            dist.all_to_all_single(recv, send)
                        return recv.transpose(0, 1).reshape(s, 4 * x.shape[1], *x.shape[2:])

                    parallel.seq_to_head = _fast_s2h
                    parallel.head_to_seq = _fast_h2s

            # Replace FP32 HyperConnection.proj.weight with 2-part BF16 (W_hi, W_lo) in-place (0 extra VRAM!)
            for layer in model.block.layers:
                for hc in (layer.mhc_attn, layer.mhc_mlp):
                    if getattr(hc, "n", 0) == 4 and hasattr(hc, "proj") and hc.proj.weight is not None:
                        w_f = hc.proj.weight.data.float().view(hc.proj.num_modality, hc.proj.out_features, hc.proj.in_features)
                        w_hi, w_lo = sm80_ext.split_fp32_to_bf16_2part(w_f)
                        hc._sm80_w_hi = w_hi
                        hc._sm80_w_lo = w_lo
                        holder._patched_modules.append((hc, "_sm80_w_hi"))
                        holder._patched_modules.append((hc, "_sm80_w_lo"))
                        # Only drop FP32 weight when C++ 2-part path can run: (4 * c) % 64 == 0 where c = in_features // 4.
                        if (int(hc.proj.in_features) % 64) == 0:
                            hc.proj.weight = None  # Frees exact same 4 bytes/param as (w_hi, w_lo)!

            # Pre-split FP32 attn.linear_g.weight into 2-part BF16 (W_hi, W_lo), dropping FP32 weight (0 extra VRAM!)
            for layer in model.block.layers:
                attn = getattr(layer, "attention", None)
                if (
                    attn is None
                    or parallel.world_size() != 4
                    or getattr(attn, "head_dim", 0) != 128
                    or (attn.num_heads_q % 4 != 0)
                    or (attn.num_heads_kv % 4 != 0)
                ):
                    continue
                lg = getattr(attn, "linear_g", None)
                if lg is None:
                    continue
                w_param = getattr(lg, "weight", None)
                if w_param is None or getattr(w_param, "is_meta", False) or w_param.device != device:
                    continue
                w_f = w_param.data.float()
                num_mod = int(getattr(lg, "num_modality", 1))
                out_f = int(getattr(lg, "out_features", w_f.shape[0] // max(1, num_mod)))
                in_f = int(w_f.shape[1])
                w_f = w_f.view(num_mod, out_f, in_f)
                w_hi, w_lo = sm80_ext.split_fp32_to_bf16_2part(w_f)
                attn._sm80_g_whi = w_hi
                attn._sm80_g_wlo = w_lo
                bias_p = getattr(lg, "bias", None)
                attn._sm80_g_bias = (
                    bias_p.data.float().contiguous() if bias_p is not None else None
                )
                holder._patched_modules.append((attn, "_sm80_g_whi"))
                holder._patched_modules.append((attn, "_sm80_g_wlo"))
                holder._patched_modules.append((attn, "_sm80_g_bias"))
                lg.weight = None  # Frees exact same 4 bytes/param as (w_hi, w_lo)!

        for li in range(len(model.block.layers)):
            holder._bind_fused_attention(li)
            holder._bind_chunked_ffns(li)
            if li in moe_qbuf:
                is_res = moe_layer_rank[li] < holder.resident_moe_layers
                holder._moe_packs[li] = moe_qbuf[li]
                holder._moe_is_resident[li] = is_res
                gu_m = layer_markers[li][f"block.layers.{li}.mlp.moe_mlp.W_gate_up"]
                dn_m = layer_markers[li][f"block.layers.{li}.mlp.moe_mlp.W_down"]
                holder._bind_ep4_moe_router(li)
                holder._bind_ep4_moe_experts(
                    li,
                    gu_gs=int(gu_m.get("group_size", 16)),
                    dn_gs=int(dn_m.get("group_size", 16)),
                    gu_rot=int(gu_m.get("convrot_groupsize", 256)),
                    dn_rot=int(dn_m.get("convrot_groupsize", 256)),
                )

        # v0.6 Track F2: pre-allocate the single persistent offload GPU slot before the first
        # forward so _decide_cache_vram() observes true steady-state VRAM.
        holder._init_offload_slot_gpu()
        holder._install_layer_hooks()
        model.eval()
        parallel.barrier()

        if parallel.is_main():
            res_n = sum(1 for v in holder._moe_is_resident.values() if v)
            off_n = len(holder._moe_is_resident) - res_n
            alloc_gib = torch.cuda.memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"[magi2-4gpu] Loaded W4A8 EP={parallel.world_size()} in {time.time() - t0:.1f}s | "
                f"MoE resident={res_n}/36 ({vram_moe_bytes/1024**3:.2f} GiB/GPU), "
                f"pinned_ram={off_n}/36 ({ram_moe_bytes/1024**3:.2f} GiB/GPU), "
                f"non_moe={non_moe_bytes/1024**3:.2f} GiB/GPU | "
                f"rank0 allocated={alloc_gib:.2f} GiB | epb={holder.experts_per_batch} "
                f"sm80_cpp={holder._use_sm80_cpp} dual_a2a={holder._use_dual_island_a2a} "
                f"moe_int8={holder.moe_int8}",
                flush=True,
            )
        return holder
