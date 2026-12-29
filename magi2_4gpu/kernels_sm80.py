"""SM80 (128-SM GA100 / CMP 170HX) fused Triton kernels for MAGI-2 W4A8 EP=4 inference.

Kernels:
1. unpack_w4a8_indexed_triton     -- Zero-copy indexed W4A8 -> BF16 rotated unpack with E4M3FN LUT into reusable scratch.
2. grouped_mm_sm80                -- GA100-tuned (164 KB SMEM, cp.async 3-4 stages, L2 swizzle) BF16 grouped GEMM.
3. fused_swiglu7_hadamard_triton  -- Fused clamped SwiGLU7 + 256-dim ConvRot Hadamard (zero intermediate `hidden` HBM I/O).
4. weighted_scatter_add_triton    -- Zero-alloc BF16 -> FP32 weighted scatter-add (kills 3.7 GiB 720p FP32 spikes).
5. mhc_sinkhorn20_logits_triton   -- 20-step 4x4 Sinkhorn-Knopp purely in registers (replaces ~40 PyTorch launches/call).
6. mhc_pre_mix_triton / mhc_post_fused_triton -- Single-pass 4-stream mHC mix & residual spread (zero FP32 stream spikes).
7. apply_rope_triton              -- Single-pass multimodal RoPE rotation (kills 5 temporary FP32 tensors per Q/K).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

import triton
import triton.language as tl

from magi2_4gpu import sm80_ext

_E4M3_LUT_CACHE: dict[str, Tensor] = {}
_H4 = ((1.0, 1.0, 1.0, -1.0), (1.0, 1.0, -1.0, 1.0), (1.0, -1.0, 1.0, 1.0), (-1.0, 1.0, 1.0, 1.0))
_HADAMARD_CACHE: dict[tuple[int, str], Tensor] = {}


def get_e4m3_lut(device: torch.device) -> Tensor:
    key = str(device)
    lut = _E4M3_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.arange(256, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn).float().contiguous()
        _E4M3_LUT_CACHE[key] = lut
    return lut


def get_hadamard(size: int, device: torch.device) -> Tensor:
    key = (size, str(device))
    h = _HADAMARD_CACHE.get(key)
    if h is None:
        base = torch.tensor(_H4, device=device, dtype=torch.float32)
        mat = base
        while mat.shape[0] < size:
            mat = torch.kron(mat, base)
        if mat.shape[0] != size:
            raise ValueError(f"Hadamard size must be power of 4, got {size}")
        h = (mat / (size**0.5)).to(torch.bfloat16).contiguous()
        _HADAMARD_CACHE[key] = h
    return h


# ---------------------------------------------------------------------------
# 1. Zero-copy indexed W4A8 -> BF16 rotated unpack (SM80 E4M3FN uint8+LUT)
# ---------------------------------------------------------------------------


@triton.jit
def _unpack_w4a8_indexed_kernel(
    Q_ptr,
    SR_ptr,
    E4M3_LUT_ptr,
    SC_ptr,
    CB_ptr,
    Ids_ptr,
    Out_ptr,
    N: tl.constexpr,
    K_HALF: tl.constexpr,
    N_GROUPS: tl.constexpr,
    GROUP_HALF: tl.constexpr,
    BLOCK_B: tl.constexpr,
    IS_FP8_SR: tl.constexpr,
):
    """Unpack active experts indexed by Ids_ptr[pid_e] directly into contiguous Out_ptr[pid_e, N, 2*K_HALF]."""
    pid_e = tl.program_id(0)
    pid_row = tl.program_id(1)
    pid_blk = tl.program_id(2)

    src_e = tl.load(Ids_ptr + pid_e).to(tl.int64)
    src_row = src_e * N + pid_row
    dst_row = pid_e.to(tl.int64) * N + pid_row

    sc = tl.load(SC_ptr + src_row).to(tl.float32)

    byte_idx = pid_blk * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = byte_idx < K_HALF
    b = tl.load(Q_ptr + src_row * K_HALF + byte_idx, mask=mask, other=0).to(tl.uint8)
    lo = (b & 15).to(tl.int32)
    hi = (b >> 4).to(tl.int32)

    g_idx = byte_idx // GROUP_HALF
    if IS_FP8_SR:
        sr_u8 = tl.load(SR_ptr + src_row * N_GROUPS + g_idx, mask=mask, other=0).to(tl.int32)
        sr = tl.load(E4M3_LUT_ptr + sr_u8, mask=mask, other=0.0)
    else:
        sr = tl.load(SR_ptr + src_row * N_GROUPS + g_idx, mask=mask, other=0.0).to(tl.float32)

    lv_lo = tl.load(CB_ptr + lo, mask=mask, other=0.0).to(tl.float32)
    lv_hi = tl.load(CB_ptr + hi, mask=mask, other=0.0).to(tl.float32)

    v_lo = tl.clamp(tl.extra.cuda.libdevice.rint(lv_lo * sr), -127.0, 127.0) * sc
    v_hi = tl.clamp(tl.extra.cuda.libdevice.rint(lv_hi * sr), -127.0, 127.0) * sc

    out_base = Out_ptr + dst_row * (K_HALF * 2)
    tl.store(out_base + byte_idx * 2, v_lo.to(tl.bfloat16), mask=mask)
    tl.store(out_base + byte_idx * 2 + 1, v_hi.to(tl.bfloat16), mask=mask)


def unpack_w4a8_indexed_triton(
    q_bank: Tensor,
    sr_bank: Tensor,
    sc_bank: Tensor,
    cb: Tensor,
    expert_ids: Tensor,
    *,
    group_size: int = 16,
    out_buf: Tensor | None = None,
) -> Tensor:
    """Zero-copy unpack of `expert_ids` ([B_act] int32/int64) from packed `[lE, N, K//2]` into `[B_act, N, K]` BF16."""
    b_act = int(expert_ids.numel())
    n_dim = int(q_bank.shape[1])
    k_half = int(q_bank.shape[2])
    n_groups = int(sr_bank.shape[2])
    k_dim = k_half * 2

    if out_buf is not None:
        out = out_buf.view(-1)[: b_act * n_dim * k_dim].view(b_act, n_dim, k_dim)
    else:
        out = torch.empty((b_act, n_dim, k_dim), dtype=torch.bfloat16, device=q_bank.device)
    if b_act == 0:
        return out

    sr_c = sr_bank.contiguous()
    is_fp8 = sr_c.dtype == torch.float8_e4m3fn
    sr_arg = sr_c.view(torch.uint8) if is_fp8 else sr_c
    lut = get_e4m3_lut(q_bank.device)

    group_half = group_size // 2
    block_b = 128 if k_half >= 128 else 64
    grid = (b_act, n_dim, triton.cdiv(k_half, block_b))
    _unpack_w4a8_indexed_kernel[grid](
        q_bank.contiguous().view(torch.uint8),
        sr_arg,
        lut,
        sc_bank.contiguous(),
        cb.contiguous(),
        expert_ids.contiguous(),
        out,
        N=n_dim,
        K_HALF=k_half,
        N_GROUPS=n_groups,
        GROUP_HALF=group_half,
        BLOCK_B=block_b,
        IS_FP8_SR=is_fp8,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 2. GA100 SM80-tuned L2-swizzled Grouped GEMM
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_gemm_sm80_kernel(
    X,
    W,
    Y,
    Tiles,
    NUM_TILES,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """L2-swizzled tile-mapped grouped matmul: Y[row] = X[row] @ W[expert].T (BF16 Tensor Core, FP32 accum)."""
    pid = tl.program_id(0)
    num_pid_n = N // BN
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(NUM_TILES - first_pid_m, GROUP_M)
    tile = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    col = pid_n * BN + tl.arange(0, BN)
    start = tl.load(Tiles + tile * 3)
    end = tl.load(Tiles + tile * 3 + 1)
    expert = tl.load(Tiles + tile * 3 + 2)

    row = start + tl.arange(0, BM)
    row64 = row.to(tl.int64)
    kk = tl.arange(0, BK)
    w_base = W + expert.to(tl.int64) * (N * K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for t in range(0, K // BK):
        k_off = kk[None, :] + t * BK
        a = tl.load(X + row64[:, None] * K + k_off, mask=row[:, None] < end, other=0.0)
        b = tl.load(w_base + col[:, None].to(tl.int64) * K + k_off)
        acc = tl.dot(a, tl.trans(b), acc)

    tl.store(Y + row64[:, None] * N + col[None, :], acc.to(tl.bfloat16), mask=row[:, None] < end)


_TILE_RING_SLOTS = 64
_TILE_PIN_CACHE: dict[str, Tensor] = {}
_TILE_GPU_CACHE: dict[str, Tensor] = {}
_TILE_RING_IDX: dict[str, int] = {}
_TILE_SLOT_EVENTS: dict[str, list[torch.cuda.Event]] = {}
_TILE_SLOT_USED: dict[str, list[bool]] = {}


def clear_tile_cache() -> None:
    """Release reusable pinned/GPU tile-table ring buffers and slot events."""
    _TILE_PIN_CACHE.clear()
    _TILE_GPU_CACHE.clear()
    _TILE_RING_IDX.clear()
    _TILE_SLOT_EVENTS.clear()
    _TILE_SLOT_USED.clear()


def _upload_tile_table_ring(
    start_rep: np.ndarray,
    end_rep: np.ndarray,
    e_rep: np.ndarray,
    device: torch.device,
) -> Tensor:
    total_tiles = int(start_rep.shape[0])
    if device.type != "cuda":
        tab_np = np.stack((start_rep, end_rep, e_rep), axis=1).astype(np.int32, copy=False)
        return torch.from_numpy(tab_np).to(device)
    key = str(device)
    cap = max(2048, ((total_tiles + 1023) // 1024) * 1024)
    pin = _TILE_PIN_CACHE.get(key)
    if pin is None or pin.shape[1] < total_tiles:
        # Wait for every in-flight H2D copy from the old pinned buffer before dropping it.
        old_events = _TILE_SLOT_EVENTS.get(key)
        old_used = _TILE_SLOT_USED.get(key)
        if old_events is not None and old_used is not None:
            for i, ev in enumerate(old_events):
                if old_used[i]:
                    ev.synchronize()
                    old_used[i] = False
        pin = torch.empty((_TILE_RING_SLOTS, cap, 3), dtype=torch.int32, pin_memory=True)
        _TILE_PIN_CACHE[key] = pin
        _TILE_SLOT_EVENTS[key] = [torch.cuda.Event(enable_timing=False) for _ in range(_TILE_RING_SLOTS)]
        _TILE_SLOT_USED[key] = [False] * _TILE_RING_SLOTS
    events = _TILE_SLOT_EVENTS.get(key)
    used = _TILE_SLOT_USED.get(key)
    if events is None or used is None or len(events) != _TILE_RING_SLOTS:
        events = [torch.cuda.Event(enable_timing=False) for _ in range(_TILE_RING_SLOTS)]
        used = [False] * _TILE_RING_SLOTS
        _TILE_SLOT_EVENTS[key] = events
        _TILE_SLOT_USED[key] = used
    gpu = _TILE_GPU_CACHE.get(key)
    if gpu is None or gpu.shape[1] < total_tiles:
        gpu = torch.empty((_TILE_RING_SLOTS, cap, 3), dtype=torch.int32, device=device)
        _TILE_GPU_CACHE[key] = gpu
    slot = _TILE_RING_IDX.get(key, 0) & (_TILE_RING_SLOTS - 1)
    _TILE_RING_IDX[key] = slot + 1
    if used[slot]:
        events[slot].synchronize()
        used[slot] = False
    pin_slot = pin[slot, :total_tiles]
    pin_np = pin_slot.numpy()
    pin_np[:, 0] = start_rep
    pin_np[:, 1] = end_rep
    pin_np[:, 2] = e_rep
    out = gpu[slot, :total_tiles]
    out.copy_(pin_slot, non_blocking=True)
    events[slot].record(torch.cuda.current_stream(device))
    used[slot] = True
    return out


def build_tile_table_fast(counts: list[int], device: torch.device) -> tuple[Tensor, int]:
    """Vectorized NumPy tile table construction with reusable pinned+GPU ring buffer."""
    arr = np.asarray(counts, dtype=np.int32)
    total_rows = int(arr.sum())
    nz_mask = arr > 0
    nz_counts = arr[nz_mask]
    nz_experts = np.nonzero(nz_mask)[0].astype(np.int32)
    bm = 32 if total_rows <= max(1, int(nz_counts.size)) * 32 else 64

    ends = np.cumsum(nz_counts, dtype=np.int32)
    starts = ends - nz_counts
    n_tiles_per_e = (nz_counts + bm - 1) // bm
    total_tiles = int(n_tiles_per_e.sum())

    if total_tiles == 0:
        return torch.empty((0, 3), dtype=torch.int32, device=device), bm

    e_rep = np.repeat(nz_experts, n_tiles_per_e)
    end_rep = np.repeat(ends, n_tiles_per_e)
    start_base = np.repeat(starts, n_tiles_per_e)
    # Within-expert tile ordinal 0, 1, ..., n_tiles_per_e[i]-1
    cum_t = np.cumsum(n_tiles_per_e, dtype=np.int32)
    tile_in_e = np.arange(total_tiles, dtype=np.int32) - np.repeat(cum_t - n_tiles_per_e, n_tiles_per_e)
    start_rep = start_base + tile_in_e * bm

    return _upload_tile_table_ring(start_rep, end_rep, e_rep, device), bm


def build_tile_table_bm64_fast(counts: list[int], device: torch.device, bm: int = 64) -> Tensor:
    """Vectorized NumPy tile table with fixed BM (64 or 128) using a 64-slot ring of
    reusable pinned+GPU buffers with per-slot CUDA event fencing (zero cudaHostAlloc/cudaFreeHost syncs)."""
    arr = np.asarray(counts, dtype=np.int32)
    if arr.size == 0:
        return torch.empty((0, 3), dtype=torch.int32, device=device)
    nz_mask = arr > 0
    nz_counts = arr[nz_mask]
    if nz_counts.size == 0:
        return torch.empty((0, 3), dtype=torch.int32, device=device)
    nz_experts = np.nonzero(nz_mask)[0].astype(np.int32)
    ends = np.cumsum(nz_counts, dtype=np.int32)
    starts = ends - nz_counts
    n_tiles = (nz_counts + bm - 1) // bm
    total_tiles = int(n_tiles.sum())
    if total_tiles == 0:
        return torch.empty((0, 3), dtype=torch.int32, device=device)
    e_rep = np.repeat(nz_experts, n_tiles)
    end_rep = np.repeat(ends, n_tiles)
    start_base = np.repeat(starts, n_tiles)
    cum_t = np.cumsum(n_tiles, dtype=np.int32)
    tile_in_e = np.arange(total_tiles, dtype=np.int32) - np.repeat(cum_t - n_tiles, n_tiles)
    start_rep = start_base + tile_in_e * bm
    return _upload_tile_table_ring(start_rep, end_rep, e_rep, device)


def grouped_mm_sm80(x: Tensor, w: Tensor, tile_table: Tensor, bm: int, out_buf: Tensor | None = None) -> Tensor:
    """GA100 SM80-tuned grouped GEMM: `x` [rows, K] bf16, `w` [B_act, N, K] bf16 -> [rows, N] bf16."""
    rows, k = int(x.shape[0]), int(x.shape[1])
    n = int(w.shape[1])
    num_tiles = int(tile_table.shape[0])

    if out_buf is not None:
        out = out_buf.view(-1)[: rows * n].view(rows, n)
    else:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    if num_tiles == 0 or rows == 0:
        return out

    # GA100 (128 SM, 164 KB SMEM/SM, cp.async):
    # - Large N (W_gate_up, N=4096, K=512): BN=128, BK=64, 8 warps, 3 stages
    # - Medium N (W_down, N=512, K=2048): BN=64, BK=64, 4 warps, 4 stages (8 N-tiles/expert for full 128-SM fill)
    if n >= 1024 and (n % 128 == 0) and (k % 64 == 0):
        bn, bk, num_warps, num_stages = 128, 64, 8, 3
    elif n >= 64 and (n % 64 == 0) and (k % 64 == 0):
        bn, bk, num_warps, num_stages = 64, 64, 4, 4
    else:
        bn = 64 if n >= 64 else 32
        bk = 64 if k >= 64 else 32
        num_warps, num_stages = 4, 2
        if (n % bn != 0) or (k % bk != 0):
            raise ValueError(f"grouped_mm_sm80 requires N%BN==0 and K%BK==0, got N={n}, K={k}, BN={bn}, BK={bk}")

    grid = (num_tiles * (n // bn),)
    _grouped_gemm_sm80_kernel[grid](
        x,
        w,
        out,
        tile_table,
        num_tiles,
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=4,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused SwiGLU7 + ConvRot Hadamard-256 (eliminates `hidden` HBM round-trip)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_swiglu7_hadamard256_kernel(
    GU_ptr,
    H_ptr,
    Out_ptr,
    M,
    D: tl.constexpr,
    BM: tl.constexpr,
):
    """Fused MAGI-2 clamped SwiGLU7 + 256-dim Hadamard rotation: GU [M, 2*D] -> Out [M, D] bf16."""
    pid_m = tl.program_id(0)
    pid_gn = tl.program_id(1)  # (D // 256) * 4, n_blk innermost for L2 reuse of 64 KB GU tile
    g = pid_gn // 4
    n_blk = pid_gn % 4

    rm = pid_m * BM + tl.arange(0, BM)
    mask_m = rm < M
    rm64 = rm.to(tl.int64)
    rn = n_blk * 64 + tl.arange(0, 64)

    acc = tl.zeros((BM, 64), dtype=tl.float32)
    for k_blk in tl.static_range(4):
        rk = k_blk * 64 + tl.arange(0, 64)
        col = g * 256 + rk
        gate = tl.load(GU_ptr + rm64[:, None] * (2 * D) + col[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        up = tl.load(GU_ptr + rm64[:, None] * (2 * D) + (D + col[None, :]), mask=mask_m[:, None], other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        h = (gate * tl.sigmoid(1.702 * gate) * (up + 1.0)).to(tl.bfloat16)
        h_mat = tl.load(H_ptr + rk[:, None] * 256 + rn[None, :])
        acc = tl.dot(h, h_mat, acc)

    out_col = g * 256 + rn
    tl.store(Out_ptr + rm64[:, None] * D + out_col[None, :], acc.to(tl.bfloat16), mask=mask_m[:, None])


def fused_swiglu7_hadamard_triton(
    gu_out: Tensor,
    rot_size: int = 256,
    out_buf: Tensor | None = None,
) -> Tensor:
    """Compute rotate_groups(swiglu7(gu_out), rot_size) in a single fused kernel (zero intermediate `hidden`)."""
    m, two_d = int(gu_out.shape[0]), int(gu_out.shape[1])
    d = two_d // 2
    if rot_size == 256 and (d % 256 == 0) and gu_out.is_cuda and gu_out.dtype == torch.bfloat16:
        if out_buf is not None:
            out = out_buf.view(-1)[: m * d].view(m, d)
        else:
            out = torch.empty((m, d), dtype=torch.bfloat16, device=gu_out.device)
        if m == 0:
            return out
        h256 = get_hadamard(256, gu_out.device)
        bm = 64
        grid = (triton.cdiv(m, bm), (d // 256) * 4)
        _fused_swiglu7_hadamard256_kernel[grid](
            gu_out,
            h256,
            out,
            m,
            D=d,
            BM=bm,
            num_warps=4,
            num_stages=2,
        )
        return out

    # Fallback for non-256 rotation
    g, u = gu_out.chunk(2, dim=-1)
    gf, uf = g.float().clamp(max=7.0), u.float().clamp(-7.0, 7.0)
    h = (gf * torch.sigmoid(1.702 * gf) * (uf + 1.0)).to(gu_out.dtype)
    if rot_size:
        h_mat = get_hadamard(rot_size, gu_out.device).to(h.dtype)
        return (h.reshape(m, d // rot_size, rot_size) @ h_mat).reshape(m, d).contiguous()
    return h


# ---------------------------------------------------------------------------
# 4. Zero-alloc BF16 -> FP32 weighted scatter-add (eliminates 3.7 GiB spikes)
# ---------------------------------------------------------------------------


@triton.jit
def _weighted_scatter_add_kernel(
    Src_ptr,
    Toks_ptr,
    Wts_ptr,
    Dst_ptr,
    N_ROWS,
    D: tl.constexpr,
    DST_STRIDE_ROW: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Dst[Toks[r], :] += Src[r, :].fp32 * Wts[r].fp32 with zero FP32 temp buffers."""
    r = tl.program_id(0)
    if r >= N_ROWS:
        return
    c_blk = tl.program_id(1)
    cols = c_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D

    tok = tl.load(Toks_ptr + r).to(tl.int64)
    w = tl.load(Wts_ptr + r).to(tl.float32)
    val = tl.load(Src_ptr + r.to(tl.int64) * D + cols, mask=mask, other=0.0).to(tl.float32) * w
    tl.atomic_add(Dst_ptr + tok * DST_STRIDE_ROW + cols, val, mask=mask)


def weighted_scatter_add_triton(src_bf16: Tensor, toks: Tensor, wts: Tensor, dst_fp32_head_view: Tensor) -> None:
    """In-place `dst_fp32_head_view[toks] += src_bf16.float() * wts[:, None]` with zero FP32 temp allocation.

    `dst_fp32_head_view` is `out[:, h]` of shape `[S, d]` with row stride `lH * d`.
    """
    n_rows, d = int(src_bf16.shape[0]), int(src_bf16.shape[1])
    if n_rows == 0:
        return
    dst_stride_row = int(dst_fp32_head_view.stride(0))
    block_d = 256 if d >= 256 else 128
    grid = (n_rows, triton.cdiv(d, block_d))
    _weighted_scatter_add_kernel[grid](
        src_bf16.contiguous(),
        toks.contiguous(),
        wts.contiguous(),
        dst_fp32_head_view,
        n_rows,
        D=d,
        DST_STRIDE_ROW=dst_stride_row,
        BLOCK_D=block_d,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 5. Fused 4-stream mHC: 20-step Sinkhorn-Knopp in registers + single-pass pre/post
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_sinkhorn20_logits_n4_kernel(
    H_ptr,
    PreW_ptr,
    PostW_ptr,
    Res_ptr,
    T,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Compute (pre_w [T,4] bf16, h_post [T,4] bf16, h_res [T,4,4] bf16) from H [T,24] fp32 in ONE kernel.

    Runs all 20 Sinkhorn-Knopp iterations on the 4x4 matrix purely in 16 vector registers (zero HBM traffic).
    Matches official HyperConnection.pre bit-for-bit including BF16 rounding of pre/post/res.
    """
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = t < T
    base = t.to(tl.int64) * 24

    # pre [0..3] and post [4..7]
    p0 = tl.sigmoid(tl.load(H_ptr + base + 0, mask=mask, other=0.0)).to(tl.bfloat16)
    p1 = tl.sigmoid(tl.load(H_ptr + base + 1, mask=mask, other=0.0)).to(tl.bfloat16)
    p2 = tl.sigmoid(tl.load(H_ptr + base + 2, mask=mask, other=0.0)).to(tl.bfloat16)
    p3 = tl.sigmoid(tl.load(H_ptr + base + 3, mask=mask, other=0.0)).to(tl.bfloat16)

    q0 = (2.0 * tl.sigmoid(tl.load(H_ptr + base + 4, mask=mask, other=0.0))).to(tl.bfloat16)
    q1 = (2.0 * tl.sigmoid(tl.load(H_ptr + base + 5, mask=mask, other=0.0))).to(tl.bfloat16)
    q2 = (2.0 * tl.sigmoid(tl.load(H_ptr + base + 6, mask=mask, other=0.0))).to(tl.bfloat16)
    q3 = (2.0 * tl.sigmoid(tl.load(H_ptr + base + 7, mask=mask, other=0.0))).to(tl.bfloat16)

    b4 = t.to(tl.int64) * 4
    tl.store(PreW_ptr + b4 + 0, p0, mask=mask)
    tl.store(PreW_ptr + b4 + 1, p1, mask=mask)
    tl.store(PreW_ptr + b4 + 2, p2, mask=mask)
    tl.store(PreW_ptr + b4 + 3, p3, mask=mask)
    tl.store(PostW_ptr + b4 + 0, q0, mask=mask)
    tl.store(PostW_ptr + b4 + 1, q1, mask=mask)
    tl.store(PostW_ptr + b4 + 2, q2, mask=mask)
    tl.store(PostW_ptr + b4 + 3, q3, mask=mask)

    # res [8..23] -> 4x4 row-softmax + eps (explicit FP32 scalar avoids Python float -> FP64 promotion)
    eps = tl.full([], EPS, tl.float32)
    r00 = tl.load(H_ptr + base + 8, mask=mask, other=0.0)
    r01 = tl.load(H_ptr + base + 9, mask=mask, other=0.0)
    r02 = tl.load(H_ptr + base + 10, mask=mask, other=0.0)
    r03 = tl.load(H_ptr + base + 11, mask=mask, other=0.0)
    mx0 = tl.maximum(tl.maximum(r00, r01), tl.maximum(r02, r03))
    m00 = tl.exp(r00 - mx0)
    m01 = tl.exp(r01 - mx0)
    m02 = tl.exp(r02 - mx0)
    m03 = tl.exp(r03 - mx0)
    s0 = m00 + m01 + m02 + m03
    m00 = m00 / s0 + eps
    m01 = m01 / s0 + eps
    m02 = m02 / s0 + eps
    m03 = m03 / s0 + eps

    r10 = tl.load(H_ptr + base + 12, mask=mask, other=0.0)
    r11 = tl.load(H_ptr + base + 13, mask=mask, other=0.0)
    r12 = tl.load(H_ptr + base + 14, mask=mask, other=0.0)
    r13 = tl.load(H_ptr + base + 15, mask=mask, other=0.0)
    mx1 = tl.maximum(tl.maximum(r10, r11), tl.maximum(r12, r13))
    m10 = tl.exp(r10 - mx1)
    m11 = tl.exp(r11 - mx1)
    m12 = tl.exp(r12 - mx1)
    m13 = tl.exp(r13 - mx1)
    s1 = m10 + m11 + m12 + m13
    m10 = m10 / s1 + eps
    m11 = m11 / s1 + eps
    m12 = m12 / s1 + eps
    m13 = m13 / s1 + eps

    r20 = tl.load(H_ptr + base + 16, mask=mask, other=0.0)
    r21 = tl.load(H_ptr + base + 17, mask=mask, other=0.0)
    r22 = tl.load(H_ptr + base + 18, mask=mask, other=0.0)
    r23 = tl.load(H_ptr + base + 19, mask=mask, other=0.0)
    mx2 = tl.maximum(tl.maximum(r20, r21), tl.maximum(r22, r23))
    m20 = tl.exp(r20 - mx2)
    m21 = tl.exp(r21 - mx2)
    m22 = tl.exp(r22 - mx2)
    m23 = tl.exp(r23 - mx2)
    s2 = m20 + m21 + m22 + m23
    m20 = m20 / s2 + eps
    m21 = m21 / s2 + eps
    m22 = m22 / s2 + eps
    m23 = m23 / s2 + eps

    r30 = tl.load(H_ptr + base + 20, mask=mask, other=0.0)
    r31 = tl.load(H_ptr + base + 21, mask=mask, other=0.0)
    r32 = tl.load(H_ptr + base + 22, mask=mask, other=0.0)
    r33 = tl.load(H_ptr + base + 23, mask=mask, other=0.0)
    mx3 = tl.maximum(tl.maximum(r30, r31), tl.maximum(r32, r33))
    m30 = tl.exp(r30 - mx3)
    m31 = tl.exp(r31 - mx3)
    m32 = tl.exp(r32 - mx3)
    m33 = tl.exp(r33 - mx3)
    s3 = m30 + m31 + m32 + m33
    m30 = m30 / s3 + eps
    m31 = m31 / s3 + eps
    m32 = m32 / s3 + eps
    m33 = m33 / s3 + eps

    # 20 Sinkhorn-Knopp iterations purely in registers
    for _ in tl.static_range(20):
        # Column normalize (dim=-2)
        c0 = m00 + m10 + m20 + m30 + eps
        c1 = m01 + m11 + m21 + m31 + eps
        c2 = m02 + m12 + m22 + m32 + eps
        c3 = m03 + m13 + m23 + m33 + eps
        m00 = m00 / c0
        m10 = m10 / c0
        m20 = m20 / c0
        m30 = m30 / c0
        m01 = m01 / c1
        m11 = m11 / c1
        m21 = m21 / c1
        m31 = m31 / c1
        m02 = m02 / c2
        m12 = m12 / c2
        m22 = m22 / c2
        m32 = m32 / c2
        m03 = m03 / c3
        m13 = m13 / c3
        m23 = m23 / c3
        m33 = m33 / c3

        # Row normalize (dim=-1)
        rs0 = m00 + m01 + m02 + m03 + eps
        rs1 = m10 + m11 + m12 + m13 + eps
        rs2 = m20 + m21 + m22 + m23 + eps
        rs3 = m30 + m31 + m32 + m33 + eps
        m00 = m00 / rs0
        m01 = m01 / rs0
        m02 = m02 / rs0
        m03 = m03 / rs0
        m10 = m10 / rs1
        m11 = m11 / rs1
        m12 = m12 / rs1
        m13 = m13 / rs1
        m20 = m20 / rs2
        m21 = m21 / rs2
        m22 = m22 / rs2
        m23 = m23 / rs2
        m30 = m30 / rs3
        m31 = m31 / rs3
        m32 = m32 / rs3
        m33 = m33 / rs3

    b16 = t.to(tl.int64) * 16
    tl.store(Res_ptr + b16 + 0, m00.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 1, m01.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 2, m02.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 3, m03.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 4, m10.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 5, m11.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 6, m12.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 7, m13.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 8, m20.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 9, m21.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 10, m22.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 11, m23.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 12, m30.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 13, m31.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 14, m32.to(tl.bfloat16), mask=mask)
    tl.store(Res_ptr + b16 + 15, m33.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_pre_mix_n4_kernel(
    S_ptr,
    PreW_ptr,
    Out_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """mixed[t, c] = sum_{i=0..3} pre_w[t, i] * s[t, i, c] (zero FP32 stream allocation)."""
    t = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1)
    cols = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < C

    p0 = tl.load(PreW_ptr + t * 4 + 0).to(tl.float32)
    p1 = tl.load(PreW_ptr + t * 4 + 1).to(tl.float32)
    p2 = tl.load(PreW_ptr + t * 4 + 2).to(tl.float32)
    p3 = tl.load(PreW_ptr + t * 4 + 3).to(tl.float32)

    s_base = S_ptr + t * (4 * C)
    v0 = tl.load(s_base + 0 * C + cols, mask=mask, other=0.0).to(tl.float32)
    v1 = tl.load(s_base + 1 * C + cols, mask=mask, other=0.0).to(tl.float32)
    v2 = tl.load(s_base + 2 * C + cols, mask=mask, other=0.0).to(tl.float32)
    v3 = tl.load(s_base + 3 * C + cols, mask=mask, other=0.0).to(tl.float32)

    mixed = p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3
    tl.store(Out_ptr + t * C + cols, mixed.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_post_fused_n4_kernel(
    S_ptr,
    BranchOut_ptr,
    PostW_ptr,
    Res_ptr,
    OutS_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """OutS[t, i, c] = sum_{j=0..3} Res[t, i, j] * S[t, j, c] + PostW[t, i] * BranchOut[t, c]."""
    t = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1)
    cols = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < C

    s_base = S_ptr + t * (4 * C)
    s0 = tl.load(s_base + 0 * C + cols, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * C + cols, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * C + cols, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_base + 3 * C + cols, mask=mask, other=0.0).to(tl.float32)
    bo = tl.load(BranchOut_ptr + t * C + cols, mask=mask, other=0.0).to(tl.float32)

    b4 = t * 4
    hp0 = tl.load(PostW_ptr + b4 + 0).to(tl.float32)
    hp1 = tl.load(PostW_ptr + b4 + 1).to(tl.float32)
    hp2 = tl.load(PostW_ptr + b4 + 2).to(tl.float32)
    hp3 = tl.load(PostW_ptr + b4 + 3).to(tl.float32)

    b16 = t * 16
    r00 = tl.load(Res_ptr + b16 + 0).to(tl.float32)
    r01 = tl.load(Res_ptr + b16 + 1).to(tl.float32)
    r02 = tl.load(Res_ptr + b16 + 2).to(tl.float32)
    r03 = tl.load(Res_ptr + b16 + 3).to(tl.float32)
    r10 = tl.load(Res_ptr + b16 + 4).to(tl.float32)
    r11 = tl.load(Res_ptr + b16 + 5).to(tl.float32)
    r12 = tl.load(Res_ptr + b16 + 6).to(tl.float32)
    r13 = tl.load(Res_ptr + b16 + 7).to(tl.float32)
    r20 = tl.load(Res_ptr + b16 + 8).to(tl.float32)
    r21 = tl.load(Res_ptr + b16 + 9).to(tl.float32)
    r22 = tl.load(Res_ptr + b16 + 10).to(tl.float32)
    r23 = tl.load(Res_ptr + b16 + 11).to(tl.float32)
    r30 = tl.load(Res_ptr + b16 + 12).to(tl.float32)
    r31 = tl.load(Res_ptr + b16 + 13).to(tl.float32)
    r32 = tl.load(Res_ptr + b16 + 14).to(tl.float32)
    r33 = tl.load(Res_ptr + b16 + 15).to(tl.float32)

    o_base = OutS_ptr + t * (4 * C)
    tl.store(o_base + 0 * C + cols, (r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + hp0 * bo).to(tl.bfloat16), mask=mask)
    tl.store(o_base + 1 * C + cols, (r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + hp1 * bo).to(tl.bfloat16), mask=mask)
    tl.store(o_base + 2 * C + cols, (r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + hp2 * bo).to(tl.bfloat16), mask=mask)
    tl.store(o_base + 3 * C + cols, (r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + hp3 * bo).to(tl.bfloat16), mask=mask)


def fused_hyper_pre_sm80(self, s: Tensor, ctx, chunk: int = 4096) -> tuple[Tensor, Tensor, Tensor]:
    """Drop-in fused SM80 replacement for HyperConnection.pre (n=4, bf16):
    - Keeps the tiny RMSNorm+proj chunked (caps FP32 x to 384 MiB),
    - Runs 20-step Sinkhorn purely in registers in ONE Triton kernel,
    - Computes stream mix in ONE single-pass Triton kernel (zero FP32 stream spike).
    """
    from inference.model.magi2 import rms_norm  # type: ignore

    if self.n != 4 or not s.is_cuda or s.dtype != torch.bfloat16:
        # Generic fallback
        t_len, n, c = s.shape[0], self.n, s.shape[-1]
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(t_len, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    t_len, c = int(s.shape[0]), int(s.shape[-1])
    if t_len == 0:
        return (
            torch.empty((0, 4), dtype=torch.bfloat16, device=s.device),
            torch.empty((0, 4, 4), dtype=torch.bfloat16, device=s.device),
            torch.empty((0, c), dtype=torch.bfloat16, device=s.device),
        )
    s_c = s.contiguous()
    sizes = list(ctx.sizes)
    num_mod = len(sizes)

    h_all = torch.empty((t_len, 24), dtype=torch.float32, device=s.device)
    c_mod8_ok = (c % 8) == 0
    use_cpp = (
        sm80_ext.get_lib() is not None
        and (4 * c) % 64 == 0
        and c_mod8_ok
        and hasattr(self, "_sm80_w_hi")
        and self._sm80_w_hi is not None
    )
    if use_cpp:
        # 1-pass zero-spill SM80 cp.async + 2-part BF16-TC mma.sync.m16n8k16 + sum_sq (~0.49 ms, 0 extra VRAM!)
        s_flat = s_c.view(t_len, 4 * c)
        w_hi_all: Tensor = self._sm80_w_hi
        w_lo_all: Tensor = self._sm80_w_lo
        bias_f = self.bias.contiguous()
        if w_hi_all.shape[0] == 1:
            sm80_ext.mhc_rmsnorm_proj_cpp(s_flat, w_hi_all[0], w_lo_all[0], bias_f, h_all)
        else:
            offset = 0
            for j, sz in enumerate(sizes):
                if sz <= 0:
                    continue
                st, en = offset, offset + sz
                sm80_ext.mhc_rmsnorm_proj_cpp(s_flat[st:en], w_hi_all[j], w_lo_all[j], bias_f, h_all[st:en])
                offset = en
    else:
        # Chunked RMSNorm + linear projection to [T, 24] FP32 (keeps peak FP32 scratch <= 384 MiB)
        offset = 0
        for j, sz in enumerate(sizes):
            if sz <= 0:
                continue
            for c0 in range(0, sz, chunk):
                c1 = min(c0 + chunk, sz)
                cnt = c1 - c0
                st, en = offset + c0, offset + c1
                sub_sizes = [cnt if k == j else 0 for k in range(num_mod)]
                x_f = rms_norm(s_c[st:en].flatten(1), None, [], 1e-6, torch.float32)
                h_all[st:en] = self.proj(x_f, sub_sizes) + self.bias
                del x_f
            offset += sz

    lib = sm80_ext.get_lib()
    if lib is not None and c_mod8_ok:
        pre_w, h_post, h_res = sm80_ext.mhc_sinkhorn20_n4_cpp(h_all, self.EPS)
        del h_all
        mixed = sm80_ext.mhc_pre_mix_n4_cpp(s_c, pre_w)
    else:
        pre_w = torch.empty((t_len, 4), dtype=torch.bfloat16, device=s.device)
        h_post = torch.empty((t_len, 4), dtype=torch.bfloat16, device=s.device)
        h_res = torch.empty((t_len, 4, 4), dtype=torch.bfloat16, device=s.device)
        _mhc_sinkhorn20_logits_n4_kernel[(triton.cdiv(t_len, 64),)](
            h_all, pre_w, h_post, h_res, t_len, EPS=self.EPS, BLOCK_T=64, num_warps=4
        )
        del h_all

        mixed = torch.empty((t_len, c), dtype=torch.bfloat16, device=s.device)
        block_c = 256
        _mhc_pre_mix_n4_kernel[(t_len, triton.cdiv(c, block_c))](
            s_c, pre_w, mixed, C=c, BLOCK_C=block_c, num_warps=4
        )
    return h_post, h_res, mixed


def fused_rms_norm_sm80(self, x: Tensor, sizes: list[int]) -> Tensor:
    """Drop-in zero-spill SM80 C++ RMSNorm for 2D BF16 tensors (eliminates repeat_interleave FP32 spikes)."""
    from inference.model.magi2 import rms_norm  # type: ignore

    out_dt = self.out_dtype or x.dtype
    if (
        sm80_ext.get_lib() is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and out_dt == torch.bfloat16
        and x.ndim == 2
        and (x.shape[1] % 8 == 0)
    ):
        return sm80_ext.rms_norm_modality_cpp(x.contiguous(), self.weight.contiguous(), sizes, self.eps)
    return rms_norm(x, self.weight, sizes, self.eps, out_dt)


def fused_hyper_post_sm80(s: Tensor, out: Tensor, h_post: Tensor, h_res: Tensor) -> Tensor:
    """Drop-in fused SM80 replacement for HyperConnection.post (n=4, bf16, zero FP32 stream allocation)."""
    if s.shape[1] != 4 or not s.is_cuda or s.dtype != torch.bfloat16:
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)
    t_len, _, c = s.shape
    lib = sm80_ext.get_lib()
    if lib is not None and (c % 8 == 0):
        s_c = s.contiguous()
        if t_len == 0:
            return s_c
        return sm80_ext.mhc_post_n4_inplace_cpp(
            s_c, out.contiguous(), h_post.contiguous(), h_res.contiguous()
        )
    out_s = torch.empty_like(s)
    if t_len == 0:
        return out_s
    block_c = 256
    _mhc_post_fused_n4_kernel[(t_len, triton.cdiv(c, block_c))](
        s.contiguous(),
        out.contiguous(),
        h_post.contiguous(),
        h_res.contiguous(),
        out_s,
        C=c,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out_s


# ---------------------------------------------------------------------------
# 6. Single-pass Triton apply_rope
# ---------------------------------------------------------------------------


@triton.jit
def _apply_rope_kernel(
    X_ptr,
    Rope_ptr,
    Out_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    TAIL_LEN: tl.constexpr,
):
    """Rotate x [S, H, D] bf16 by rope [S, 2*HALF] fp32 ([sin | cos]) in one pass."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)

    r_base = Rope_ptr + row * ROPE_DIM
    i = tl.arange(0, HALF)
    sin = tl.load(r_base + i).to(tl.float32)
    cos = tl.load(r_base + HALF + i).to(tl.float32)

    xh_off = (row * H + head) * D
    x1 = tl.load(X_ptr + xh_off + i).to(tl.float32)
    x2 = tl.load(X_ptr + xh_off + HALF + i).to(tl.float32)

    y1 = (x1 * cos - x2 * sin).to(tl.bfloat16)
    y2 = (x2 * cos + x1 * sin).to(tl.bfloat16)
    tl.store(Out_ptr + xh_off + i, y1)
    tl.store(Out_ptr + xh_off + HALF + i, y2)

    if HAS_TAIL:
        j = 2 * HALF + tl.arange(0, TAIL_LEN)
        rest = tl.load(X_ptr + xh_off + j)
        tl.store(Out_ptr + xh_off + j, rest.to(tl.bfloat16))


def apply_rope_triton(x: Tensor, rope: Tensor) -> Tensor:
    """Single-pass Triton replacement for official `apply_rope(x, rope)`."""
    if not x.is_cuda or x.ndim != 3:
        half = rope.shape[-1] // 2
        sin, cos = rope.float()[:, None].tensor_split(2, -1)
        x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()

    rows, h, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if rows == 0 or h == 0:
        return torch.empty((rows, h, d), dtype=torch.bfloat16, device=x.device)
    rope_dim = int(rope.shape[-1])
    half = rope_dim // 2
    tail = d - 2 * half
    if (half & (half - 1)) != 0 or (tail > 0 and (tail & (tail - 1)) != 0):
        sin, cos = rope.float()[:, None].tensor_split(2, -1)
        x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()

    out = torch.empty((rows, h, d), dtype=torch.bfloat16, device=x.device)
    _apply_rope_kernel[(rows, h)](
        x.contiguous(),
        rope.contiguous(),
        out,
        H=h,
        D=d,
        HALF=half,
        ROPE_DIM=rope_dim,
        HAS_TAIL=(tail > 0),
        TAIL_LEN=max(1, tail),
        num_warps=2,
    )
    return out
