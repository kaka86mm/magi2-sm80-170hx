"""Python ctypes wrapper for libmagi2_sm80.so (Zero-Spill SM80 CUDA C++ Kernels & Dual-Island A2A)."""

from __future__ import annotations

import ctypes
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


def dual_island_all_to_all(recv: Tensor, send: Tensor) -> bool:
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
    b_act = int(expert_ids.numel())
    n_dim = int(q_bank.shape[1])
    k_half = int(q_bank.shape[2])
    n_groups = int(sr_bank.shape[2])
    k_dim = k_half * 2
    if out_buf is not None:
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
    assert x.stride(1) == 1 and (d % 256 == 0)
    if out_buf is not None:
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
