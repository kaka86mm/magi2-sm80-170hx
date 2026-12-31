#!/usr/bin/env python3
"""Tier-1 Bit-Exactness & Microbenchmark Verification for libmagi2_sm80.so on CMP 170HX."""
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from magi2_4gpu import sm80_ext
from magi2_4gpu.kernels_sm80 import (
    build_tile_table_bm64_fast,
    build_tile_table_fast,
    fused_swiglu7_hadamard_triton,
    get_hadamard,
    grouped_mm_sm80,
    unpack_w4a8_indexed_triton,
    weighted_scatter_add_triton,
)


def _tile_table_bm64_ref(counts, bm=64):
    """NumPy reference for build_tile_table_bm64_fast (columns: start, end, expert)."""
    arr = np.asarray(counts, dtype=np.int32)
    nz = arr > 0
    nz_counts = arr[nz]
    if nz_counts.size == 0:
        return np.empty((0, 3), dtype=np.int32)
    nz_experts = np.nonzero(nz)[0].astype(np.int32)
    ends = np.cumsum(nz_counts, dtype=np.int32)
    starts = ends - nz_counts
    n_tiles = (nz_counts + bm - 1) // bm
    total_tiles = int(n_tiles.sum())
    e_rep = np.repeat(nz_experts, n_tiles)
    end_rep = np.repeat(ends, n_tiles)
    start_base = np.repeat(starts, n_tiles)
    cum_t = np.cumsum(n_tiles, dtype=np.int32)
    tile_in_e = np.arange(total_tiles, dtype=np.int32) - np.repeat(cum_t - n_tiles, n_tiles)
    start_rep = start_base + tile_in_e * bm
    return np.stack((start_rep, end_rep, e_rep), axis=1).astype(np.int32)


def _sage_fp32_ref(q, k, v, sinks, sm_scale):
    """Exact FP32 attention reference with learnable per-head sink logit."""
    hq, valid, d = q.shape
    hkv = k.shape[0]
    repeat = hq // hkv
    out = torch.empty((valid, hq, d), dtype=torch.float32, device=q.device)
    for h in range(hq):
        kv_h = h // repeat
        qh = q[h].float()
        scores = (qh @ k[kv_h].float().t()) * sm_scale
        sink_logit = sinks[h].expand(valid)
        logits = torch.cat([scores, sink_logit[:, None]], dim=-1)
        probs = torch.softmax(logits, dim=-1)
        p_key = probs[:, :valid]
        out[:, h, :] = p_key @ v[kv_h].float()
    return out


def _plan_v2_ref(counts, base, lo, hi, bm, slice_off, slice_cap, max_tiles):
    """Exact CPU reference for moe_build_batch_plan_gpu_v2 (0-based slice rows, BM=bm)."""
    sub = counts[lo:hi]
    total = sum(sub)
    abs_batch_start = sum(counts[:lo])
    e_ids_ref = np.arange(base + lo, base + hi, dtype=np.int32)
    s0 = max(0, int(slice_off))
    s1 = min(total, int(slice_off) + int(slice_cap))
    slice_rows = max(0, s1 - s0)
    abs_tok_off = abs_batch_start + int(slice_off)
    entries = []
    cursor = 0
    slice_cursor = 0
    for local_e, c in enumerate(sub):
        e_lo, e_hi = cursor, cursor + c
        cursor = e_hi
        ov_lo, ov_hi = max(e_lo, s0), min(e_hi, s1)
        sc = max(0, ov_hi - ov_lo)
        if sc > 0:
            r_start = slice_cursor
            r_end = slice_cursor + sc
            slice_cursor = r_end
            m0 = r_start
            while m0 < r_end:
                entries.append((m0, min(m0 + bm, r_end), local_e))
                m0 += bm
    tab = np.asarray(entries, dtype=np.int32).reshape(-1, 3) if entries else np.empty((0, 3), dtype=np.int32)
    num_tiles = min(int(tab.shape[0]), int(max_tiles))
    return e_ids_ref, tab[:num_tiles], num_tiles, np.array([abs_tok_off, slice_rows], dtype=np.int32)


def _sage_sparse_fp32_ref(q, k, v, sinks, sm_scale, top_p, local_radius, protected_tail):
    """Exact block-masked FP32 attention reference matching the SpargeAttn block-mask rule."""
    import math as _math

    hq, valid, d = q.shape
    hkv = k.shape[0]
    repeat = hq // hkv
    n_qblk = (valid + 127) // 128
    n_kblk = (valid + 63) // 64
    q_mean = torch.stack(
        [q[:, qb * 128:min((qb + 1) * 128, valid)].float().mean(1) for qb in range(n_qblk)], dim=1
    )
    k_mean = torch.stack(
        [k[:, kb * 64:min((kb + 1) * 64, valid)].float().mean(1) for kb in range(n_kblk)], dim=1
    )
    kb_idx = torch.arange(n_kblk, device=q.device)
    qb_idx = torch.arange(n_qblk, device=q.device)
    out = torch.empty((valid, hq, d), dtype=torch.float32, device=q.device)
    for h in range(hq):
        kv_h = h // repeat
        s_sc = torch.einsum("qd,kd->qk", q_mean[h], k_mean[kv_h]) * sm_scale
        mx = s_sc.max(dim=1, keepdim=True).values
        mn = s_sc.min(dim=1, keepdim=True).values
        sc = (s_sc - mx) * _math.log2(_math.e)
        min_sc = (mn - mx) * _math.log2(_math.e)
        keep = (
            (kb_idx[None, :] == n_kblk - 1)
            | ((kb_idx[None, :] >= 2 * qb_idx[:, None] - local_radius)
               & (kb_idx[None, :] <= 2 * qb_idx[:, None] + 1 + local_radius))
            | ((protected_tail > 0) & (kb_idx[None, :] * 64 + 63 >= valid - protected_tail))
        )
        w = torch.exp2(sc.clamp(min=-126.0))
        total_w = w.sum(dim=1, keepdim=True)
        mand_w = (w * keep).sum(dim=1, keepdim=True)
        if bool((mand_w < top_p * total_w).any().item()):
            lo = torch.full((n_qblk, 1), max(float(min_sc.min().item()), -126.0), device=q.device)
            hi = torch.zeros((n_qblk, 1), device=q.device)
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                kw = (w * (keep | (sc >= mid))).sum(dim=1, keepdim=True)
                take = kw >= top_p * total_w
                lo = torch.where(take, mid, lo)
                hi = torch.where(take, hi, mid)
            keep = keep | (sc >= lo)
        for qb in range(n_qblk):
            r0, r1 = qb * 128, min((qb + 1) * 128, valid)
            key_mask = torch.zeros((valid,), dtype=torch.bool, device=q.device)
            for kb in torch.nonzero(keep[qb], as_tuple=False).flatten().tolist():
                key_mask[kb * 64:min((kb + 1) * 64, valid)] = True
            qh = q[h, r0:r1].float()
            scores = (qh @ k[kv_h].float().t()) * sm_scale
            scores[:, ~key_mask] = -1e30
            logits = torch.cat([scores, sinks[h].expand(r1 - r0)[:, None]], dim=-1)
            probs = torch.softmax(logits, dim=-1)
            out[r0:r1, h, :] = probs[:, :valid] @ v[kv_h].float()
    return out


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


@torch.no_grad()
def main():
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    assert sm80_ext.get_lib() is not None, "libmagi2_sm80.so not loaded!"
    print(f"Testing libmagi2_sm80.so on {torch.cuda.get_device_name(dev)}", flush=True)

    # 1. unpack_w4a8_indexed
    lE, B, N, K = 64, 32, 4096, 512
    q = torch.randint(0, 256, (lE, N, K // 2), dtype=torch.uint8, device=dev)
    sr = torch.randn((lE, N, K // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    sc = torch.randn((lE, N), dtype=torch.float32, device=dev) * 0.02
    cb = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    ids = torch.randperm(lE, device=dev, dtype=torch.int32)[:B]
    out_tri = unpack_w4a8_indexed_triton(q, sr, sc, cb, ids, group_size=16)
    out_cpp = sm80_ext.unpack_w4a8_indexed_cpp(q, sr, sc, cb, ids)
    diff = (out_tri.float() - out_cpp.float()).abs().max().item()
    ms_tri = bench(lambda: unpack_w4a8_indexed_triton(q, sr, sc, cb, ids, group_size=16))
    ms_cpp = bench(lambda: sm80_ext.unpack_w4a8_indexed_cpp(q, sr, sc, cb, ids))
    print(f"[1] unpack_w4a8_indexed   : max_diff={diff:.6f} | tri={ms_tri:.3f}ms cpp={ms_cpp:.3f}ms ({ms_tri/ms_cpp:.2f}x)", flush=True)
    assert diff == 0.0, f"unpack diff {diff}"

    # 2. swiglu7_fwht256 & fwht256_strided
    M, D = 32320, 2048
    gu = torch.randn((M, 2 * D), dtype=torch.bfloat16, device=dev) * 2.0
    h_tri = fused_swiglu7_hadamard_triton(gu, rot_size=256)
    h_cpp = sm80_ext.swiglu7_fwht256_cpp(gu)
    # Also check against exact FP32 dense H256 on first 64 rows
    h256 = get_hadamard(256, dev).float()
    g0, u0 = gu[:64].chunk(2, dim=-1)
    h_ref = (g0.float().clamp(max=7.0) * torch.sigmoid(1.702 * g0.float().clamp(max=7.0)) * (u0.float().clamp(-7.0, 7.0) + 1.0)).bfloat16()
    ref_rot = (h_ref.float().reshape(64, D // 256, 256) @ h256).reshape(64, D).bfloat16()
    diff_ref = (h_cpp[:64].float() - ref_rot.float()).abs().max().item()
    ms_tri = bench(lambda: fused_swiglu7_hadamard_triton(gu, rot_size=256))
    ms_cpp = bench(lambda: sm80_ext.swiglu7_fwht256_cpp(gu))
    print(f"[2a] swiglu7_fwht256      : max_diff_ref={diff_ref:.6f} | tri={ms_tri:.3f}ms cpp={ms_cpp:.3f}ms ({ms_tri/ms_cpp:.2f}x)", flush=True)
    assert diff_ref <= 0.0625, f"swiglu7_fwht256 diff {diff_ref}"

    x_shd = torch.randn((32344, 4, 512), dtype=torch.bfloat16, device=dev)
    x_h = x_shd[:, 1]  # strided!
    rot_cpp = sm80_ext.fwht256_cpp(x_h)
    rot_ref = (x_h.float().reshape(32344, 2, 256) @ h256).reshape(32344, 512).bfloat16()
    diff_fw = (rot_cpp.float() - rot_ref.float()).abs().max().item()
    ms_fw = bench(lambda: sm80_ext.fwht256_cpp(x_h))
    print(f"[2b] fwht256_strided      : max_diff_ref={diff_fw:.6f} | cpp={ms_fw:.3f}ms", flush=True)
    assert diff_fw <= 0.0625

    # 3. 4-stream cuBLAS MoE GEMM (non-uniform realistic expert counts!)
    counts = [int(400 + (i * 197) % 1400) for i in range(32)]
    M_tot = sum(counts)
    tab, bm = build_tile_table_fast(counts, dev)
    for tag, n_d, k_d in [("MoE_GU(32e)", 4096, 512), ("MoE_DN(32e)", 512, 2048)]:
        xm = torch.randn((M_tot, k_d), dtype=torch.bfloat16, device=dev) * 0.2
        wm = torch.randn((32, n_d, k_d), dtype=torch.bfloat16, device=dev) * 0.2
        out_buf = torch.empty((M_tot, n_d), dtype=torch.bfloat16, device=dev)
        y_tri = grouped_mm_sm80(xm, wm, tab, bm)
        y_cpp = sm80_ext.moe_gemm_4stream_cpp(xm, wm, counts, out_buf=out_buf)
        d_mm = (y_tri.float() - y_cpp.float()).abs().max().item()
        ms_t = bench(lambda: grouped_mm_sm80(xm, wm, tab, bm, out_buf=out_buf), 3, 15)
        ms_c = bench(lambda: sm80_ext.moe_gemm_4stream_cpp(xm, wm, counts, out_buf=out_buf), 3, 15)
        tf_c = (2.0 * M_tot * n_d * k_d) / (ms_c * 1e-3) / 1e12
        print(f"[3] {tag:<22}: max_diff={d_mm:.6f} | tri={ms_t:.3f}ms cpp4s={ms_c:.3f}ms ({ms_t/ms_c:.2f}x, {tf_c:.1f} TF)", flush=True)
        assert d_mm <= 0.125

    # 4. gather_rows & weighted_scatter_add
    src_g = torch.randn((32344, 512), dtype=torch.bfloat16, device=dev)
    idx_g = torch.randint(0, 32344, (32320,), dtype=torch.int64, device=dev)
    g_ref = src_g.index_select(0, idx_g)
    g_buf = torch.empty((32320, 512), dtype=torch.bfloat16, device=dev)
    g_cpp = sm80_ext.gather_rows_cpp(src_g, idx_g, out_buf=g_buf)
    assert torch.equal(g_ref, g_cpp)
    ms_pt = bench(lambda: src_g.index_select(0, idx_g))
    ms_c = bench(lambda: sm80_ext.gather_rows_cpp(src_g, idx_g, out_buf=g_buf))
    print(f"[4a] gather_rows_u4       : bit-exact | pt={ms_pt:.3f}ms cpp={ms_c:.3f}ms ({ms_pt/ms_c:.2f}x)", flush=True)

    wts = torch.rand((32320,), dtype=torch.float32, device=dev)
    dst_tri = torch.zeros((32344, 4, 512), dtype=torch.float32, device=dev)
    dst_cpp = torch.zeros_like(dst_tri)
    weighted_scatter_add_triton(g_ref, idx_g, wts, dst_tri[:, 2])
    sm80_ext.weighted_scatter_add_cpp(g_ref, idx_g, wts, dst_cpp[:, 2])
    d_sc = (dst_tri - dst_cpp).abs().max().item()
    ms_st = bench(lambda: weighted_scatter_add_triton(g_ref, idx_g, wts, dst_tri[:, 2]))
    ms_sc = bench(lambda: sm80_ext.weighted_scatter_add_cpp(g_ref, idx_g, wts, dst_cpp[:, 2]))
    print(f"[4b] weighted_scatter_add : max_diff={d_sc:.6f} | tri={ms_st:.3f}ms cpp={ms_sc:.3f}ms ({ms_st/ms_sc:.2f}x)", flush=True)
    assert d_sc < 1e-4

    # 5. mhc_rmsnorm_proj (2-part BF16-TC vs FP32 reference)
    T_m, K_m = 8086, 24576
    s_in = torch.randn((T_m, K_m), dtype=torch.bfloat16, device=dev)
    w_fp32 = torch.randn((24, K_m), dtype=torch.float32, device=dev) * 0.02
    bias_m = torch.randn((24,), dtype=torch.float32, device=dev)
    w_hi, w_lo = sm80_ext.split_fp32_to_bf16_2part(w_fp32)
    h_out = torch.empty((T_m, 24), dtype=torch.float32, device=dev)
    sm80_ext.mhc_rmsnorm_proj_cpp(s_in, w_hi, w_lo, bias_m, h_out)
    # FP32 ref on first 256 rows
    s_f = s_in[:256].float()
    s_n = s_f * torch.rsqrt(s_f.pow(2).mean(-1, keepdim=True) + 1e-6)
    h_ref = s_n @ w_fp32.t() + bias_m
    d_mhc = (h_out[:256] - h_ref).abs().max().item()
    ms_mhc = bench(lambda: sm80_ext.mhc_rmsnorm_proj_cpp(s_in, w_hi, w_lo, bias_m, h_out))
    print(f"[5] mhc_rmsnorm_proj      : max_diff={d_mhc:.6f} | cpp={ms_mhc:.3f}ms (vs 4.10ms -> {4.10/ms_mhc:.1f}x)", flush=True)
    assert d_mhc < 2e-3, f"mhc diff {d_mhc}"

    # 6. rms_norm_modality (D=6144)
    xr = torch.randn((8086, 6144), dtype=torch.bfloat16, device=dev)
    wr = torch.randn((3 * 6144,), dtype=torch.float32, device=dev)
    sizes = [7200, 472, 414]
    y_cpp = sm80_ext.rms_norm_modality_cpp(xr, wr, sizes, 1e-6)
    t_f = xr.float()
    t_f = t_f * torch.rsqrt(t_f.pow(2).mean(-1, keepdim=True) + 1e-6)
    w_rep = wr.view(3, 6144).repeat_interleave(torch.tensor(sizes, device=dev), dim=0)
    y_ref = (t_f * w_rep).bfloat16()
    d_rms = (y_cpp.float() - y_ref.float()).abs().max().item()
    ms_rms = bench(lambda: sm80_ext.rms_norm_modality_cpp(xr, wr, sizes, 1e-6))
    print(f"[6] rms_norm_6144_mod     : max_diff={d_rms:.6f} | cpp={ms_rms:.3f}ms (vs 1.40ms -> {1.40/ms_rms:.1f}x)", flush=True)
    assert d_rms <= 0.0625

    # 7. qk_norm_invperm_rope_d128
    rows, Hq, D_h = 8086, 64, 128
    xq = torch.randn((rows, Hq, D_h), dtype=torch.bfloat16, device=dev)
    wq = torch.randn((3 * D_h,), dtype=torch.float32, device=dev)
    inv_perm = torch.randperm(rows, device=dev, dtype=torch.int64)
    rope = torch.randn((rows, 96), dtype=torch.float32, device=dev)  # test non-full rope_dim=96 (half=48)!
    y_cpp = sm80_ext.qk_norm_invperm_rope_cpp(xq, wq, inv_perm, rope, sizes, 1e-6)
    # Reference
    qf = xq.float()
    qf = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-6)
    wq_rep = wq.view(3, D_h).repeat_interleave(torch.tensor(sizes, device=dev), dim=0).view(rows, 1, D_h)
    qn = (qf * wq_rep)[inv_perm]
    half = rope.shape[-1] // 2
    sn, cs = rope[:, None, :half], rope[:, None, half:]
    y_ref = torch.cat([qn[..., :half] * cs - qn[..., half:2*half] * sn,
                       qn[..., half:2*half] * cs + qn[..., :half] * sn,
                       qn[..., 2*half:]], dim=-1).bfloat16()
    d_qk = (y_cpp.float() - y_ref.float()).abs().max().item()
    ms_qk = bench(lambda: sm80_ext.qk_norm_invperm_rope_cpp(xq, wq, inv_perm, rope, sizes, 1e-6))
    print(f"[7] qk_norm_invperm_rope  : max_diff={d_qk:.6f} | cpp={ms_qk:.3f}ms (vs 1.65ms -> {1.65/ms_qk:.1f}x)", flush=True)
    assert d_qk <= 0.0625

    # 8. pack_qkv_s2h + unpack_qkv_hnd + flash_sink_rescale + h2s_perm_sigmoid_gate
    xk = torch.randn((rows, 8, D_h), dtype=torch.bfloat16, device=dev)
    xv_mod = torch.randn((rows, 8, D_h), dtype=torch.bfloat16, device=dev)
    send = torch.empty((4, rows, 20, D_h), dtype=torch.bfloat16, device=dev)
    sm80_ext.pack_qkv_s2h_cpp(xq, xk, xv_mod, inv_perm, send)
    ref_send = torch.cat([
        xq.view(rows, 4, 16, D_h).transpose(0, 1),
        xk.view(rows, 4, 2, D_h).transpose(0, 1),
        xv_mod[inv_perm].view(rows, 4, 2, D_h).transpose(0, 1),
    ], dim=2).contiguous()
    assert torch.equal(send, ref_send), "pack_qkv_s2h mismatch!"
    recv = send.reshape(4 * rows, 20, D_h)
    valid = 4 * rows - 10
    qh, kh, vh = sm80_ext.unpack_qkv_hnd_cpp(recv, valid, 16, 2, D_h)
    assert torch.equal(qh, recv[:valid, :16].transpose(0, 1))
    assert torch.equal(kh, recv[:valid, 16:18].transpose(0, 1))
    assert torch.equal(vh, recv[:valid, 18:20].transpose(0, 1))
    qs, ks, vs = sm80_ext.unpack_qkv_shd_cpp(recv, 4 * rows, 16, 2, D_h)
    assert torch.equal(qs, recv[:, :16]) and torch.equal(ks, recv[:, 16:18]) and torch.equal(vs, recv[:, 18:20])

    # flash_sink_rescale
    yh = torch.randn((8, valid, D_h), dtype=torch.bfloat16, device=dev)
    lse = torch.randn((8, valid), dtype=torch.float32, device=dev)
    sinks = torch.randn((8,), dtype=torch.float32, device=dev)
    out_shd = torch.zeros((4 * rows, 16, D_h), dtype=torch.bfloat16, device=dev)
    sm80_ext.flash_sink_rescale_cpp(yh, lse, sinks, out_shd, lo=8)
    ref_y = (yh.float() * torch.sigmoid(lse - sinks[:, None])[..., None]).transpose(0, 1).bfloat16()
    d_fs = (out_shd[:valid, 8:16].float() - ref_y.float()).abs().max().item()
    ms_fs = bench(lambda: sm80_ext.flash_sink_rescale_cpp(yh, lse, sinks, out_shd, lo=8))
    print(f"[8a] flash_sink_rescale   : max_diff={d_fs:.6f} | cpp={ms_fs:.3f}ms", flush=True)
    assert d_fs <= 0.03125

    # h2s_perm_sigmoid_gate
    recv_o = torch.randn((4, rows, 16, D_h), dtype=torch.bfloat16, device=dev)
    perm = torch.argsort(inv_perm)
    gate_f = torch.randn((rows, 64), dtype=torch.float32, device=dev)
    out_g = sm80_ext.h2s_perm_sigmoid_gate_cpp(recv_o, perm, gate_f)
    ref_o = recv_o.transpose(0, 1).reshape(rows, 64, D_h)
    ref_g = (ref_o[perm].float() * torch.sigmoid(gate_f)[..., None]).flatten(1).bfloat16()
    d_hg = (out_g.float() - ref_g.float()).abs().max().item()
    ms_hg = bench(lambda: sm80_ext.h2s_perm_sigmoid_gate_cpp(recv_o, perm, gate_f))
    print(f"[8b] h2s_perm_sigmoid_gate: max_diff={d_hg:.6f} | cpp={ms_hg:.3f}ms (vs 0.92ms -> {0.92/ms_hg:.1f}x)", flush=True)
    assert d_hg <= 0.03125

    # 9. Exact 3-part BF16-TC MoE Router + 1-warp Top-8 (E=128 and E=256!)
    for E_r in (128, 256):
        S_r, lH_r, D_r = 32344, 4, 512
        xr_in = torch.randn((S_r, lH_r, D_r), dtype=torch.bfloat16, device=dev)
        gr_w = torch.randn((lH_r, E_r, D_r), dtype=torch.float32, device=dev) * 0.05
        rb_w = torch.randn((lH_r, E_r), dtype=torch.float32, device=dev) * 0.1
        wh, wm_, wl = sm80_ext.split_fp32_to_bf16_3part(gr_w)
        x_hsd_buf = torch.empty((lH_r, S_r, D_r), dtype=torch.bfloat16, device=dev)
        logits_buf = torch.empty((lH_r, S_r, E_r), dtype=torch.float32, device=dev)
        p_cpp, i_cpp = sm80_ext.moe_route_exact_cpp(xr_in, wh, wm_, wl, rb_w, 5.16, x_hsd_buf, logits_buf)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            scores_ref = torch.sigmoid(torch.einsum("shd,hed->hse", xr_in.float(), gr_w))
            biased_ref = scores_ref + rb_w.unsqueeze(1)
            i_ref = biased_ref.topk(8, dim=-1).indices
            p_ref = F.normalize(scores_ref.gather(-1, i_ref), p=1, dim=-1, eps=1e-12) * 5.16
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        exact_rate = (i_cpp == i_ref).float().mean().item() * 100.0
        p_diff = (p_cpp - p_ref).abs().max().item()
        ms_r_orig = bench(lambda: (torch.sigmoid(torch.einsum("shd,hed->hse", xr_in.float(), gr_w)) + rb_w.unsqueeze(1)).topk(8, dim=-1), 3, 10)
        ms_r_cpp = bench(lambda: sm80_ext.moe_route_exact_cpp(xr_in, wh, wm_, wl, rb_w, 5.16, x_hsd_buf, logits_buf), 3, 15)
        print(f"[9] moe_route_exact E={E_r} : top8_match={exact_rate:.4f}% probs_diff={p_diff:.6f} | orig={ms_r_orig:.3f}ms cpp={ms_r_cpp:.3f}ms ({ms_r_orig/ms_r_cpp:.2f}x)", flush=True)
        assert exact_rate >= 99.99, f"router E={E_r} match too low: {exact_rate}%"

    # 10. Fused strided QKV norm/RoPE/pack S2H chunk + chunked H2S perm sigmoid gate
    rows_10, hq_10, hkv_10 = 256, 8, 2
    rope_dim_10, half_10 = 96, 48
    sizes_10 = [128, 64]  # 3 modalities
    qkv_10 = torch.randn((rows_10, (4 * hq_10 + 8 * hkv_10) * D_h), dtype=torch.bfloat16, device=dev)
    qkv3_10 = qkv_10.view(rows_10, 4 * hq_10 + 8 * hkv_10, D_h)
    qw_10 = torch.randn((3 * D_h,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    kw_10 = torch.randn((3 * D_h,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    inv_perm_10 = torch.randperm(rows_10, device=dev, dtype=torch.int64)
    rope_10 = torch.randn((rows_10, rope_dim_10), dtype=torch.float32, device=dev) * 0.3
    sn_10, cs_10 = rope_10[:, :half_10], rope_10[:, half_10:]
    ar_10 = torch.arange(rows_10, device=dev)
    mod_10 = torch.where(ar_10 < sizes_10[0], 0, torch.where(ar_10 < sizes_10[0] + sizes_10[1], 1, 2))
    src_rows_10 = inv_perm_10
    for q_lo, q_cnt, kv_lo, kv_cnt in [(0, 4, 0, 1), (4, 4, 0, 0)]:
        h_chunk = q_cnt + 2 * kv_cnt
        send_10 = torch.empty((4, rows_10, h_chunk, D_h), dtype=torch.bfloat16, device=dev)
        sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
            qkv_10, qw_10, kw_10, inv_perm_10, rope_10, send_10,
            hq_10, hkv_10, q_lo, q_cnt, kv_lo, kv_cnt, sizes_10,
        )
        ref_10 = torch.empty_like(send_10)
        for r in range(4):
            for lh in range(h_chunk):
                if lh < q_cnt:
                    head = r * hq_10 + q_lo + lh
                    x = qkv3_10[src_rows_10, head].float()
                    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
                    w = qw_10.view(3, D_h)[mod_10[src_rows_10]]
                    xn = x * w
                    val = torch.cat([
                        xn[:, :half_10] * cs_10 - xn[:, half_10:2 * half_10] * sn_10,
                        xn[:, half_10:2 * half_10] * cs_10 + xn[:, :half_10] * sn_10,
                        xn[:, 2 * half_10:],
                    ], dim=-1).bfloat16()
                elif lh < q_cnt + kv_cnt:
                    head = 4 * hq_10 + r * hkv_10 + kv_lo + (lh - q_cnt)
                    x = qkv3_10[src_rows_10, head].float()
                    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
                    w = kw_10.view(3, D_h)[mod_10[src_rows_10]]
                    xn = x * w
                    val = torch.cat([
                        xn[:, :half_10] * cs_10 - xn[:, half_10:2 * half_10] * sn_10,
                        xn[:, half_10:2 * half_10] * cs_10 + xn[:, :half_10] * sn_10,
                        xn[:, 2 * half_10:],
                    ], dim=-1).bfloat16()
                else:
                    vh = lh - q_cnt - kv_cnt
                    head = 4 * hq_10 + 4 * hkv_10 + r * hkv_10 + kv_lo + vh
                    val = qkv3_10[src_rows_10, head]
                ref_10[r, :, lh, :] = val
        d_qkv = (send_10.float() - ref_10.float()).abs().max().item()
        print(f"[10a] qkv_norm_rope_pack_s2h_chunk(q={q_cnt},kv={kv_cnt}): max_diff={d_qkv:.6f}", flush=True)
        assert d_qkv <= 0.0625, f"qkv chunk diff {d_qkv}"

    ws_10, s_10, h_loc_tot_10 = 4, rows_10, 16
    recv_10 = torch.randn((ws_10, s_10, h_loc_tot_10, D_h), dtype=torch.bfloat16, device=dev)
    perm_10 = torch.argsort(inv_perm_10)
    gate_10 = torch.randn((s_10, ws_10 * h_loc_tot_10), dtype=torch.float32, device=dev)
    out_chunked_10 = torch.zeros((s_10, ws_10 * h_loc_tot_10 * D_h), dtype=torch.bfloat16, device=dev)
    for h_lo in range(0, h_loc_tot_10, 4):
        recv_chunk = recv_10[:, :, h_lo:h_lo + 4, :].contiguous()
        sm80_ext.h2s_perm_sigmoid_gate_chunk_cpp(recv_chunk, perm_10, gate_10, out_chunked_10, h_loc_tot_10, h_lo)
    out_ref_10 = sm80_ext.h2s_perm_sigmoid_gate_cpp(recv_10, perm_10, gate_10)
    assert torch.equal(out_chunked_10.view_as(out_ref_10), out_ref_10), "h2s chunk mismatch!"
    print("[10b] h2s_perm_sigmoid_gate_chunk: bit-exact vs full kernel", flush=True)

    # 11. 2-part BF16-TC exact FP32 linear [8086, 6144] -> [8086, 64]
    T_l, K_l, N_l = 8086, 6144, 64
    x_l = torch.randn((T_l, K_l), dtype=torch.bfloat16, device=dev)
    w_l = torch.randn((N_l, K_l), dtype=torch.float32, device=dev) * 0.02
    w_hi_l, w_lo_l = sm80_ext.split_fp32_to_bf16_2part(w_l)
    bias_l = torch.randn((N_l,), dtype=torch.float32, device=dev)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ref_l = x_l.float() @ w_l.t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    out_nb = sm80_ext.linear_2part_bf16_cpp(x_l, w_hi_l, w_lo_l)
    out_b = sm80_ext.linear_2part_bf16_cpp(x_l, w_hi_l, w_lo_l, bias=bias_l)
    d_nb = (out_nb - ref_l).abs().max().item()
    d_b = (out_b - (ref_l + bias_l)).abs().max().item()
    ms_lin = bench(lambda: sm80_ext.linear_2part_bf16_cpp(x_l, w_hi_l, w_lo_l, bias=bias_l), 3, 10)
    print(f"[11] linear_2part_bf16      : max_diff={d_nb:.6f}/{d_b:.6f} | cpp={ms_lin:.3f}ms", flush=True)
    assert d_nb < 5e-3 and d_b < 5e-3, f"linear_2part diff {d_nb}/{d_b}"

    # 12. All-C++ zero-spill mHC (sinkhorn20, pre-mix, pre-mix+rmsnorm, in-place post)
    T_mhc, C_mhc, eps_mhc = 256, 6144, 1e-6
    h_mhc = torch.randn((T_mhc, 24), dtype=torch.float32, device=dev)
    pre_w, post_w, res = sm80_ext.mhc_sinkhorn20_n4_cpp(h_mhc, eps=eps_mhc)
    p_ref = torch.sigmoid(h_mhc[:, :4])
    q_ref = 2.0 * torch.sigmoid(h_mhc[:, 4:8])
    m_ref = torch.exp(h_mhc[:, 8:].view(T_mhc, 4, 4) - h_mhc[:, 8:].view(T_mhc, 4, 4).max(-1, keepdim=True).values)
    m_ref = m_ref / m_ref.sum(-1, keepdim=True) + eps_mhc
    for _ in range(20):
        m_ref = m_ref / (m_ref.sum(-2, keepdim=True) + eps_mhc)
        m_ref = m_ref / (m_ref.sum(-1, keepdim=True) + eps_mhc)
    d_pre = (pre_w.float() - p_ref).abs().max().item()
    d_post = (post_w.float() - q_ref).abs().max().item()
    d_res = (res.float() - m_ref).abs().max().item()
    print(f"[12a] mhc_sinkhorn20_n4     : max_diff pre={d_pre:.6f} post={d_post:.6f} res={d_res:.6f}", flush=True)
    assert max(d_pre, d_post, d_res) <= 0.0625

    s_mhc = torch.randn((T_mhc, 4, C_mhc), dtype=torch.bfloat16, device=dev)
    mix_mhc = sm80_ext.mhc_pre_mix_n4_cpp(s_mhc, pre_w)
    mix_ref = (s_mhc.float() * pre_w.float()[:, :, None]).sum(1).bfloat16()
    d_mix = (mix_mhc.float() - mix_ref.float()).abs().max().item()
    print(f"[12b] mhc_pre_mix_n4        : max_diff={d_mix:.6f}", flush=True)
    assert d_mix <= 0.0625

    sizes_mhc = [128, 64]
    rms_w_mhc = torch.randn((3, C_mhc), dtype=torch.float32, device=dev) * 0.2 + 1.0
    mix_rms = sm80_ext.mhc_pre_mix_rmsnorm_n4_cpp(s_mhc, pre_w, rms_w_mhc, sizes_mhc, eps=eps_mhc)
    ar_mhc = torch.arange(T_mhc, device=dev)
    mod_mhc = torch.where(ar_mhc < sizes_mhc[0], 0,
                          torch.where(ar_mhc < sizes_mhc[0] + sizes_mhc[1], 1, 2))
    rstd_ref = torch.rsqrt(mix_ref.float().pow(2).mean(-1, keepdim=True) + eps_mhc)
    mix_rms_ref = (mix_ref.float() * rstd_ref * rms_w_mhc[mod_mhc]).bfloat16()
    d_mix_rms = (mix_rms.float() - mix_rms_ref.float()).abs().max().item()
    print(f"[12c] mhc_pre_mix_rmsnorm_n4: max_diff={d_mix_rms:.6f}", flush=True)
    assert d_mix_rms <= 0.0625

    s_inout = s_mhc.clone()
    branch_out = torch.randn((T_mhc, C_mhc), dtype=torch.bfloat16, device=dev)
    s_post = sm80_ext.mhc_post_n4_inplace_cpp(s_inout, branch_out, post_w, res)
    s_post_ref = (
        torch.einsum("tij,tjc->tic", res.float(), s_mhc.float())
        + post_w.float().unsqueeze(-1) * branch_out.float().unsqueeze(1)
    ).bfloat16()
    d_post_mhc = (s_post.float() - s_post_ref.float()).abs().max().item()
    print(f"[12d] mhc_post_n4_inplace   : max_diff={d_post_mhc:.6f}", flush=True)
    assert d_post_mhc <= 0.0625

    # 13. E=256 counting-sort perm + i32 gather/scatter + f32->bf16
    S_13, top_k_13 = 512, 8
    ids_13 = torch.randint(0, 256, (S_13, top_k_13), dtype=torch.int64, device=dev)
    probs_13 = torch.rand((S_13, top_k_13), dtype=torch.float32, device=dev)
    counts_13 = torch.empty((256,), dtype=torch.int32, device=dev)
    offsets_13 = torch.empty((256,), dtype=torch.int32, device=dev)
    sorted_toks_13 = torch.empty((S_13 * top_k_13,), dtype=torch.int32, device=dev)
    sorted_wts_13 = torch.empty((S_13 * top_k_13,), dtype=torch.float32, device=dev)
    sm80_ext.moe_count_and_perm_e256_cpp(
        ids_13, probs_13, counts_13, offsets_13, sorted_toks_13, sorted_wts_13
    )
    counts_ref_13 = torch.bincount(ids_13.flatten(), minlength=256).to(torch.int32)
    assert torch.equal(counts_13, counts_ref_13), "counts != bincount"
    offs_end_13, cnts_13 = offsets_13.cpu().tolist(), counts_13.cpu().tolist()
    starts_13 = []
    cur_off_13 = 0
    for c in cnts_13:
        starts_13.append(cur_off_13)
        cur_off_13 += c
    assert offs_end_13 == [s + c for s, c in zip(starts_13, cnts_13)], "offsets end mismatch"
    stoks_13, swts_13 = sorted_toks_13.cpu().tolist(), sorted_wts_13.cpu().tolist()
    ids_cpu_13, probs_cpu_13 = ids_13.cpu().tolist(), probs_13.cpu().tolist()
    exp_by_e = [[] for _ in range(256)]
    for tok in range(S_13):
        for k in range(top_k_13):
            exp_by_e[ids_cpu_13[tok][k]].append((tok, probs_cpu_13[tok][k]))
    for e in range(256):
        got = sorted(zip(stoks_13[starts_13[e]:starts_13[e] + cnts_13[e]],
                         swts_13[starts_13[e]:starts_13[e] + cnts_13[e]]))
        assert got == sorted(exp_by_e[e]), f"expert {e} perm/weight mismatch"
    print("[13a] moe_count_and_perm_e256: exact counts + (tok, weight) bins", flush=True)

    src_13 = torch.randn((1024, 512), dtype=torch.bfloat16, device=dev)
    idx_13 = torch.randint(0, 1024, (4096,), dtype=torch.int32, device=dev)
    g_i32 = sm80_ext.gather_rows_i32_cpp(src_13, idx_13)
    assert torch.equal(g_i32, src_13.index_select(0, idx_13.long())), "gather_rows_i32 mismatch"
    src_s = torch.randn((4096, 512), dtype=torch.bfloat16, device=dev)
    toks_i32 = torch.randint(0, 512, (4096,), dtype=torch.int32, device=dev)
    wts_s = torch.rand((4096,), dtype=torch.float32, device=dev)
    dst_i32 = torch.zeros((512, 4, 512), dtype=torch.float32, device=dev)
    dst_i64 = torch.zeros_like(dst_i32)
    sm80_ext.weighted_scatter_add_i32_cpp(src_s, toks_i32, wts_s, dst_i32[:, 2])
    sm80_ext.weighted_scatter_add_cpp(src_s, toks_i32.long(), wts_s, dst_i64[:, 2])
    d_sc_i32 = (dst_i32 - dst_i64).abs().max().item()
    f32_in = torch.randn((65536,), dtype=torch.float32, device=dev)
    bf_out = sm80_ext.f32_to_bf16_cpp(f32_in)
    d_f32 = (bf_out.float() - f32_in.bfloat16().float()).abs().max().item()
    print(f"[13b] gather_i32/scatter_i32/f32_to_bf16: scatter_diff={d_sc_i32:.6f} bf16_diff={d_f32:.6f}", flush=True)
    assert d_sc_i32 < 1e-4 and d_f32 == 0.0

    # 14. MoE 4-head S2H/H2S transposes + single-head exact router
    s_14, ws_14, lH_14, D_14 = 128, 4, 4, 512
    x_shd_14 = torch.randn((s_14, ws_14 * lH_14, D_14), dtype=torch.bfloat16, device=dev)
    for head_idx in range(lH_14):
        send_h = torch.empty((ws_14, s_14, D_14), dtype=torch.bfloat16, device=dev)
        sm80_ext.moe_extract_head_s2h_cpp(x_shd_14, send_h, head_idx, ws=ws_14)
        ref_h = torch.stack([x_shd_14[:, r * lH_14 + head_idx, :] for r in range(ws_14)], dim=0)
        assert torch.equal(send_h, ref_h), f"extract_head {head_idx} mismatch"
        out_h = torch.zeros_like(x_shd_14)
        sm80_ext.moe_insert_head_h2s_cpp(send_h, out_h, head_idx, ws=ws_14)
        ref_out = torch.zeros_like(x_shd_14)
        ref_out[:, head_idx::lH_14] = ref_h.permute(1, 0, 2)
        assert torch.equal(out_h, ref_out), f"insert_head {head_idx} mismatch"
    send_full = torch.empty((ws_14, s_14, lH_14, D_14), dtype=torch.bfloat16, device=dev)
    sm80_ext.transpose_s2h_u4_cpp(x_shd_14, send_full)
    assert torch.equal(send_full, x_shd_14.view(s_14, ws_14, lH_14, D_14).permute(1, 0, 2, 3).contiguous())
    out_full = torch.empty_like(x_shd_14)
    sm80_ext.transpose_h2s_u4_cpp(send_full, out_full)
    assert torch.equal(out_full, x_shd_14)
    print("[14a] moe_head_s2h/h2s + transpose_u4: bit-exact", flush=True)

    S_r, E_r, D_r = 2048, 256, 512
    x_r = torch.randn((S_r, D_r), dtype=torch.bfloat16, device=dev)
    w_r = torch.randn((E_r, D_r), dtype=torch.float32, device=dev) * 0.05
    b_r = torch.randn((E_r,), dtype=torch.float32, device=dev) * 0.1
    wh_r, wm_r, wl_r = sm80_ext.split_fp32_to_bf16_3part(w_r)
    logits_buf = torch.empty((S_r, E_r), dtype=torch.float32, device=dev)
    p_1h, i_1h = sm80_ext.moe_route_exact_1head_cpp(x_r, wh_r, wm_r, wl_r, b_r, 5.16, logits_buf)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        scores_ref = torch.sigmoid(x_r.float() @ w_r.t())
        i_ref = (scores_ref + b_r).topk(8, dim=-1).indices
        p_ref = F.normalize(scores_ref.gather(-1, i_ref), p=1, dim=-1, eps=1e-12) * 5.16
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    rate_1h = (i_1h == i_ref).float().mean().item() * 100.0
    p_diff_1h = (p_1h - p_ref).abs().max().item()
    print(f"[14b] moe_route_exact_1head E={E_r}: top8_match={rate_1h:.4f}% probs_diff={p_diff_1h:.6f}", flush=True)
    assert rate_1h >= 99.99, f"1-head router match too low: {rate_1h}%"

    # 15. Track B1 full W4A8 INT8 block-256 MoE pipeline vs exact BF16 W4A16 pipeline
    # Use non-identity e_ids from a 64-expert bank to exercise local_e vs src_e indexing!
    lE_15, B_15, D_in_15, D_exp_15 = 64, 32, 512, 2048
    counts_15 = [int(300 + (i * 197) % 1200) for i in range(B_15)]
    M_15 = sum(counts_15)
    cb_15 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    e_ids_15 = torch.randperm(lE_15, dtype=torch.int32, device=dev)[:B_15]
    gu_q = torch.randint(0, 256, (lE_15, 2 * D_exp_15, D_in_15 // 2), dtype=torch.uint8, device=dev)
    gu_sr = torch.randn((lE_15, 2 * D_exp_15, D_in_15 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc = torch.randn((lE_15, 2 * D_exp_15), dtype=torch.float32, device=dev) * 0.02
    dn_q = torch.randint(0, 256, (lE_15, D_in_15, D_exp_15 // 2), dtype=torch.uint8, device=dev)
    dn_sr = torch.randn((lE_15, D_in_15, D_exp_15 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc = torch.randn((lE_15, D_in_15), dtype=torch.float32, device=dev) * 0.02
    x_15 = torch.randn((M_15, D_in_15), dtype=torch.bfloat16, device=dev) * 0.3
    toks_15 = torch.randint(0, M_15, (M_15,), dtype=torch.int32, device=dev)
    tab_15 = build_tile_table_bm64_fast(counts_15, dev, bm=128)

    def _bf16_moe_pipeline():
        x_rot = sm80_ext.fwht256_cpp(x_15)
        rows_rot = sm80_ext.gather_rows_cpp(x_rot, toks_15.long())
        w_gu = sm80_ext.unpack_w4a8_indexed_cpp(gu_q, gu_sr, gu_sc, cb_15, e_ids_15)
        gu_out = sm80_ext.moe_gemm_4stream_cpp(rows_rot, w_gu, counts_15)
        h_rot = sm80_ext.swiglu7_fwht256_cpp(gu_out)
        w_dn = sm80_ext.unpack_w4a8_indexed_cpp(dn_q, dn_sr, dn_sc, cb_15, e_ids_15)
        return sm80_ext.moe_gemm_4stream_cpp(h_rot, w_dn, counts_15)

    def _int8_moe_pipeline():
        x_i8, x_sc = sm80_ext.fwht256_to_i8_blk256_cpp(x_15)
        rows_i8, rows_sc = sm80_ext.gather_rows_i8_blk256_cpp(x_i8, x_sc, toks_15)
        w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q, gu_sr, cb_15, e_ids_15)
        h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
            rows_i8, rows_sc, w_gu_i8, gu_sc, e_ids_15, tab_15
        )
        w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q, dn_sr, cb_15, e_ids_15)
        return sm80_ext.moe_down_i8_blk256_cpp(h_i8, h_sc, w_dn_i8, dn_sc, e_ids_15, tab_15)

    dn_out_bf16 = _bf16_moe_pipeline()
    dn_out_i8 = _int8_moe_pipeline()
    cos_15 = F.cosine_similarity(dn_out_i8.float().flatten(), dn_out_bf16.float().flatten(), dim=0).item()
    rel_15 = ((dn_out_i8.float() - dn_out_bf16.float()).pow(2).sum().sqrt()
              / dn_out_bf16.float().pow(2).sum().sqrt().clamp(min=1e-12)).item()
    ms_bf16 = bench(_bf16_moe_pipeline, 3, 10)
    ms_i8 = bench(_int8_moe_pipeline, 3, 10)
    tops_15 = (6.0 * M_15 * D_exp_15 * D_in_15) / (ms_i8 * 1e-3) / 1e12
    print(
        f"[15] W4A8 INT8 MoE (32e, M={M_15}): cosine={cos_15:.6f} rel_L2={rel_15:.6f} | "
        f"bf16={ms_bf16:.2f}ms int8={ms_i8:.2f}ms ({ms_bf16 / ms_i8:.2f}x, {tops_15:.1f} TOPS)",
        flush=True,
    )
    assert cos_15 >= 0.992, f"INT8 MoE cosine too low: {cos_15}"

    # 16. Track B2 SageAttention d128 native GQA 8:1 + non-64 valid + non-zero sinks
    valid_16, hq_16, hkv_16 = 4090, 8, 1
    sm_scale_16 = 128 ** -0.5
    q_16 = torch.randn((hq_16, valid_16, 128), dtype=torch.bfloat16, device=dev) * 0.5
    k_16 = torch.randn((hkv_16, valid_16, 128), dtype=torch.bfloat16, device=dev) * 0.5
    v_16 = torch.randn((hkv_16, valid_16, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_16 = torch.randn((hq_16,), dtype=torch.float32, device=dev) * 0.5
    ws_16 = torch.empty((sm80_ext.sage_attn_ws_bytes(valid_16, hq_16, hkv_16),), dtype=torch.uint8, device=dev)
    out_sage = torch.empty((valid_16, hq_16, 128), dtype=torch.bfloat16, device=dev)
    sm80_ext.sage_attn_d128_cpp(q_16, k_16, v_16, sinks_16, out_sage, ws_16, out_h_lo=0, sm_scale=sm_scale_16)
    y_ref, lse_ref, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        q_16.unsqueeze(0),
        k_16.expand(hq_16, -1, -1).unsqueeze(0),
        v_16.expand(hq_16, -1, -1).unsqueeze(0),
        0.0, False, False, scale=sm_scale_16,
    )
    out_ref_16 = torch.empty((valid_16, hq_16, 128), dtype=torch.bfloat16, device=dev)
    sm80_ext.flash_sink_rescale_cpp(y_ref[0].contiguous(), lse_ref[0].contiguous(), sinks_16, out_ref_16, lo=0)
    cos_16 = F.cosine_similarity(out_sage.float().flatten(), out_ref_16.float().flatten(), dim=0).item()
    rel_16 = ((out_sage.float() - out_ref_16.float()).pow(2).sum().sqrt()
              / out_ref_16.float().pow(2).sum().sqrt().clamp(min=1e-12)).item()
    print(f"[16a] sage_attn_d128 GQA8:1 valid={valid_16}: cosine={cos_16:.6f} rel_L2={rel_16:.6f}", flush=True)
    assert cos_16 >= 0.995, f"SageAttention cosine too low: {cos_16}"

    valid_b, hq_b, hkv_b = 32344, 8, 1
    q_b = torch.randn((hq_b, valid_b, 128), dtype=torch.bfloat16, device=dev) * 0.5
    k_b = torch.randn((hkv_b, valid_b, 128), dtype=torch.bfloat16, device=dev) * 0.5
    v_b = torch.randn((hkv_b, valid_b, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_b = torch.randn((hq_b,), dtype=torch.float32, device=dev) * 0.5
    ws_b = torch.empty((sm80_ext.sage_attn_ws_bytes(valid_b, hq_b, hkv_b),), dtype=torch.uint8, device=dev)
    out_b = torch.empty((valid_b, hq_b, 128), dtype=torch.bfloat16, device=dev)

    def _flash_h8_bench():
        y, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_b.unsqueeze(0),
            k_b.expand(hq_b, -1, -1).unsqueeze(0),
            v_b.expand(hq_b, -1, -1).unsqueeze(0),
            0.0, False, False, scale=sm_scale_16,
        )
        sm80_ext.flash_sink_rescale_cpp(y[0].contiguous(), lse[0].contiguous(), sinks_b, out_b, lo=0)

    def _sage_bench():
        sm80_ext.sage_attn_d128_cpp(q_b, k_b, v_b, sinks_b, out_b, ws_b, out_h_lo=0, sm_scale=sm_scale_16)

    ms_flash = bench(_flash_h8_bench, 3, 10)
    ms_sage = bench(_sage_bench, 3, 10)
    print(
        f"[16b] valid={valid_b} hq={hq_b}: Flash H8={ms_flash:.2f}ms Sage H8={ms_sage:.2f}ms "
        f"({ms_flash / ms_sage:.2f}x)",
        flush=True,
    )

    # 17. Tile-table ring-buffer wrap-around + capacity growth stress (192 unsynced calls)
    got_17, ref_17 = [], []
    for i in range(192):
        if i < 96:
            counts_17 = [64 + ((i * 37 + e * 13) % 128) for e in range(32)]
        else:
            counts_17 = [8192 + ((i * 53 + e * 29) % 512) for e in range(32)]
        tab_17 = build_tile_table_bm64_fast(counts_17, dev, bm=64)
        got_17.append(tab_17.clone())
        ref_17.append(torch.from_numpy(_tile_table_bm64_ref(counts_17, bm=64)))
    torch.cuda.synchronize(dev)
    for i, (g, r) in enumerate(zip(got_17, ref_17)):
        assert torch.equal(g.cpu(), r), f"tile-table ring wrap mismatch at call {i}"
    print("[17] tile_table_bm64 ring wrap (192 unsynced calls, >64 wraps + cap growth): bit-exact", flush=True)

    # 18. mHC pre/post with T=65540 (> 65535 gridDim.x limit) and small C=64
    T_18, C_18 = 65540, 64
    h_18 = torch.randn((T_18, 24), dtype=torch.float32, device=dev)
    pre_w_18, post_w_18, res_18 = sm80_ext.mhc_sinkhorn20_n4_cpp(h_18, eps=1e-6)
    s_18 = torch.randn((T_18, 4, C_18), dtype=torch.bfloat16, device=dev)
    mix_18 = sm80_ext.mhc_pre_mix_n4_cpp(s_18, pre_w_18)
    mix_ref_18 = (s_18.float() * pre_w_18.float()[:, :, None]).sum(1).bfloat16()
    d_pre_18 = (mix_18.float() - mix_ref_18.float()).abs().max().item()
    s_inout_18 = s_18.clone()
    branch_18 = torch.randn((T_18, C_18), dtype=torch.bfloat16, device=dev)
    s_post_18 = sm80_ext.mhc_post_n4_inplace_cpp(s_inout_18, branch_18, post_w_18, res_18)
    s_post_ref_18 = (
        torch.einsum("tij,tjc->tic", res_18.float(), s_18.float())
        + post_w_18.float().unsqueeze(-1) * branch_18.float().unsqueeze(1)
    ).bfloat16()
    d_post_18 = (s_post_18.float() - s_post_ref_18.float()).abs().max().item()
    print(f"[18] mhc_pre/post_n4 T={T_18} C={C_18}: max_diff pre={d_pre_18:.6f} post={d_post_18:.6f}", flush=True)
    assert d_pre_18 < 1e-2 and d_post_18 < 1e-2, f"mHC T>65535 diff {d_pre_18}/{d_post_18}"

    # 19. Sparse INT8 MoE + s_len==0 counting-sort zeroing
    ids_19 = torch.randint(0, 256, (512, 8), dtype=torch.int64, device=dev)
    probs_19 = torch.rand((512, 8), dtype=torch.float32, device=dev)
    counts_19 = torch.empty((256,), dtype=torch.int32, device=dev)
    offsets_19 = torch.empty((256,), dtype=torch.int32, device=dev)
    stoks_19 = torch.empty((512 * 8,), dtype=torch.int32, device=dev)
    swts_19 = torch.empty((512 * 8,), dtype=torch.float32, device=dev)
    sm80_ext.moe_count_and_perm_e256_cpp(ids_19, probs_19, counts_19, offsets_19, stoks_19, swts_19)
    assert counts_19.sum().item() == 512 * 8, "non-empty counts mismatch"
    sm80_ext.moe_count_and_perm_e256_cpp(
        torch.empty((0, 8), dtype=torch.int64, device=dev),
        torch.empty((0, 8), dtype=torch.float32, device=dev),
        counts_19, offsets_19, stoks_19, swts_19,
    )
    assert counts_19.sum().item() == 0, "s_len==0 did not zero counts_buf!"
    print("[19a] moe_count_and_perm_e256 s_len==0: counts_buf zeroed", flush=True)

    lE_19, B_19, D_in_19, D_exp_19 = 32, 16, 512, 2048
    counts_19 = [0 if e % 3 == 0 else 300 + (e * 97) % 600 for e in range(B_19)]
    M_19 = sum(counts_19)
    cb_19 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    e_ids_19 = torch.randperm(lE_19, dtype=torch.int32, device=dev)[:B_19]
    gu_q_19 = torch.randint(0, 256, (lE_19, 2 * D_exp_19, D_in_19 // 2), dtype=torch.uint8, device=dev)
    gu_sr_19 = torch.randn((lE_19, 2 * D_exp_19, D_in_19 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc_19 = torch.randn((lE_19, 2 * D_exp_19), dtype=torch.float32, device=dev) * 0.02
    dn_q_19 = torch.randint(0, 256, (lE_19, D_in_19, D_exp_19 // 2), dtype=torch.uint8, device=dev)
    dn_sr_19 = torch.randn((lE_19, D_in_19, D_exp_19 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_19 = torch.randn((lE_19, D_in_19), dtype=torch.float32, device=dev) * 0.02
    x_19 = torch.randn((M_19, D_in_19), dtype=torch.bfloat16, device=dev) * 0.3
    toks_19 = torch.randint(0, M_19, (M_19,), dtype=torch.int32, device=dev)
    tab_19 = build_tile_table_bm64_fast(counts_19, dev, bm=128)
    x_rot_19 = sm80_ext.fwht256_cpp(x_19)
    rows_rot_19 = sm80_ext.gather_rows_cpp(x_rot_19, toks_19.long())
    w_gu_19 = sm80_ext.unpack_w4a8_indexed_cpp(gu_q_19, gu_sr_19, gu_sc_19, cb_19, e_ids_19)
    h_rot_19 = sm80_ext.swiglu7_fwht256_cpp(sm80_ext.moe_gemm_4stream_cpp(rows_rot_19, w_gu_19, counts_19))
    w_dn_19 = sm80_ext.unpack_w4a8_indexed_cpp(dn_q_19, dn_sr_19, dn_sc_19, cb_19, e_ids_19)
    ref_19 = sm80_ext.moe_gemm_4stream_cpp(h_rot_19, w_dn_19, counts_19)
    x_i8_19, x_sc_19 = sm80_ext.fwht256_to_i8_blk256_cpp(x_19)
    rows_i8_19, rows_sc_19 = sm80_ext.gather_rows_i8_blk256_cpp(x_i8_19, x_sc_19, toks_19)
    w_gu_i8_19 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_19, gu_sr_19, cb_19, e_ids_19)
    h_i8_19, h_sc_19 = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
        rows_i8_19, rows_sc_19, w_gu_i8_19, gu_sc_19, e_ids_19, tab_19
    )
    w_dn_i8_19 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_19, dn_sr_19, cb_19, e_ids_19)
    out_19 = sm80_ext.moe_down_i8_blk256_cpp(h_i8_19, h_sc_19, w_dn_i8_19, dn_sc_19, e_ids_19, tab_19)
    cos_19 = F.cosine_similarity(out_19.float().flatten(), ref_19.float().flatten(), dim=0).item()
    print(f"[19b] sparse INT8 MoE ({sum(c == 0 for c in counts_19)} zero experts): cosine={cos_19:.6f}", flush=True)
    assert cos_19 > 0.999, f"sparse INT8 MoE cosine too low: {cos_19}"

    # 20. SageAttention-2 edge cases: valid=1, zero-Q row, multimodal outlier V rows
    hq_20, hkv_20 = 8, 1
    sm_scale_20 = 128 ** -0.5
    for tag_20, valid_20, zero_q0, outlier_v in [
        ("valid=1", 1, False, False),
        ("valid=260 zero-Q row0", 260, True, False),
        ("valid=512 35x outlier V", 512, False, True),
    ]:
        q_20 = torch.randn((hq_20, valid_20, 128), dtype=torch.bfloat16, device=dev) * 0.5
        k_20 = torch.randn((hkv_20, valid_20, 128), dtype=torch.bfloat16, device=dev) * 0.5
        v_20 = torch.randn((hkv_20, valid_20, 128), dtype=torch.bfloat16, device=dev) * 0.5
        sinks_20 = torch.randn((hq_20,), dtype=torch.float32, device=dev) * 0.5
        if zero_q0:
            q_20[:, 0, :] = 0.0
        if outlier_v:
            v_20[:, :35, :] *= 35.0
        ws_20 = torch.empty((sm80_ext.sage_attn_ws_bytes(valid_20, hq_20, hkv_20),), dtype=torch.uint8, device=dev)
        out_20 = torch.empty((valid_20, hq_20, 128), dtype=torch.bfloat16, device=dev)
        sm80_ext.sage_attn_d128_cpp(q_20, k_20, v_20, sinks_20, out_20, ws_20, out_h_lo=0, sm_scale=sm_scale_20)
        ref_20 = _sage_fp32_ref(q_20, k_20, v_20, sinks_20, sm_scale_20)
        diff_20 = (out_20.float() - ref_20).abs()
        max_diff_20 = diff_20.max().item()
        cos_20 = F.cosine_similarity(out_20.float().flatten(), ref_20.flatten(), dim=0).item()
        rel_20 = (diff_20.pow(2).sum().sqrt() / ref_20.pow(2).sum().sqrt().clamp(min=1e-12)).item()
        print(
            f"[20] sage_attn_d128 {tag_20}: max_diff={max_diff_20:.6f} cosine={cos_20:.6f} rel_L2={rel_20:.6f}",
            flush=True,
        )
        if valid_20 == 1:
            assert max_diff_20 < 0.05, f"SageAttention valid=1 padding leak: {max_diff_20}"
        elif zero_q0:
            row0_diff = diff_20[0].max().item()
            assert row0_diff < 0.02 and cos_20 > 0.998, (
                f"SageAttention zero-Q padding leak: row0_diff={row0_diff} cos={cos_20}"
            )
        elif outlier_v:
            assert cos_20 > 0.998, f"SageAttention 35x outlier V cosine too low: {cos_20}"

    # 21. v0.3 Single-Pass Fused MoE INT8 v2 vs FP32 reference + benchmark vs v0.2
    lE_21, B_21, D_in_21, D_exp_21, D_out_21 = 64, 32, 512, 2048, 512
    counts_21 = [int(360 + (i * 197) % 620) for i in range(B_21)]
    M_21 = sum(counts_21)
    cb_21 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    e_ids_21 = torch.randperm(lE_21, dtype=torch.int32, device=dev)[:B_21]
    gu_q_21 = torch.randint(0, 256, (lE_21, 2 * D_exp_21, D_in_21 // 2), dtype=torch.uint8, device=dev)
    gu_sr_21 = torch.randn((lE_21, 2 * D_exp_21, D_in_21 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc_21 = torch.randn((lE_21, 2 * D_exp_21), dtype=torch.float32, device=dev) * 0.02
    dn_q_21 = torch.randint(0, 256, (lE_21, D_out_21, D_exp_21 // 2), dtype=torch.uint8, device=dev)
    dn_sr_21 = torch.randn((lE_21, D_out_21, D_exp_21 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_21 = torch.randn((lE_21, D_out_21), dtype=torch.float32, device=dev) * 0.02
    x_21 = torch.randn((M_21, D_in_21), dtype=torch.bfloat16, device=dev) * 0.3
    toks_21 = torch.randint(0, M_21, (M_21,), dtype=torch.int32, device=dev)
    tab_v2_21 = build_tile_table_bm64_fast(counts_21, dev, bm=128)
    tab_v1_21 = tab_v2_21

    def _moe_v2_pipeline():
        x_i8, x_sc = sm80_ext.fwht256_to_i8_blk256_cpp(x_21)
        rows_i8, rows_sc = sm80_ext.gather_rows_i8_blk256_cpp(x_i8, x_sc, toks_21)
        w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_21, gu_sr_21, cb_21, e_ids_21)
        h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v2_cpp(
            rows_i8, rows_sc, w_gu_i8, gu_sc_21, e_ids_21, tab_v2_21
        )
        w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_21, dn_sr_21, cb_21, e_ids_21)
        return sm80_ext.moe_down_i8_grp256_cpp(h_i8, h_sc, w_dn_i8, dn_sc_21, e_ids_21, tab_v2_21)

    def _moe_v1_pipeline():
        x_i8, x_sc = sm80_ext.fwht256_to_i8_blk256_cpp(x_21)
        rows_i8, rows_sc = sm80_ext.gather_rows_i8_blk256_cpp(x_i8, x_sc, toks_21)
        w_gu_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_21, gu_sr_21, cb_21, e_ids_21)
        h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
            rows_i8, rows_sc, w_gu_i8, gu_sc_21, e_ids_21, tab_v1_21
        )
        w_dn_i8 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_21, dn_sr_21, cb_21, e_ids_21)
        return sm80_ext.moe_down_i8_blk256_cpp(h_i8, h_sc, w_dn_i8, dn_sc_21, e_ids_21, tab_v1_21)

    out_v2_21 = _moe_v2_pipeline()
    out_v1_21 = _moe_v1_pipeline()

    # FP32 reference: W_gu -> SwiGLU7 -> H256 -> W_down on exact dequantized W4A8 weights
    w_gu_ref_21 = sm80_ext.unpack_w4a8_indexed_cpp(gu_q_21, gu_sr_21, gu_sc_21, cb_21, e_ids_21).float()
    w_dn_ref_21 = sm80_ext.unpack_w4a8_indexed_cpp(dn_q_21, dn_sr_21, dn_sc_21, cb_21, e_ids_21).float()
    h256_f_21 = get_hadamard(256, dev).float()
    x_rows_f_21 = x_21.index_select(0, toks_21.long()).float()
    x_rot_f_21 = (x_rows_f_21.reshape(M_21, D_in_21 // 256, 256) @ h256_f_21).reshape(M_21, D_in_21)
    row_exp_21 = torch.empty((M_21,), dtype=torch.int64, device=dev)
    cursor_21 = 0
    for e_local, c in enumerate(counts_21):
        row_exp_21[cursor_21 : cursor_21 + c] = e_local
        cursor_21 += c
    out_ref_21 = torch.empty((M_21, D_out_21), dtype=torch.float32, device=dev)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for e_local, c in enumerate(counts_21):
            if c <= 0:
                continue
            m = row_exp_21 == e_local
            gu = x_rot_f_21[m] @ w_gu_ref_21[e_local].t()
            g = gu[:, :D_exp_21].clamp(max=7.0)
            u = gu[:, D_exp_21:].clamp(min=-7.0, max=7.0)
            h = g * torch.sigmoid(1.702 * g) * (u + 1.0)
            h_rot = (h.reshape(int(m.sum()), D_exp_21 // 256, 256) @ h256_f_21).reshape(int(m.sum()), D_exp_21)
            out_ref_21[m] = h_rot @ w_dn_ref_21[e_local].t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    cos_21 = F.cosine_similarity(out_v2_21.float().flatten(), out_ref_21.flatten(), dim=0).item()
    cos_v1_21 = F.cosine_similarity(out_v1_21.float().flatten(), out_ref_21.flatten(), dim=0).item()
    ms_v1_21 = bench(_moe_v1_pipeline, 3, 10)
    ms_v2_21 = bench(_moe_v2_pipeline, 3, 10)
    print(
        f"[21] Fused MoE INT8 v2 (32e, M={M_21}): cosine_fp32={cos_21:.6f} (v0.2={cos_v1_21:.6f}) | "
        f"v0.2={ms_v1_21:.2f}ms v0.3={ms_v2_21:.2f}ms ({ms_v1_21 / ms_v2_21:.2f}x)",
        flush=True,
    )
    assert cos_21 >= 0.999, f"MoE v2 cosine too low: {cos_21}"

    # 22. v0.3 GPU Batch Plan bit-exact vs _tile_table_bm64_ref (full, sparse, sliced, empty)
    def _batch_plan_slice_ref(counts, lo, hi, bm, s_off, s_end):
        sub = counts[lo:hi]
        e_ids_ref = np.arange(lo, hi, dtype=np.int32)
        entries = []
        cursor = 0
        slice_cursor = 0
        for local_e, c in enumerate(sub):
            e_lo = cursor
            e_hi = cursor + c
            cursor = e_hi
            ov_lo = max(e_lo, s_off)
            ov_hi = min(e_hi, s_end)
            sc = max(0, ov_hi - ov_lo)
            if sc > 0:
                r_start = slice_cursor
                r_end = slice_cursor + sc
                slice_cursor = r_end
                m0 = r_start
                while m0 < r_end:
                    entries.append((m0, r_end, local_e))
                    m0 += bm
        tab = np.asarray(entries, dtype=np.int32).reshape(-1, 3) if entries else np.empty((0, 3), dtype=np.int32)
        return e_ids_ref, tab

    counts_22_base = [0] * 256
    for e in range(256):
        if e % 7 == 0 or e % 11 == 0:
            counts_22_base[e] = 0
        else:
            counts_22_base[e] = int(10 + (e * 131) % 190)
    plan_cases_22 = [
        ("full[0,32)", 0, 0, 32, 64, 0, sum(counts_22_base[0:32])),
        ("sparse[16,96)", 5, 16, 96, 64, 0, sum(counts_22_base[16:96])),
        ("sliced[32,128) mid", 7, 32, 128, 64, 137, 4113),
        ("sliced[0,256) tail", 0, 0, 256, 64, 9999, sum(counts_22_base[0:256]) - 17),
        ("empty slice", 3, 8, 24, 64, 500, 500),
    ]
    for tag_22, base_22, lo_22, hi_22, bm_22, s0_22, s1_22 in plan_cases_22:
        cnts_gpu = torch.tensor(counts_22_base, dtype=torch.int32, device=dev)
        e_ids_out = torch.full((hi_22 - lo_22,), -1, dtype=torch.int32, device=dev)
        max_tiles_22 = max(
            sum((c + bm_22 - 1) // bm_22 for c in counts_22_base[lo_22:hi_22]) + 4,
            max(1, ((s1_22 - s0_22 + bm_22 - 1) // bm_22 + (hi_22 - lo_22))) + 4,
        )
        tab_out = torch.full((max_tiles_22, 3), -1, dtype=torch.int32, device=dev)
        nt_out = torch.full((1,), -1, dtype=torch.int32, device=dev)
        sm80_ext.moe_build_batch_plan_gpu_cpp(
            cnts_gpu, base_22, lo_22, hi_22, bm_22, s0_22, s1_22, e_ids_out, tab_out, nt_out
        )
        nt_got = int(nt_out.item())
        e_ids_ref, tab_ref = _batch_plan_slice_ref(counts_22_base, lo_22, hi_22, bm_22, s0_22, s1_22)
        if s0_22 == 0 and s1_22 == sum(counts_22_base[lo_22:hi_22]):
            tab_ref2 = _tile_table_bm64_ref(counts_22_base[lo_22:hi_22], bm=bm_22)
            assert np.array_equal(tab_ref, tab_ref2), f"internal slice ref mismatch {tag_22}"
        assert nt_got == int(tab_ref.shape[0]), f"batch plan {tag_22}: num_tiles {nt_got} != {tab_ref.shape[0]}"
        assert np.array_equal(e_ids_out.cpu().numpy(), base_22 + e_ids_ref), f"batch plan {tag_22}: e_ids mismatch"
        if nt_got > 0:
            assert np.array_equal(tab_out[:nt_got].cpu().numpy(), tab_ref), f"batch plan {tag_22}: tile_table mismatch"
        else:
            assert s0_22 == s1_22
    print("[22] moe_build_batch_plan_gpu: bit-exact full/sparse/sliced/empty (bm=64)", flush=True)

    # 23. v0.3 2-CTA Sage-2 v4 HND & Packed-QKV Direct (incl. kv_shared_reuse)
    sm_scale_23 = 128 ** -0.5
    hq_23, hkv_23 = 8, 1

    def _flash_sink_ref_23(q, k, v, sinks):
        y, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q.unsqueeze(0),
            k.expand(q.shape[0], -1, -1).unsqueeze(0),
            v.expand(q.shape[0], -1, -1).unsqueeze(0),
            0.0, False, False, scale=sm_scale_23,
        )
        out_ref = torch.empty((q.shape[1], q.shape[0], 128), dtype=torch.bfloat16, device=dev)
        sm80_ext.flash_sink_rescale_cpp(y[0].contiguous(), lse[0].contiguous(), sinks, out_ref, lo=0)
        return out_ref

    for valid_23 in (1, 65, 1025):
        q_23 = torch.randn((hq_23, valid_23, 128), dtype=torch.bfloat16, device=dev) * 0.5
        k_23 = torch.randn((hkv_23, valid_23, 128), dtype=torch.bfloat16, device=dev) * 0.5
        v_23 = torch.randn((hkv_23, valid_23, 128), dtype=torch.bfloat16, device=dev) * 0.5
        sinks_23 = torch.randn((hq_23,), dtype=torch.float32, device=dev) * 0.5
        ws_23 = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_23, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
        out_23 = torch.empty((valid_23, hq_23, 128), dtype=torch.bfloat16, device=dev)
        sm80_ext.sage_attn_v4_d128_cpp(q_23, k_23, v_23, sinks_23, out_23, ws_23, out_h_lo=0, sm_scale=sm_scale_23)
        ref_23 = _sage_fp32_ref(q_23, k_23, v_23, sinks_23, sm_scale_23)
        cos_23 = F.cosine_similarity(out_23.float().flatten(), ref_23.flatten(), dim=0).item()
        print(f"[23a] sage_v4 HND valid={valid_23}: cosine={cos_23:.6f}", flush=True)
        assert cos_23 >= 0.9985, f"sage_v4 valid={valid_23} cosine too low: {cos_23}"

        if valid_23 == 65:
            recv6_23 = torch.cat([q_23[:4].transpose(0, 1), k_23.transpose(0, 1), v_23.transpose(0, 1)], dim=1).contiguous()
            recv4_23 = q_23[4:8].transpose(0, 1).contiguous()
            out_pack_23 = torch.zeros((valid_23, 8, 128), dtype=torch.bfloat16, device=dev)
            ws_pack_23 = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_23, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
            sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
                recv6_23, sinks_23[:4].contiguous(), out_pack_23, ws_pack_23, valid_23, 4, 1, kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_23
            )
            sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
                recv4_23, sinks_23[4:8].contiguous(), out_pack_23, ws_pack_23, valid_23, 4, 0, kv_shared_reuse=True, out_h_lo=4, sm_scale=sm_scale_23
            )
            cos_pack_23 = F.cosine_similarity(out_pack_23.float().flatten(), ref_23.flatten(), dim=0).item()
            print(f"[23b] sage_v4 packed 4-chunk reuse valid={valid_23}: cosine={cos_pack_23:.6f}", flush=True)
            assert cos_pack_23 >= 0.9985, f"sage_v4 packed cosine too low: {cos_pack_23}"

    valid_23b = 32344
    q_23b = torch.randn((hq_23, valid_23b, 128), dtype=torch.bfloat16, device=dev) * 0.5
    k_23b = torch.randn((hkv_23, valid_23b, 128), dtype=torch.bfloat16, device=dev) * 0.5
    v_23b = torch.randn((hkv_23, valid_23b, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_23b = torch.randn((hq_23,), dtype=torch.float32, device=dev) * 0.5
    ws_23b = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_23b, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
    out_23b = torch.empty((valid_23b, hq_23, 128), dtype=torch.bfloat16, device=dev)
    sm80_ext.sage_attn_v4_d128_cpp(q_23b, k_23b, v_23b, sinks_23b, out_23b, ws_23b, out_h_lo=0, sm_scale=sm_scale_23)
    ref_23b = _flash_sink_ref_23(q_23b, k_23b, v_23b, sinks_23b)
    cos_23b = F.cosine_similarity(out_23b.float().flatten(), ref_23b.float().flatten(), dim=0).item()
    print(f"[23c] sage_v4 HND valid={valid_23b}: cosine={cos_23b:.6f}", flush=True)
    assert cos_23b >= 0.9985, f"sage_v4 valid={valid_23b} cosine too low: {cos_23b}"

    recv6_23b = torch.cat([q_23b[:4].transpose(0, 1), k_23b.transpose(0, 1), v_23b.transpose(0, 1)], dim=1).contiguous()
    recv4_23b = q_23b[4:8].transpose(0, 1).contiguous()
    out_4c_23b = torch.zeros((valid_23b, 8, 128), dtype=torch.bfloat16, device=dev)
    ws_4c_23b = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_23b, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
    sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
        recv6_23b, sinks_23b[:4].contiguous(), out_4c_23b, ws_4c_23b, valid_23b, 4, 1, kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_23
    )
    sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
        recv4_23b, sinks_23b[4:8].contiguous(), out_4c_23b, ws_4c_23b, valid_23b, 4, 0, kv_shared_reuse=True, out_h_lo=4, sm_scale=sm_scale_23
    )
    recv_all_23b = torch.cat([q_23b.transpose(0, 1), k_23b.transpose(0, 1), v_23b.transpose(0, 1)], dim=1).contiguous()
    out_8h_23b = torch.empty((valid_23b, 8, 128), dtype=torch.bfloat16, device=dev)
    ws_8h_23b = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_23b, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
    sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
        recv_all_23b, sinks_23b, out_8h_23b, ws_8h_23b, valid_23b, 8, 1, kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_23
    )
    assert torch.equal(out_4c_23b, out_8h_23b), "kv_shared_reuse 4-chunk output != 8-head packed (must be bit-exact!)"
    cos_pack_23b = F.cosine_similarity(out_4c_23b.float().flatten(), ref_23b.float().flatten(), dim=0).item()
    print(f"[23d] sage_v4 packed 4-chunk reuse valid={valid_23b}: bit-exact vs 8-head packed | cosine={cos_pack_23b:.6f}", flush=True)
    assert cos_pack_23b >= 0.9985

    ws_v2_23b = torch.empty((sm80_ext.sage_attn_ws_bytes(valid_23b, hq_23, hkv_23),), dtype=torch.uint8, device=dev)
    out_bench_23 = torch.empty((valid_23b, hq_23, 128), dtype=torch.bfloat16, device=dev)
    ms_v2_23 = bench(lambda: sm80_ext.sage_attn_d128_cpp(q_23b, k_23b, v_23b, sinks_23b, out_bench_23, ws_v2_23b, out_h_lo=0, sm_scale=sm_scale_23), 3, 10)
    ms_v4_23 = bench(lambda: sm80_ext.sage_attn_v4_d128_cpp(q_23b, k_23b, v_23b, sinks_23b, out_bench_23, ws_23b, out_h_lo=0, sm_scale=sm_scale_23), 3, 10)
    flops_23 = 4.0 * hq_23 * valid_23b * valid_23b * 128
    tops_v2_23 = flops_23 / (ms_v2_23 * 1e-3) / 1e12
    tops_v4_23 = flops_23 / (ms_v4_23 * 1e-3) / 1e12
    print(
        f"[23e] valid={valid_23b}: v0.2={ms_v2_23:.2f}ms ({tops_v2_23:.1f} TOPS) v0.3 v4={ms_v4_23:.2f}ms "
        f"({tops_v4_23:.1f} TOPS, {ms_v2_23 / ms_v4_23:.2f}x)",
        flush=True,
    )

    # 24. v0.3 Native Block-Sparse Sage-2 v4
    valid_24 = 1025
    q_24 = torch.randn((hq_23, valid_24, 128), dtype=torch.bfloat16, device=dev) * 0.5
    k_24 = torch.randn((hkv_23, valid_24, 128), dtype=torch.bfloat16, device=dev) * 0.5
    v_24 = torch.randn((hkv_23, valid_24, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_24 = torch.randn((hq_23,), dtype=torch.float32, device=dev) * 0.5
    ws_24_dense = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_24, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
    ws_24_sparse = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_24, hq_23, hkv_23, True),), dtype=torch.uint8, device=dev)
    out_24_d = torch.empty((valid_24, hq_23, 128), dtype=torch.bfloat16, device=dev)
    out_24_s = torch.empty_like(out_24_d)
    sm80_ext.sage_attn_v4_d128_cpp(q_24, k_24, v_24, sinks_24, out_24_d, ws_24_dense, sm_scale=sm_scale_23, sparse_top_p=1.0)
    sm80_ext.sage_attn_v4_d128_cpp(
        q_24, k_24, v_24, sinks_24, out_24_s, ws_24_sparse,
        sm_scale=sm_scale_23, sparse_top_p=1.0, sparse_local_radius=8, sparse_protected_tail=512,
    )
    assert torch.equal(out_24_d, out_24_s), "sparse_top_p=1.0 must be bit-exact with dense v4"
    print("[24a] sage_v4 sparse_top_p=1.0: bit-exact vs dense v4", flush=True)

    valid_24b = 4096
    n_kblk_24b = (valid_24b + 63) // 64
    blk_centers_24b = torch.randn((n_kblk_24b, 128), dtype=torch.float32, device=dev)
    k_rows_24b = []
    for kb in range(n_kblk_24b):
        cnt = min(64, valid_24b - kb * 64)
        if cnt <= 0:
            break
        rows = blk_centers_24b[kb].unsqueeze(0).expand(cnt, 128) + 0.05 * torch.randn((cnt, 128), device=dev)
        k_rows_24b.append(rows)
    k_24b = torch.cat(k_rows_24b, dim=0).bfloat16().unsqueeze(0)
    q_rows_24b = []
    for qb in range((valid_24b + 127) // 128):
        cnt = min(128, valid_24b - qb * 128)
        if cnt <= 0:
            break
        kb_dom = min(2 * qb + 1, n_kblk_24b - 1)
        center = 2.0 * blk_centers_24b[kb_dom]
        rows = center.unsqueeze(0).expand(cnt, 128) + 0.05 * torch.randn((cnt, 128), device=dev)
        q_rows_24b.append(rows)
    q_24b = torch.cat(q_rows_24b, dim=0).bfloat16().unsqueeze(0).expand(hq_23, -1, -1).contiguous()
    v_24b = torch.randn((hkv_23, valid_24b, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_24b = torch.randn((hq_23,), dtype=torch.float32, device=dev) * 0.5
    ws_24b_dense = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_24b, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
    ws_24b_sparse = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_24b, hq_23, hkv_23, True),), dtype=torch.uint8, device=dev)
    out_24b_dense = torch.empty((valid_24b, hq_23, 128), dtype=torch.bfloat16, device=dev)
    out_24b_sparse = torch.empty_like(out_24b_dense)
    sm80_ext.sage_attn_v4_d128_cpp(q_24b, k_24b, v_24b, sinks_24b, out_24b_dense, ws_24b_dense, sm_scale=sm_scale_23, sparse_top_p=1.0)
    sm80_ext.sage_attn_v4_d128_cpp(
        q_24b, k_24b, v_24b, sinks_24b, out_24b_sparse, ws_24b_sparse,
        sm_scale=sm_scale_23, sparse_top_p=0.92, sparse_local_radius=8, sparse_protected_tail=512,
    )
    ref_24b = _sage_fp32_ref(q_24b, k_24b, v_24b, sinks_24b, sm_scale_23)
    cos_24b_global = F.cosine_similarity(out_24b_sparse.float().flatten(), ref_24b.flatten(), dim=0).item()
    tail_24b = slice(valid_24b - 512, valid_24b)
    cos_24b_tail = F.cosine_similarity(out_24b_sparse[tail_24b].float().flatten(), ref_24b[tail_24b].flatten(), dim=0).item()
    print(
        f"[24b] sparse top_p=0.92 r=8 tail=512 valid={valid_24b}: cosine_global={cos_24b_global:.6f} "
        f"cosine_tail={cos_24b_tail:.6f}",
        flush=True,
    )
    assert cos_24b_global >= 0.990, f"sparse global cosine too low: {cos_24b_global}"
    assert cos_24b_tail >= 0.998, f"sparse protected-tail cosine too low: {cos_24b_tail}"

    valid_24c = 16384
    n_kblk_24c = valid_24c // 64
    blk_centers_24c = torch.randn((n_kblk_24c, 128), dtype=torch.float32, device=dev)
    k_24c = blk_centers_24c.repeat_interleave(64, dim=0).bfloat16().unsqueeze(0)
    q_rows_24c = []
    for qb in range(valid_24c // 128):
        kb_dom = min(2 * qb + 1, n_kblk_24c - 1)
        center = 2.0 * blk_centers_24c[kb_dom]
        q_rows_24c.append(center.unsqueeze(0).expand(128, 128) + 0.05 * torch.randn((128, 128), device=dev))
    q_24c = torch.cat(q_rows_24c, dim=0).bfloat16().unsqueeze(0).expand(hq_23, -1, -1).contiguous()
    v_24c = torch.randn((hkv_23, valid_24c, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_24c = torch.randn((hq_23,), dtype=torch.float32, device=dev) * 0.5
    ws_24c_dense = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_24c, hq_23, hkv_23, False),), dtype=torch.uint8, device=dev)
    ws_24c_sparse = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_24c, hq_23, hkv_23, True),), dtype=torch.uint8, device=dev)
    out_24c = torch.empty((valid_24c, hq_23, 128), dtype=torch.bfloat16, device=dev)
    ms_24c_dense = bench(
        lambda: sm80_ext.sage_attn_v4_d128_cpp(q_24c, k_24c, v_24c, sinks_24c, out_24c, ws_24c_dense, sm_scale=sm_scale_23, sparse_top_p=1.0),
        2, 5,
    )
    ms_24c_sparse = bench(
        lambda: sm80_ext.sage_attn_v4_d128_cpp(
            q_24c, k_24c, v_24c, sinks_24c, out_24c, ws_24c_sparse,
            sm_scale=sm_scale_23, sparse_top_p=0.92, sparse_local_radius=8, sparse_protected_tail=512,
        ),
        2, 5,
    )
    print(
        f"[24c] valid={valid_24c}: dense={ms_24c_dense:.2f}ms sparse(0.92,r=8,tail=512)={ms_24c_sparse:.2f}ms "
        f"({ms_24c_dense / ms_24c_sparse:.2f}x)",
        flush=True,
    )

    # 25. v0.3 FP8 E4M3 group-128 pack/unpack + zero-copy W4A16 dense linear
    rows_25, cols_25 = 512, 512
    x_fp8 = torch.randn((rows_25, cols_25), dtype=torch.bfloat16, device=dev)
    x_fp8[0:8].zero_()
    x_fp8[8:16] = (torch.randn((8, cols_25), device=dev) * 1e-3).bfloat16()
    x_fp8[16:24, :32] *= 35.0
    x_fp8[24:32] = torch.tensor(1e-39, dtype=torch.bfloat16, device=dev)
    fp8_u8, sc_f16 = sm80_ext.bf16_to_fp8_grp128_cpp(x_fp8)
    assert fp8_u8.dtype == torch.uint8 and sc_f16.dtype == torch.float16
    out_fp8 = sm80_ext.fp8_to_bf16_grp128_cpp(fp8_u8, sc_f16)
    assert torch.isfinite(out_fp8.float()).all(), "FP8 pack/unpack produced NaN/Inf"
    in_f_25 = x_fp8.float().flatten()
    out_f_25 = out_fp8.reshape(-1)[: in_f_25.numel()].float()
    cos_25a = F.cosine_similarity(out_f_25, in_f_25, dim=0).item()
    rel_25a = ((out_f_25 - in_f_25).pow(2).sum().sqrt() / in_f_25.pow(2).sum().sqrt().clamp(min=1e-12)).item()
    zero_rows_err_25 = out_fp8.reshape(rows_25, cols_25)[0:8].abs().max().item()
    print(f"[25a] fp8 grp128 round-trip: cosine={cos_25a:.6f} rel_L2={rel_25a:.6f} zero_rows_max={zero_rows_err_25:.6f}", flush=True)
    assert cos_25a >= 0.9995, f"FP8 round-trip cosine too low: {cos_25a}"
    assert zero_rows_err_25 == 0.0

    M_25, K_25, N_25 = 4096, 2048, 2048
    x_25 = torch.randn((M_25, K_25), dtype=torch.bfloat16, device=dev) * 0.2
    q_25 = torch.randint(0, 256, (N_25, K_25 // 2), dtype=torch.uint8, device=dev)
    sr_25 = torch.randn((N_25, K_25 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    sc_25 = torch.randn((N_25,), dtype=torch.float32, device=dev) * 0.02
    cb_25 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    w_ref_25 = sm80_ext.unpack_w4a8_indexed_cpp(
        q_25.unsqueeze(0).contiguous(), sr_25.unsqueeze(0).contiguous(), sc_25.unsqueeze(0).contiguous(),
        cb_25, torch.zeros((1,), dtype=torch.int32, device=dev),
    )[0]
    for rot_25 in (0, 256):
        x_ref_in_25 = sm80_ext.fwht256_cpp(x_25) if rot_25 == 256 else x_25
        y_ref_25 = F.linear(x_ref_in_25, w_ref_25)
        y_cpp_25 = sm80_ext.w4a16_linear_bf16_cpp(x_25, q_25, sr_25, sc_25, cb_25, rot_size=rot_25)
        diff_25 = (y_cpp_25.float() - y_ref_25.float()).abs().max().item()
        cos_25b = F.cosine_similarity(y_cpp_25.float().flatten(), y_ref_25.float().flatten(), dim=0).item()
        print(f"[25b] w4a16_linear rot={rot_25}: max_diff={diff_25:.6f} cosine={cos_25b:.6f}", flush=True)
        assert diff_25 <= 0.125, f"w4a16 rot={rot_25} max_diff {diff_25}"
        assert cos_25b >= 0.9999, f"w4a16 rot={rot_25} cosine {cos_25b}"
    x_rot_25 = sm80_ext.fwht256_cpp(x_25)
    z0_25 = torch.zeros((1,), dtype=torch.int32, device=dev)

    def _tri_w4a16_25():
        w_t = unpack_w4a8_indexed_triton(
            q_25.unsqueeze(0), sr_25.unsqueeze(0), sc_25.unsqueeze(0), cb_25, z0_25, group_size=16
        )[0]
        return F.linear(x_rot_25, w_t)

    ms_tri_25 = bench(_tri_w4a16_25, 3, 10)
    ms_cpp_25 = bench(lambda: sm80_ext.w4a16_linear_bf16_cpp(x_25, q_25, sr_25, sc_25, cb_25, rot_size=256), 3, 10)
    print(f"[25c] w4a16 M={M_25} K={K_25} N={N_25} rot=256: triton={ms_tri_25:.2f}ms cpp={ms_cpp_25:.2f}ms ({ms_tri_25 / ms_cpp_25:.2f}x)", flush=True)

    # 26. v0.3 INT8 VRAM cache & TaylorSeer 2nd-order residual kernels
    rows_26, D_26 = 1024, 6144
    cur_26 = torch.randn((rows_26, D_26), dtype=torch.bfloat16, device=dev)
    i8_26, sc_26 = sm80_ext.cache_quant_bf16_to_i8_cpp(cur_26)
    deq_26 = i8_26.float() * sc_26[:, None]
    cur_f_26 = cur_26.float()
    rel_26 = ((deq_26 - cur_f_26).pow(2).sum().sqrt() / cur_f_26.pow(2).sum().sqrt().clamp(min=1e-12)).item()
    cos_26 = F.cosine_similarity(deq_26.flatten(), cur_f_26.flatten(), dim=0).item()
    print(f"[26a] cache_quant_bf16_to_i8: rel_err={rel_26:.6f} cosine={cos_26:.6f}", flush=True)
    assert rel_26 < 1e-2 and cos_26 >= 0.9995

    r0_26, r1_26 = 128, 640
    nd_26 = sm80_ext.cache_rel_l1_i8_cpp(cur_26, i8_26, sc_26, r0_26, r1_26)
    num_ref_26 = (cur_f_26[r0_26:r1_26] - deq_26[r0_26:r1_26]).abs().sum()
    den_ref_26 = deq_26[r0_26:r1_26].abs().sum()
    nd_ref_26 = torch.stack([num_ref_26.double(), den_ref_26.double()])
    nd_rel_26 = ((nd_26.double() - nd_ref_26).abs() / nd_ref_26.abs().clamp(min=1e-12)).max().item()
    print(f"[26b] cache_rel_l1_i8 [{r0_26},{r1_26}): max_rel_diff={nd_rel_26:.6e} (num={nd_26[0].item():.2f} den={nd_26[1].item():.2f})", flush=True)
    assert nd_rel_26 < 1e-4

    res_26 = torch.randn((rows_26, D_26), dtype=torch.bfloat16, device=dev)
    r_i8_26, r_sc_26 = sm80_ext.cache_sub_to_i8_cpp(res_26, i8_26, sc_26)
    diff_ref_26 = res_26.float() - deq_26
    deq_r_26 = r_i8_26.float() * r_sc_26[:, None]
    rel_sub_26 = ((deq_r_26 - diff_ref_26).pow(2).sum().sqrt() / diff_ref_26.pow(2).sum().sqrt().clamp(min=1e-12)).item()
    cos_sub_26 = F.cosine_similarity(deq_r_26.flatten(), diff_ref_26.flatten(), dim=0).item()
    print(f"[26c] cache_sub_to_i8: rel_err={rel_sub_26:.6f} cosine={cos_sub_26:.6f}", flush=True)
    assert rel_sub_26 < 1e-2 and cos_sub_26 >= 0.9995

    base_26 = torch.randn((rows_26, D_26), dtype=torch.bfloat16, device=dev)
    r_a_i8, r_a_sc = sm80_ext.cache_quant_bf16_to_i8_cpp(torch.randn((rows_26, D_26), dtype=torch.bfloat16, device=dev))
    r_b_i8, r_b_sc = sm80_ext.cache_quant_bf16_to_i8_cpp(torch.randn((rows_26, D_26), dtype=torch.bfloat16, device=dev))
    r_c_i8, r_c_sc = sm80_ext.cache_quant_bf16_to_i8_cpp(torch.randn((rows_26, D_26), dtype=torch.bfloat16, device=dev))
    da_26 = r_a_i8.float() * r_a_sc[:, None]
    db_26 = r_b_i8.float() * r_b_sc[:, None]
    dc_26 = r_c_i8.float() * r_c_sc[:, None]
    for tag_26, w0_26, w1_26, w2_26, use1_26, use2_26 in [
        ("0th", 1.0, 0.0, 0.0, False, False),
        ("1st", 1.3, -0.3, 0.0, True, False),
        ("2nd", 1.15, -0.25, 0.10, True, True),
    ]:
        assert abs(w0_26 + w1_26 + w2_26 - 1.0) < 1e-6
        x_26 = base_26.clone()
        sm80_ext.cache_taylor_add_i8_inplace_cpp(
            x_26, r_a_i8, r_a_sc, w0_26,
            r_b_i8 if use1_26 else None, r_b_sc if use1_26 else None, w1_26,
            r_c_i8 if use2_26 else None, r_c_sc if use2_26 else None, w2_26,
        )
        ref_t_26 = base_26.float() + w0_26 * da_26 + (w1_26 * db_26 if use1_26 else 0.0) + (w2_26 * dc_26 if use2_26 else 0.0)
        out_f_26 = x_26.float()
        rel_t_26 = ((out_f_26 - ref_t_26).pow(2).sum().sqrt() / ref_t_26.pow(2).sum().sqrt().clamp(min=1e-12)).item()
        cos_t_26 = F.cosine_similarity(out_f_26.flatten(), ref_t_26.flatten(), dim=0).item()
        print(f"[26d] taylor_add {tag_26} (w={w0_26},{w1_26},{w2_26}): rel_err={rel_t_26:.6f} cosine={cos_t_26:.6f}", flush=True)
        assert rel_t_26 < 1e-2 and cos_t_26 >= 0.9995

    # 27. v0.3 4-chunk packed-QKV --sage-sparse (top_p=0.92, kv_shared_reuse) + 32-iter WAR/deadlock stress
    valid_27, hq_27, hkv_27 = 4096, 8, 1
    sm_scale_27 = 128 ** -0.5
    n_kblk_27 = (valid_27 + 63) // 64
    blk_centers_27 = torch.randn((n_kblk_27, 128), dtype=torch.float32, device=dev)
    k_rows_27 = []
    for kb in range(n_kblk_27):
        cnt = min(64, valid_27 - kb * 64)
        rows = blk_centers_27[kb].unsqueeze(0).expand(cnt, 128) + 0.05 * torch.randn((cnt, 128), device=dev)
        k_rows_27.append(rows)
    k_27 = torch.cat(k_rows_27, dim=0).bfloat16().unsqueeze(0)
    q_rows_27 = []
    for qb in range((valid_27 + 127) // 128):
        cnt = min(128, valid_27 - qb * 128)
        kb_dom = min(2 * qb + 1, n_kblk_27 - 1)
        center = 2.0 * blk_centers_27[kb_dom]
        q_rows_27.append(center.unsqueeze(0).expand(cnt, 128) + 0.05 * torch.randn((cnt, 128), device=dev))
    q_27 = torch.cat(q_rows_27, dim=0).bfloat16().unsqueeze(0).expand(hq_27, -1, -1).contiguous()
    v_27 = torch.randn((hkv_27, valid_27, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_27 = torch.randn((hq_27,), dtype=torch.float32, device=dev) * 0.5
    ref_27 = _sage_fp32_ref(q_27, k_27, v_27, sinks_27, sm_scale_27)
    ws_27 = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_27, 4, 1, True),), dtype=torch.uint8, device=dev)
    recv6_27 = torch.cat([q_27[:4].transpose(0, 1), k_27.transpose(0, 1), v_27.transpose(0, 1)], dim=1).contiguous()
    recv4_27 = q_27[4:8].transpose(0, 1).contiguous()
    out_27 = torch.empty((valid_27, hq_27, 128), dtype=torch.bfloat16, device=dev)
    for _ in range(32):
        sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
            recv6_27, sinks_27[:4].contiguous(), out_27, ws_27, valid_27, 4, 1,
            kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_27,
            sparse_top_p=0.92, sparse_local_radius=8, sparse_protected_tail=512,
        )
        sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
            recv4_27, sinks_27[4:8].contiguous(), out_27, ws_27, valid_27, 4, 0,
            kv_shared_reuse=True, out_h_lo=4, sm_scale=sm_scale_27,
            sparse_top_p=0.92, sparse_local_radius=8, sparse_protected_tail=512,
        )
    torch.cuda.synchronize(dev)
    cos_27 = F.cosine_similarity(out_27.float().flatten(), ref_27.flatten(), dim=0).item()
    print(f"[27] 4-chunk packed-QKV --sage-sparse top_p=0.92 (32 iters): cosine={cos_27:.6f}", flush=True)
    assert cos_27 > 0.995, f"4-chunk sparse cosine too low: {cos_27}"

    # 28. Concurrent 2-stream w4a16_linear_bf16_cpp stress + moe_down_i8_grp256 D_out=384 fallback parity
    M_28, K_28, N_28 = 1024, 512, 512
    x_28a = torch.randn((M_28, K_28), dtype=torch.bfloat16, device=dev) * 0.2
    x_28b = torch.randn((M_28, K_28), dtype=torch.bfloat16, device=dev) * 0.2
    q_28 = torch.randint(0, 256, (N_28, K_28 // 2), dtype=torch.uint8, device=dev)
    sr_28 = torch.randn((N_28, K_28 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    sc_28 = torch.randn((N_28,), dtype=torch.float32, device=dev) * 0.02
    cb_28 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    w_ref_28 = sm80_ext.unpack_w4a8_indexed_cpp(
        q_28.unsqueeze(0).contiguous(), sr_28.unsqueeze(0).contiguous(), sc_28.unsqueeze(0).contiguous(),
        cb_28, torch.zeros((1,), dtype=torch.int32, device=dev),
    )[0]
    ref_a_28 = F.linear(sm80_ext.fwht256_cpp(x_28a), w_ref_28)
    ref_b_28 = F.linear(sm80_ext.fwht256_cpp(x_28b), w_ref_28)
    serial_a_28 = sm80_ext.w4a16_linear_bf16_cpp(x_28a, q_28, sr_28, sc_28, cb_28, rot_size=256)
    serial_b_28 = sm80_ext.w4a16_linear_bf16_cpp(x_28b, q_28, sr_28, sc_28, cb_28, rot_size=256)
    torch.cuda.synchronize(dev)
    assert F.cosine_similarity(serial_a_28.float().flatten(), ref_a_28.float().flatten(), dim=0).item() > 0.99999
    assert F.cosine_similarity(serial_b_28.float().flatten(), ref_b_28.float().flatten(), dim=0).item() > 0.99999
    aux_s_28 = torch.cuda.Stream(device=dev)
    main_s_28 = torch.cuda.current_stream(dev)
    for it_28 in range(16):
        out_a_28 = sm80_ext.w4a16_linear_bf16_cpp(x_28a, q_28, sr_28, sc_28, cb_28, rot_size=256)
        with torch.cuda.stream(aux_s_28):
            out_b_28 = sm80_ext.w4a16_linear_bf16_cpp(x_28b, q_28, sr_28, sc_28, cb_28, rot_size=256)
        main_s_28.wait_stream(aux_s_28)
        assert torch.equal(out_a_28, serial_a_28), f"2-stream w4a16 main race at iter {it_28}"
        assert torch.equal(out_b_28, serial_b_28), f"2-stream w4a16 aux race at iter {it_28}"
    torch.cuda.synchronize(dev)
    print("[28a] 2-stream concurrent w4a16_linear_bf16 (16 iters): bit-exact on both streams", flush=True)

    B_28b, D_exp_28b, D_out_28b = 8, 512, 384
    counts_28b = [64 + 13 * e for e in range(B_28b)]
    M_28b = sum(counts_28b)
    h_i8_28b = torch.randint(-127, 128, (M_28b, D_exp_28b), dtype=torch.int8, device=dev)
    h_sc_28b = torch.rand((M_28b, D_exp_28b // 256), dtype=torch.float32, device=dev) * 0.02 + 0.001
    w_i8_28b = torch.randint(-127, 128, (B_28b, D_out_28b, D_exp_28b), dtype=torch.int8, device=dev)
    w_sc_28b = torch.rand((B_28b, D_out_28b), dtype=torch.float32, device=dev) * 0.02 + 0.001
    e_ids_28b = torch.randperm(B_28b, dtype=torch.int32, device=dev)
    tab_28b = build_tile_table_bm64_fast(counts_28b, dev, bm=128)
    out_28b = sm80_ext.moe_down_i8_grp256_cpp(
        h_i8_28b, h_sc_28b, w_i8_28b, w_sc_28b, e_ids_28b, tab_28b
    )
    ref_28b = torch.zeros((M_28b, D_out_28b), dtype=torch.float32, device=dev)
    e_ids_list_28b = e_ids_28b.cpu().tolist()
    for t_28b in tab_28b.cpu().tolist():
        s_28b, row_end_28b, le_28b = int(t_28b[0]), int(t_28b[1]), int(t_28b[2])
        e_28b = min(row_end_28b, s_28b + 128)
        src_e_28b = int(e_ids_list_28b[le_28b])
        acc_28b = torch.zeros((e_28b - s_28b, D_out_28b), dtype=torch.float32, device=dev)
        for g_28b in range(D_exp_28b // 256):
            acc_28b += (
                h_i8_28b[s_28b:e_28b, g_28b * 256:(g_28b + 1) * 256].float()
                @ w_i8_28b[le_28b, :, g_28b * 256:(g_28b + 1) * 256].float().t()
            ) * h_sc_28b[s_28b:e_28b, g_28b:g_28b + 1]
        ref_28b[s_28b:e_28b] = acc_28b * w_sc_28b[src_e_28b]
    cos_28b = F.cosine_similarity(out_28b.float().flatten(), ref_28b.flatten(), dim=0).item()
    print(f"[28b] moe_down_i8_grp256 D_out={D_out_28b} (non-256 fallback): cosine={cos_28b:.6f}", flush=True)
    assert cos_28b > 0.999, f"moe_down_i8_grp256 D_out=384 cosine too low: {cos_28b}"

    # 29. cache_taylor_add_i8_inplace rows>65535 (720p grid-stride) + FP8 subnormal-scale round-trip
    rows_29, D_29 = 70000, 64
    base_29 = torch.randn((rows_29, D_29), dtype=torch.bfloat16, device=dev)
    r0_29, s0_29 = sm80_ext.cache_quant_bf16_to_i8_cpp(
        torch.randn((rows_29, D_29), dtype=torch.bfloat16, device=dev)
    )
    r1_29, s1_29 = sm80_ext.cache_quant_bf16_to_i8_cpp(
        torch.randn((rows_29, D_29), dtype=torch.bfloat16, device=dev)
    )
    r2_29, s2_29 = sm80_ext.cache_quant_bf16_to_i8_cpp(
        torch.randn((rows_29, D_29), dtype=torch.bfloat16, device=dev)
    )
    x_29 = base_29.clone()
    sm80_ext.cache_taylor_add_i8_inplace_cpp(
        x_29, r0_29, s0_29, 1.15, r1_29, s1_29, -0.25, r2_29, s2_29, 0.10
    )
    ref_29 = (
        base_29.float()
        + 1.15 * r0_29.float() * s0_29[:, None]
        - 0.25 * r1_29.float() * s1_29[:, None]
        + 0.10 * r2_29.float() * s2_29[:, None]
    )
    cos_29a = F.cosine_similarity(x_29.float().flatten(), ref_29.flatten(), dim=0).item()
    print(f"[29a] taylor_add rows={rows_29}>65535: cosine={cos_29a:.6f}", flush=True)
    assert cos_29a > 0.9999, f"taylor_add rows>65535 cosine too low: {cos_29a}"

    x_29b = torch.randn((512, 512), dtype=torch.bfloat16, device=dev) * 1e-5
    fp8_29b, sc_29b = sm80_ext.bf16_to_fp8_grp128_cpp(x_29b)
    out_29b = sm80_ext.fp8_to_bf16_grp128_cpp(fp8_29b, sc_29b).view_as(x_29b)
    rel_29b = (
        (out_29b.float() - x_29b.float()).pow(2).sum().sqrt()
        / x_29b.float().pow(2).sum().sqrt().clamp(min=1e-12)
    ).item()
    print(f"[29b] fp8 grp128 subnormal-scale (x*1e-5) round-trip: rel_L2={rel_29b:.6f}", flush=True)
    assert rel_29b < 0.05, f"FP8 subnormal-scale rel_L2 too high: {rel_29b}"

    # 30. v0.4 Track D1: moe_build_batch_plan_gpu_v2 (skew + empty experts + empty slice + max_tiles clamp)
    counts_30 = [0] * 256
    for e_30 in range(256):
        if e_30 % 13 == 0 or e_30 % 17 == 0:
            counts_30[e_30] = 0
        else:
            counts_30[e_30] = int(15 + (e_30 * 97) % 400 + (e_30 // 16) ** 2 * 11)
    counts_gpu_30 = torch.tensor(counts_30, dtype=torch.int32, device=dev)
    lo_30, hi_30, bm_30, base_30 = 32, 48, 64, 7
    full_tiles_30 = sum((c + bm_30 - 1) // bm_30 for c in counts_30[lo_30:hi_30])
    for tag_30, s_off_30, s_cap_30, max_tiles_30 in [
        ("full", 0, 1024, 512),
        ("mid", 1024, 1024, 512),
        ("tail", 3000, 1024, 512),
        ("empty", 999999, 1024, 512),
        ("clamp", 0, 1024, 3),
    ]:
        e_ref_30, tab_ref_30, nt_ref_30, sm_ref_30 = _plan_v2_ref(
            counts_30, base_30, lo_30, hi_30, bm_30, s_off_30, s_cap_30, max_tiles_30
        )
        e_out_30 = torch.full((hi_30 - lo_30,), -1, dtype=torch.int32, device=dev)
        tab_out_30 = torch.full((max_tiles_30, 3), -1, dtype=torch.int32, device=dev)
        nt_out_30 = torch.full((1,), -1, dtype=torch.int32, device=dev)
        sm_out_30 = torch.full((2,), -1, dtype=torch.int32, device=dev)
        sm80_ext.moe_build_batch_plan_gpu_v2_cpp(
            counts_gpu_30, base_30, lo_30, hi_30, bm_30, s_off_30, s_cap_30,
            e_out_30, tab_out_30, nt_out_30, sm_out_30,
        )
        assert torch.equal(e_out_30.cpu(), torch.from_numpy(e_ref_30)), f"[30] {tag_30}: e_ids mismatch"
        assert torch.equal(nt_out_30.cpu(), torch.tensor([nt_ref_30], dtype=torch.int32)), (
            f"[30] {tag_30}: num_tiles {nt_out_30.item()} != {nt_ref_30}"
        )
        assert torch.equal(sm_out_30.cpu(), torch.from_numpy(sm_ref_30)), (
            f"[30] {tag_30}: slice_meta {sm_out_30.cpu().tolist()} != {sm_ref_30.tolist()}"
        )
        tab_ref_t_30 = torch.from_numpy(tab_ref_30)
        assert torch.equal(tab_out_30[:nt_ref_30].cpu(), tab_ref_t_30), f"[30] {tag_30}: tile_table mismatch"
        if tag_30 == "clamp":
            assert nt_ref_30 == min(full_tiles_30, max_tiles_30) and nt_ref_30 == max_tiles_30
    print(
        f"[30] moe_build_batch_plan_gpu_v2: bit-exact skew/empty/empty-slice/max_tiles clamp "
        f"(full_tiles={full_tiles_30}, clamp=3)",
        flush=True,
    )

    # 31. v0.4 Track D1 MoE v3 End-to-End Parity + Inline Gather + Fused FP32 Scatter + 0-Sync Plan
    S_31, D_in_31, D_exp_31, D_out_31, E_31, top_k_31 = 2048, 512, 2048, 512, 16, 8
    M_31 = S_31 * top_k_31
    lE_31 = 32
    cb_31 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    base_31 = 8
    e_ids_31 = torch.arange(base_31, base_31 + E_31, dtype=torch.int32, device=dev)
    gu_q_31 = torch.randint(0, 256, (lE_31, 2 * D_exp_31, D_in_31 // 2), dtype=torch.uint8, device=dev)
    gu_sr_31 = torch.randn((lE_31, 2 * D_exp_31, D_in_31 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc_31 = torch.randn((lE_31, 2 * D_exp_31), dtype=torch.float32, device=dev) * 0.02
    dn_q_31 = torch.randint(0, 256, (lE_31, D_out_31, D_exp_31 // 2), dtype=torch.uint8, device=dev)
    dn_sr_31 = torch.randn((lE_31, D_out_31, D_exp_31 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_31 = torch.randn((lE_31, D_out_31), dtype=torch.float32, device=dev) * 0.02
    w_gu_i8_31 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_31, gu_sr_31, cb_31, e_ids_31)
    w_dn_i8_31 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_31, dn_sr_31, cb_31, e_ids_31)
    w_gu_ref_31 = sm80_ext.unpack_w4a8_indexed_cpp(gu_q_31, gu_sr_31, gu_sc_31, cb_31, e_ids_31).float()
    w_dn_ref_31 = sm80_ext.unpack_w4a8_indexed_cpp(dn_q_31, dn_sr_31, dn_sc_31, cb_31, e_ids_31).float()
    x_31 = torch.randn((S_31, D_in_31), dtype=torch.bfloat16, device=dev) * 0.3
    head_x_i8_31, head_x_sc_31 = sm80_ext.fwht256_to_i8_blk256_cpp(x_31)
    g_31 = torch.Generator(device=dev).manual_seed(1234)
    scores_31 = torch.rand((S_31, E_31), generator=g_31, device=dev)
    topv_31, topi_31 = scores_31.topk(top_k_31, dim=-1)
    wts_unsorted_31 = (topv_31 / topv_31.sum(-1, keepdim=True)).float().reshape(-1)
    toks_unsorted_31 = torch.arange(S_31, device=dev).unsqueeze(1).expand(-1, top_k_31).reshape(-1).int()
    exp_unsorted_31 = topi_31.reshape(-1).int()
    order_31 = torch.argsort(exp_unsorted_31, stable=True)
    sorted_toks_31 = toks_unsorted_31[order_31].contiguous()
    sorted_wts_31 = wts_unsorted_31[order_31].contiguous()
    exp_sorted_31 = exp_unsorted_31[order_31].contiguous()
    counts_31 = torch.bincount(exp_unsorted_31, minlength=E_31).int().cpu().tolist()
    tab_64_31 = build_tile_table_bm64_fast(counts_31, dev, bm=64)
    tok_off_zero_31 = torch.zeros((1,), dtype=torch.int32, device=dev)

    # Exact FP32 reference: gather -> gate_up -> SwiGLU7 -> FWHT-256 -> down -> weighted_scatter_add
    h256_f_31 = get_hadamard(256, dev).float()
    x_rot_f_31 = (x_31.float().reshape(S_31, D_in_31 // 256, 256) @ h256_f_31).reshape(S_31, D_in_31)
    out_ref_31 = torch.zeros((S_31, D_out_31), dtype=torch.float32, device=dev)
    h_rot_by_e_31 = []
    prev_tf32_31 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for e_local_31 in range(E_31):
            m_e_31 = exp_sorted_31 == e_local_31
            t_e_31 = sorted_toks_31[m_e_31].long()
            gu_31 = x_rot_f_31.index_select(0, t_e_31) @ w_gu_ref_31[e_local_31].t()
            g_31r = gu_31[:, :D_exp_31].clamp(max=7.0)
            u_31r = gu_31[:, D_exp_31:].clamp(min=-7.0, max=7.0)
            h_31r = g_31r * torch.sigmoid(1.702 * g_31r) * (u_31r + 1.0)
            h_rot_31 = (h_31r.reshape(-1, D_exp_31 // 256, 256) @ h256_f_31).reshape(-1, D_exp_31)
            h_rot_by_e_31.append((m_e_31, h_rot_31))
            y_31 = h_rot_31 @ w_dn_ref_31[e_local_31].t()
            out_ref_31.index_add_(0, t_e_31, y_31 * sorted_wts_31[m_e_31].unsqueeze(1))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_31

    # v0.2 INT8 MoE reference (separate gather + gate_up + down + scatter; v0.2 uses BM=128 tiles!)
    tab_128_31 = build_tile_table_bm64_fast(counts_31, dev, bm=128)
    rows_i8_31, rows_sc_31 = sm80_ext.gather_rows_i8_blk256_cpp(head_x_i8_31, head_x_sc_31, sorted_toks_31)
    h_i8_v02_31, h_sc_v02_31 = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
        rows_i8_31, rows_sc_31, w_gu_i8_31, gu_sc_31, e_ids_31, tab_128_31
    )
    dn_v02_31 = sm80_ext.moe_down_i8_blk256_cpp(
        h_i8_v02_31, h_sc_v02_31, w_dn_i8_31, dn_sc_31, e_ids_31, tab_128_31
    )
    out_v02_31 = torch.zeros((S_31, D_out_31), dtype=torch.float32, device=dev)
    out_v02_31.index_add_(0, sorted_toks_31.long(), dn_v02_31.float() * sorted_wts_31.unsqueeze(1))

    # Mode 1: v3 mode_tile=1 (32x256), inline gather + fused FP32 scatter + host tile table
    out_v3_1_31 = torch.zeros((S_31, D_out_31), dtype=torch.float32, device=dev)
    h_i8_v3_31, h_sc_v3_31 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v3_cpp(
        head_x_i8_31, head_x_sc_31, w_gu_i8_31, gu_sc_31, e_ids_31, tab_64_31,
        tok_idx=sorted_toks_31, tok_off_gpu=tok_off_zero_31, max_rows=M_31,
    )
    sm80_ext.moe_down_scatter_i8_v3_cpp(
        h_i8_v3_31, h_sc_v3_31, w_dn_i8_31, dn_sc_31, e_ids_31, tab_64_31,
        out_buf=out_v3_1_31, tok_idx=sorted_toks_31, wts=sorted_wts_31,
        tok_off_gpu=tok_off_zero_31, mode_tile=1,
    )
    cos_31a_fp32 = F.cosine_similarity(out_v3_1_31.flatten(), out_ref_31.flatten(), dim=0).item()
    cos_31a_v02 = F.cosine_similarity(out_v3_1_31.flatten(), out_v02_31.flatten(), dim=0).item()
    print(
        f"[31a] MoE v3 32x256 inline-gather + fused-FP32-scatter: "
        f"cos_fp32={cos_31a_fp32:.6f} cos_v02={cos_31a_v02:.6f}",
        flush=True,
    )
    assert cos_31a_fp32 >= 0.996, f"[31a] v3 vs FP32 cosine too low: {cos_31a_fp32}"
    assert cos_31a_v02 >= 0.999, f"[31a] v3 vs v0.2 cosine too low: {cos_31a_v02}"

    # Mode 2: v3 mode_tile=2 (64x128), inline gather + fused FP32 scatter
    out_v3_2_31 = torch.zeros((S_31, D_out_31), dtype=torch.float32, device=dev)
    sm80_ext.moe_down_scatter_i8_v3_cpp(
        h_i8_v3_31, h_sc_v3_31, w_dn_i8_31, dn_sc_31, e_ids_31, tab_64_31,
        out_buf=out_v3_2_31, tok_idx=sorted_toks_31, wts=sorted_wts_31,
        tok_off_gpu=tok_off_zero_31, mode_tile=2,
    )
    cos_31b = F.cosine_similarity(out_v3_2_31.flatten(), out_v3_1_31.flatten(), dim=0).item()
    print(f"[31b] MoE v3 64x128 vs 32x256: cosine={cos_31b:.6f}", flush=True)
    assert cos_31b >= 0.9999, f"[31b] 64x128 vs 32x256 cosine too low: {cos_31b}"

    # Mode 3: v3 with moe_build_batch_plan_gpu_v2_cpp (num_tiles_gpu + tok_off_gpu) over 2 slices
    counts_256_31 = torch.zeros((256,), dtype=torch.int32, device=dev)
    counts_256_31[:E_31] = torch.tensor(counts_31, dtype=torch.int32, device=dev)
    out_v3_plan_31 = torch.zeros((S_31, D_out_31), dtype=torch.float32, device=dev)
    for s_off_31 in (0, M_31 // 2):
        e_out_31 = torch.empty((E_31,), dtype=torch.int32, device=dev)
        tab_out_31 = torch.empty((512, 3), dtype=torch.int32, device=dev)
        nt_out_31 = torch.empty((1,), dtype=torch.int32, device=dev)
        sm_out_31 = torch.empty((2,), dtype=torch.int32, device=dev)
        sm80_ext.moe_build_batch_plan_gpu_v2_cpp(
            counts_256_31, base_31, 0, E_31, 64, s_off_31, M_31 // 2,
            e_out_31, tab_out_31, nt_out_31, sm_out_31,
        )
        tok_off_31 = sm_out_31[:1].contiguous()
        slice_rows_31 = M_31 // 2
        h_i8_p_31, h_sc_p_31 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v3_cpp(
            head_x_i8_31, head_x_sc_31, w_gu_i8_31, gu_sc_31, e_out_31, tab_out_31,
            tok_idx=sorted_toks_31, tok_off_gpu=tok_off_31, num_tiles_gpu=nt_out_31,
            max_rows=slice_rows_31,
        )
        sm80_ext.moe_down_scatter_i8_v3_cpp(
            h_i8_p_31, h_sc_p_31, w_dn_i8_31, dn_sc_31, e_out_31, tab_out_31,
            out_buf=out_v3_plan_31, tok_idx=sorted_toks_31, wts=sorted_wts_31,
            tok_off_gpu=tok_off_31, num_tiles_gpu=nt_out_31, mode_tile=1,
        )
    max_abs_31c = (out_v3_plan_31 - out_v3_1_31).abs().max().item()
    cos_31c = F.cosine_similarity(out_v3_plan_31.flatten(), out_v3_1_31.flatten(), dim=0).item()
    print(f"[31c] MoE v3 0-sync GPU plan 2-slice vs host plan: max_abs={max_abs_31c:.6e} cosine={cos_31c:.8f}", flush=True)
    assert max_abs_31c < 1e-4 and cos_31c >= 0.999999, f"[31c] 0-sync plan mismatch: {max_abs_31c} {cos_31c}"

    # Mode 4: v3 D_out=384 non-256 fallback (mode_tile=0, tok_idx=None, BF16 output)
    D_out_31d = 384
    dn_q_31d = torch.randint(0, 256, (lE_31, D_out_31d, D_exp_31 // 2), dtype=torch.uint8, device=dev)
    dn_sr_31d = torch.randn((lE_31, D_out_31d, D_exp_31 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_31d = torch.randn((lE_31, D_out_31d), dtype=torch.float32, device=dev) * 0.02
    w_dn_i8_31d = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_31d, dn_sr_31d, cb_31, e_ids_31)
    w_dn_ref_31d = sm80_ext.unpack_w4a8_indexed_cpp(dn_q_31d, dn_sr_31d, dn_sc_31d, cb_31, e_ids_31).float()
    out_ref_31d = torch.empty((M_31, D_out_31d), dtype=torch.float32, device=dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for e_local_31, (m_e_31, h_rot_31) in enumerate(h_rot_by_e_31):
            out_ref_31d[m_e_31] = h_rot_31 @ w_dn_ref_31d[e_local_31].t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_31
    h_i8_31d, h_sc_31d = sm80_ext.moe_gate_up_swiglu_fwht_i8_v3_cpp(
        head_x_i8_31, head_x_sc_31, w_gu_i8_31, gu_sc_31, e_ids_31, tab_64_31,
        tok_idx=sorted_toks_31, tok_off_gpu=tok_off_zero_31, max_rows=M_31,
    )
    out_bf16_31d = torch.empty((M_31, D_out_31d), dtype=torch.bfloat16, device=dev)
    out_31d = sm80_ext.moe_down_scatter_i8_v3_cpp(
        h_i8_31d, h_sc_31d, w_dn_i8_31d, dn_sc_31d, e_ids_31, tab_64_31,
        out_buf=out_bf16_31d, tok_idx=None, wts=None, tok_off_gpu=None, mode_tile=0,
    )
    if out_31d is None:
        out_31d = out_bf16_31d
    cos_31d = F.cosine_similarity(out_31d.float().flatten(), out_ref_31d.flatten(), dim=0).item()
    print(f"[31d] MoE v3 D_out={D_out_31d} non-256 fallback (BF16 out): cosine={cos_31d:.6f}", flush=True)
    assert cos_31d >= 0.997, f"[31d] D_out=384 cosine too low: {cos_31d}"

    # [31e] Microbench: realistic MAGI-2 batch (S=32344, E=16, M=16172, D_in=512, D_exp=2048)
    S_31e, M_31e, E_31e, D_in_31e, D_exp_31e, D_out_31e = 32344, 16172, 16, 512, 2048, 512
    counts_31e = [int(1010 + ((e * 137) % 41) - 20) for e in range(E_31e)]
    counts_31e[-1] += M_31e - sum(counts_31e)
    tab_64_31e = build_tile_table_bm64_fast(counts_31e, dev, bm=64)
    tab_128_31e = build_tile_table_bm64_fast(counts_31e, dev, bm=128)
    e_ids_31e = torch.arange(E_31e, dtype=torch.int32, device=dev)
    head_x_i8_31e = torch.randint(-127, 128, (S_31e, D_in_31e), dtype=torch.int8, device=dev)
    head_x_sc_31e = torch.rand((S_31e,), dtype=torch.float32, device=dev) * 0.02 + 0.001
    sorted_toks_31e = torch.randint(0, S_31e, (M_31e,), dtype=torch.int32, device=dev)
    sorted_wts_31e = torch.rand((M_31e,), dtype=torch.float32, device=dev) / E_31e
    gu_sc_31e = torch.randn((E_31e, 2 * D_exp_31e), dtype=torch.float32, device=dev) * 0.02
    dn_sc_31e = torch.randn((E_31e, D_out_31e), dtype=torch.float32, device=dev) * 0.02
    w_gu_i8_31e = torch.randint(-127, 128, (E_31e, 2 * D_exp_31e, D_in_31e), dtype=torch.int8, device=dev)
    w_dn_i8_31e = torch.randint(-127, 128, (E_31e, D_out_31e, D_exp_31e), dtype=torch.int8, device=dev)
    out_f32_31e = torch.zeros((S_31e, D_out_31e), dtype=torch.float32, device=dev)

    def _v02_bench_31e():
        x_i8, x_sc = sm80_ext.gather_rows_i8_blk256_cpp(head_x_i8_31e, head_x_sc_31e, sorted_toks_31e)
        h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
            x_i8, x_sc, w_gu_i8_31e, gu_sc_31e, e_ids_31e, tab_128_31e
        )
        dn = sm80_ext.moe_down_i8_blk256_cpp(h_i8, h_sc, w_dn_i8_31e, dn_sc_31e, e_ids_31e, tab_128_31e)
        sm80_ext.weighted_scatter_add_i32_cpp(dn, sorted_toks_31e, sorted_wts_31e, out_f32_31e)

    def _v3_bench_31e(mode_tile):
        h_i8, h_sc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v3_cpp(
            head_x_i8_31e, head_x_sc_31e, w_gu_i8_31e, gu_sc_31e, e_ids_31e, tab_64_31e,
            tok_idx=sorted_toks_31e, tok_off_gpu=tok_off_zero_31, max_rows=M_31e,
        )
        sm80_ext.moe_down_scatter_i8_v3_cpp(
            h_i8, h_sc, w_dn_i8_31e, dn_sc_31e, e_ids_31e, tab_64_31e,
            out_buf=out_f32_31e, tok_idx=sorted_toks_31e, wts=sorted_wts_31e,
            tok_off_gpu=tok_off_zero_31, mode_tile=mode_tile,
        )

    ms_v02_31e = bench(_v02_bench_31e, 3, 10)
    ms_v3_1_31e = bench(lambda: _v3_bench_31e(1), 3, 10)
    ms_v3_2_31e = bench(lambda: _v3_bench_31e(2), 3, 10)
    tops_31e = 6.0 * M_31e * D_exp_31e * D_in_31e
    print(
        f"[31e] MoE microbench S={S_31e} M={M_31e} E={E_31e}: "
        f"v0.2={ms_v02_31e:.2f}ms ({tops_31e / (ms_v02_31e * 1e-3) / 1e12:.1f} TOPS) | "
        f"v0.4 32x256={ms_v3_1_31e:.2f}ms ({tops_31e / (ms_v3_1_31e * 1e-3) / 1e12:.1f} TOPS, "
        f"{ms_v02_31e / ms_v3_1_31e:.2f}x) | "
        f"v0.4 64x128={ms_v3_2_31e:.2f}ms ({tops_31e / (ms_v3_2_31e * 1e-3) / 1e12:.1f} TOPS, "
        f"{ms_v02_31e / ms_v3_2_31e:.2f}x)",
        flush=True,
    )

    # 32. v0.4 Track D2 Sage-2 v4.1 Single-Pass KV Stats & Double-Buffered Dense BN=128 Parity
    valid_32, hq_32, hkv_32 = 4131, 8, 1
    sm_scale_32 = 128 ** -0.5
    q_32 = torch.randn((hq_32, valid_32, 128), dtype=torch.bfloat16, device=dev) * 0.5
    k_32 = torch.randn((hkv_32, valid_32, 128), dtype=torch.bfloat16, device=dev) * 0.5
    v_32 = torch.randn((hkv_32, valid_32, 128), dtype=torch.bfloat16, device=dev) * 0.5
    v_32[:, 17::97, :] *= 8.0  # outlier V rows stress exact V_min/V_max identity
    sinks_32 = torch.randn((hq_32,), dtype=torch.float32, device=dev) * 0.5
    ref_32 = _sage_fp32_ref(q_32, k_32, v_32, sinks_32, sm_scale_32)
    ws_32 = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_32, hq_32, hkv_32, False),), dtype=torch.uint8, device=dev)
    out_hnd_32 = torch.empty((valid_32, hq_32, 128), dtype=torch.bfloat16, device=dev)
    sm80_ext.sage_attn_v4_d128_cpp(
        q_32, k_32, v_32, sinks_32, out_hnd_32, ws_32,
        out_h_lo=0, sm_scale=sm_scale_32, sparse_top_p=1.0,
    )
    recv6_32 = torch.cat([q_32[:4].transpose(0, 1), k_32.transpose(0, 1), v_32.transpose(0, 1)], dim=1).contiguous()
    recv4_32 = q_32[4:8].transpose(0, 1).contiguous()
    out_pack_32 = torch.empty_like(out_hnd_32)
    sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
        recv6_32, sinks_32[:4].contiguous(), out_pack_32, ws_32, valid_32, 4, 1,
        kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_32, sparse_top_p=1.0,
    )
    sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
        recv4_32, sinks_32[4:8].contiguous(), out_pack_32, ws_32, valid_32, 4, 0,
        kv_shared_reuse=True, out_h_lo=4, sm_scale=sm_scale_32, sparse_top_p=1.0,
    )
    assert torch.equal(out_pack_32, out_hnd_32), "[32] packed kv_shared_reuse != HND dense (V_min/V_max identity broken!)"
    cos_32 = F.cosine_similarity(out_hnd_32.float().flatten(), ref_32.flatten(), dim=0).item()
    max_abs_32 = (out_hnd_32.float() - ref_32).abs().max().item()
    print(
        f"[32a] sage_v4.1 dense BN=128 valid={valid_32} (unaligned tail + V outliers): "
        f"cosine={cos_32:.6f} max_abs={max_abs_32:.5f} | packed kv_shared_reuse bit-exact",
        flush=True,
    )
    assert cos_32 >= 0.997 and max_abs_32 <= 0.5, f"[32a] dense parity failed: cos={cos_32} max_abs={max_abs_32}"
    ms_32 = bench(
        lambda: sm80_ext.sage_attn_v4_d128_cpp(
            q_32, k_32, v_32, sinks_32, out_hnd_32, ws_32,
            out_h_lo=0, sm_scale=sm_scale_32, sparse_top_p=1.0,
        ),
        3, 10,
    )
    tops_32 = 4.0 * hq_32 * valid_32 * valid_32 * 128 / (ms_32 * 1e-3) / 1e12
    print(f"[32b] sage_v4.1 dense BN=128 valid={valid_32}: {ms_32:.3f}ms ({tops_32:.1f} TOPS)", flush=True)

    # 33. v0.4 Track D2 Sage-2 v4.1 Paired-Block BN=128 Sparse Parity (even/odd n_act, tail masking)
    def _make_sage_sparse_inputs_33(valid):
        n_kblk = (valid + 63) // 64
        centers = torch.randn((n_kblk, 128), dtype=torch.float32, device=dev)
        k_rows = []
        for kb in range(n_kblk):
            cnt = min(64, valid - kb * 64)
            if cnt <= 0:
                break
            k_rows.append(centers[kb].unsqueeze(0).expand(cnt, 128) + 0.05 * torch.randn((cnt, 128), device=dev))
        k_t = torch.cat(k_rows, dim=0).bfloat16().unsqueeze(0)
        q_rows = []
        for qb in range((valid + 127) // 128):
            cnt = min(128, valid - qb * 128)
            if cnt <= 0:
                break
            kb_dom = min(2 * qb + 1, n_kblk - 1)
            q_rows.append(2.0 * centers[kb_dom].unsqueeze(0).expand(cnt, 128) + 0.05 * torch.randn((cnt, 128), device=dev))
        q_t = torch.cat(q_rows, dim=0).bfloat16().unsqueeze(0).expand(8, -1, -1).contiguous()
        v_t = torch.randn((1, valid, 128), dtype=torch.bfloat16, device=dev) * 0.5
        sinks_t = torch.randn((8,), dtype=torch.float32, device=dev) * 0.5
        return q_t, k_t, v_t, sinks_t

    bn64_prev_33 = os.environ.get("MAGI2_SAGE_SPARSE_BN64")
    try:
        os.environ.pop("MAGI2_SAGE_SPARSE_BN64", None)
        for valid_33 in (4096, 4131):
            q_33, k_33, v_33, sinks_33 = _make_sage_sparse_inputs_33(valid_33)
            ws_dense_33 = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_33, 8, 1, False),), dtype=torch.uint8, device=dev)
            ws_sparse_33 = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_33, 8, 1, True),), dtype=torch.uint8, device=dev)
            out_33 = torch.empty((valid_33, 8, 128), dtype=torch.bfloat16, device=dev)
            sm80_ext.sage_attn_v4_d128_cpp(
                q_33, k_33, v_33, sinks_33, out_33, ws_sparse_33,
                out_h_lo=0, sm_scale=sm_scale_32,
                sparse_top_p=0.92, sparse_local_radius=8, sparse_protected_tail=512,
            )
            ref_33 = _sage_sparse_fp32_ref(q_33, k_33, v_33, sinks_33, sm_scale_32, 0.92, 8, 512)
            cos_33 = F.cosine_similarity(out_33.float().flatten(), ref_33.flatten(), dim=0).item()
            tail_33 = slice(valid_33 - 512, valid_33)
            cos_tail_33 = F.cosine_similarity(out_33[tail_33].float().flatten(), ref_33[tail_33].flatten(), dim=0).item()
            print(
                f"[33a] paired BN=128 sparse valid={valid_33} (n_act={valid_33 % 64}): "
                f"cosine={cos_33:.6f} cosine_tail={cos_tail_33:.6f}",
                flush=True,
            )
            assert cos_33 >= 0.997, f"[33a] valid={valid_33} sparse cosine too low: {cos_33}"
            assert cos_tail_33 >= 0.998, f"[33a] valid={valid_33} tail cosine too low: {cos_tail_33}"
            out_bn64_33 = torch.empty_like(out_33)
            os.environ["MAGI2_SAGE_SPARSE_BN64"] = "1"
            sm80_ext.sage_attn_v4_d128_cpp(
                q_33, k_33, v_33, sinks_33, out_bn64_33, ws_sparse_33,
                out_h_lo=0, sm_scale=sm_scale_32,
                sparse_top_p=0.92, sparse_local_radius=8, sparse_protected_tail=512,
            )
            os.environ.pop("MAGI2_SAGE_SPARSE_BN64", None)
            cos_bn64_33 = F.cosine_similarity(out_33.float().flatten(), out_bn64_33.float().flatten(), dim=0).item()
            print(f"[33b] paired BN=128 vs BN=64 sparse valid={valid_33}: cosine={cos_bn64_33:.6f}", flush=True)
            assert cos_bn64_33 >= 0.999, f"[33b] BN=128 vs BN=64 parity too low: {cos_bn64_33}"
    finally:
        if bn64_prev_33 is None:
            os.environ.pop("MAGI2_SAGE_SPARSE_BN64", None)
        else:
            os.environ["MAGI2_SAGE_SPARSE_BN64"] = bn64_prev_33

    # [33c] 16K microbench: dense BN=128 vs paired sparse BN=128
    valid_33c, hq_33c, hkv_33c = 16384, 4, 1
    n_kblk_33c = valid_33c // 64
    centers_33c = torch.randn((n_kblk_33c, 128), dtype=torch.float32, device=dev)
    k_33c = centers_33c.repeat_interleave(64, dim=0).bfloat16().unsqueeze(0)
    q_rows_33c = []
    for qb_33c in range(valid_33c // 128):
        kb_dom_33c = min(2 * qb_33c + 1, n_kblk_33c - 1)
        q_rows_33c.append(
            2.0 * centers_33c[kb_dom_33c].unsqueeze(0).expand(128, 128)
            + 0.05 * torch.randn((128, 128), device=dev)
        )
    q_33c = torch.cat(q_rows_33c, dim=0).bfloat16().unsqueeze(0).expand(hq_33c, -1, -1).contiguous()
    v_33c = torch.randn((hkv_33c, valid_33c, 128), dtype=torch.bfloat16, device=dev) * 0.5
    sinks_33c = torch.randn((hq_33c,), dtype=torch.float32, device=dev) * 0.5
    ws_dense_33c = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_33c, hq_33c, hkv_33c, False),), dtype=torch.uint8, device=dev)
    ws_sparse_33c = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_33c, hq_33c, hkv_33c, True),), dtype=torch.uint8, device=dev)
    out_33c = torch.empty((valid_33c, hq_33c, 128), dtype=torch.bfloat16, device=dev)
    ms_dense_33c = bench(
        lambda: sm80_ext.sage_attn_v4_d128_cpp(
            q_33c, k_33c, v_33c, sinks_33c, out_33c, ws_dense_33c,
            out_h_lo=0, sm_scale=sm_scale_32, sparse_top_p=1.0,
        ),
        2, 5,
    )
    ms_sparse_33c = bench(
        lambda: sm80_ext.sage_attn_v4_d128_cpp(
            q_33c, k_33c, v_33c, sinks_33c, out_33c, ws_sparse_33c,
            out_h_lo=0, sm_scale=sm_scale_32,
            sparse_top_p=0.92, sparse_local_radius=8, sparse_protected_tail=512,
        ),
        2, 5,
    )
    print(
        f"[33c] valid={valid_33c} hq={hq_33c}: dense BN=128={ms_dense_33c:.2f}ms | "
        f"paired sparse BN=128={ms_sparse_33c:.2f}ms ({ms_dense_33c / ms_sparse_33c:.2f}x)",
        flush=True,
    )

    # 34. v0.4 Track D3 Split W_qkv & Split W_split Permutation + Bit-Exact Equivalence
    rows_34, D_h_34, hq_34, hkv_34 = 512, 128, 16, 2
    qkv_34 = torch.randn((rows_34, (4 * hq_34 + 8 * hkv_34) * D_h_34), dtype=torch.bfloat16, device=dev)
    qw_34 = torch.randn((3 * D_h_34,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    kw_34 = torch.randn((3 * D_h_34,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    inv_perm_34 = torch.randperm(rows_34, device=dev, dtype=torch.int64)
    rope_34 = torch.randn((rows_34, 96), dtype=torch.float32, device=dev) * 0.3
    sizes_34 = [256, 128]
    chunks_34 = ((0, 4, 0, 1), (4, 4, 0, 0), (8, 4, 1, 1), (12, 4, 0, 0))
    send_ref_34 = []
    for q_lo_34, q_cnt_34, kv_lo_34, kv_cnt_34 in chunks_34:
        sb = torch.empty((4, rows_34, q_cnt_34 + 2 * kv_cnt_34, D_h_34), dtype=torch.bfloat16, device=dev)
        sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
            qkv_34, qw_34, kw_34, inv_perm_34, rope_34, sb,
            hq_34, hkv_34, q_lo_34, q_cnt_34, kv_lo_34, kv_cnt_34, sizes_34,
        )
        send_ref_34.append(sb)

    # Split [512, 10240] -> (qkv_c0 [512, 3072] with hq=4,hkv=1; qkv_rest [512, 7168] with hq=12,hkv=1)
    qkv3_34 = qkv_34.view(rows_34, 4 * hq_34 + 8 * hkv_34, D_h_34)
    c0_heads_34 = [r * hq_34 + j for r in range(4) for j in range(4)]
    c0_heads_34 += [4 * hq_34 + r * hkv_34 for r in range(4)]
    c0_heads_34 += [4 * hq_34 + 4 * hkv_34 + r * hkv_34 for r in range(4)]
    rest_heads_34 = [r * hq_34 + 4 + j for r in range(4) for j in range(12)]
    rest_heads_34 += [4 * hq_34 + r * hkv_34 + 1 for r in range(4)]
    rest_heads_34 += [4 * hq_34 + 4 * hkv_34 + r * hkv_34 + 1 for r in range(4)]
    qkv_c0_34 = qkv3_34.index_select(1, torch.tensor(c0_heads_34, dtype=torch.int64, device=dev)).reshape(rows_34, 3072).contiguous()
    qkv_rest_34 = qkv3_34.index_select(1, torch.tensor(rest_heads_34, dtype=torch.int64, device=dev)).reshape(rows_34, 7168).contiguous()
    split_chunks_34 = [
        (qkv_c0_34, 4, 1, 0, 4, 0, 1),
        (qkv_rest_34, 12, 1, 0, 4, 0, 0),
        (qkv_rest_34, 12, 1, 4, 4, 0, 1),
        (qkv_rest_34, 12, 1, 8, 4, 0, 0),
    ]
    for ci_34, (buf_34, hq_s_34, hkv_s_34, q_lo_34, q_cnt_34, kv_lo_34, kv_cnt_34) in enumerate(split_chunks_34):
        sb_34 = torch.empty((4, rows_34, q_cnt_34 + 2 * kv_cnt_34, D_h_34), dtype=torch.bfloat16, device=dev)
        sm80_ext.qkv_norm_rope_pack_s2h_chunk_cpp(
            buf_34, qw_34, kw_34, inv_perm_34, rope_34, sb_34,
            hq_s_34, hkv_s_34, q_lo_34, q_cnt_34, kv_lo_34, kv_cnt_34, sizes_34,
        )
        assert torch.equal(sb_34, send_ref_34[ci_34]), f"[34a] split W_qkv chunk {ci_34} not bit-exact!"
    print("[34a] split W_qkv [512,10240]->(3072,7168): 4/4 packed-QKV Send chunks bit-exact", flush=True)

    # Split [512, 8192] -> (x_h0 [512, 2048] with lH=1; x_rest [512, 6144] with lH=3)
    ws_34, lH_34, D_34 = 4, 4, 512
    x_shd_34 = torch.randn((rows_34, ws_34 * lH_34, D_34), dtype=torch.bfloat16, device=dev)
    send_head_ref_34 = []
    for head_idx_34 in range(lH_34):
        sh_34 = torch.empty((ws_34, rows_34, D_34), dtype=torch.bfloat16, device=dev)
        sm80_ext.moe_extract_head_s2h_cpp(x_shd_34, sh_34, head_idx_34, ws=ws_34)
        send_head_ref_34.append(sh_34)
    x4_34 = x_shd_34.view(rows_34, ws_34, lH_34, D_34)
    x_h0_34 = x4_34[:, :, :1, :].reshape(rows_34, ws_34 * 1, D_34).contiguous()
    x_rest_34 = x4_34[:, :, 1:, :].reshape(rows_34, ws_34 * 3, D_34).contiguous()
    for head_idx_34 in range(lH_34):
        buf_34 = x_h0_34 if head_idx_34 == 0 else x_rest_34
        sub_idx_34 = 0 if head_idx_34 == 0 else head_idx_34 - 1
        sh_34 = torch.empty((ws_34, rows_34, D_34), dtype=torch.bfloat16, device=dev)
        sm80_ext.moe_extract_head_s2h_cpp(buf_34, sh_34, sub_idx_34, ws=ws_34)
        assert torch.equal(sh_34, send_head_ref_34[head_idx_34]), (
            f"[34b] split W_split head {head_idx_34} not bit-exact!"
        )
    print("[34b] split W_split [512,8192]->(2048,6144): 4/4 head-extract Send tensors bit-exact", flush=True)

    # 35. v0.4.1 Track D1-v3.1 Per-Token INT8 MoE Exact Parity & Coalesced Scatter Gate
    # [35a] Exact parity: unaligned tail sizes, uneven expert counts, indirect + contiguous gather
    S_35, M_35, E_35, D_in_35, D_exp_35, D_out_35 = 768, 2111, 8, 512, 2048, 512
    lE_35 = 32
    cb_35 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    # Non-identity e_ids from a 32-expert bank to exercise local_e != src_e scale-table indexing.
    e_ids_35 = torch.randperm(lE_35, dtype=torch.int32, device=dev)[:E_35].contiguous()
    gu_q_35 = torch.randint(0, 256, (lE_35, 2 * D_exp_35, D_in_35 // 2), dtype=torch.uint8, device=dev)
    gu_sr_35 = torch.randn((lE_35, 2 * D_exp_35, D_in_35 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc_35 = torch.randn((lE_35, 2 * D_exp_35), dtype=torch.float32, device=dev) * 0.02
    dn_q_35 = torch.randint(0, 256, (lE_35, D_out_35, D_exp_35 // 2), dtype=torch.uint8, device=dev)
    dn_sr_35 = torch.randn((lE_35, D_out_35, D_exp_35 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_35 = torch.randn((lE_35, D_out_35), dtype=torch.float32, device=dev) * 0.02
    w_gu_i8_35 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_35, gu_sr_35, cb_35, e_ids_35)
    w_dn_i8_35 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_35, dn_sr_35, cb_35, e_ids_35)
    head_x_i8_35 = torch.randint(-127, 128, (S_35, D_in_35), dtype=torch.int8, device=dev)
    head_x_sc_35 = torch.rand((S_35,), dtype=torch.float32, device=dev) * 0.02 + 0.001
    counts_35 = [int(160 + (e * 53) % 180) for e in range(E_35)]
    counts_35[-1] += M_35 - sum(counts_35)
    assert sum(counts_35) == M_35 and all(c > 0 for c in counts_35)
    tab_128_35 = build_tile_table_bm64_fast(counts_35, dev, bm=128)
    sorted_toks_35 = torch.randint(0, S_35, (M_35,), dtype=torch.int32, device=dev)
    sorted_wts_35 = torch.rand((M_35,), dtype=torch.float32, device=dev) / E_35

    # v0.2 reference chain (gather -> gate_up -> down -> weighted scatter)
    x_i8_v02_35, x_sc_v02_35 = sm80_ext.gather_rows_i8_blk256_cpp(head_x_i8_35, head_x_sc_35, sorted_toks_35)
    h_i8_v02_35, h_sc_v02_35 = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
        x_i8_v02_35, x_sc_v02_35, w_gu_i8_35, gu_sc_35, e_ids_35, tab_128_35
    )
    # v3.1 indirect gather gate_up bit-exact vs v0.2
    h_i8_v31_35, h_sc_v31_35 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v31_cpp(
        head_x_i8_35, head_x_sc_35, w_gu_i8_35, gu_sc_35, e_ids_35, tab_128_35,
        tok_idx=sorted_toks_35, max_rows=M_35,
    )
    assert torch.equal(h_i8_v31_35, h_i8_v02_35), "[35a] gate_up_v31 indirect gather h_i8 not bit-exact vs v0.2!"
    assert torch.equal(h_sc_v31_35, h_sc_v02_35), "[35a] gate_up_v31 indirect gather h_sc not bit-exact vs v0.2!"
    # v3.1 contiguous mode (tok_idx=None) on gathered rows bit-exact vs v0.2
    h_i8_v31c_35, h_sc_v31c_35 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v31_cpp(
        x_i8_v02_35, x_sc_v02_35, w_gu_i8_35, gu_sc_35, e_ids_35, tab_128_35,
        tok_idx=None, max_rows=M_35,
    )
    assert torch.equal(h_i8_v31c_35, h_i8_v02_35), "[35a] gate_up_v31 contiguous h_i8 not bit-exact vs v0.2!"
    assert torch.equal(h_sc_v31c_35, h_sc_v02_35), "[35a] gate_up_v31 contiguous h_sc not bit-exact vs v0.2!"

    # BF16 down mode (tok_idx=None) bit-exact vs v0.2
    dn_bf16_v02_35 = sm80_ext.moe_down_i8_blk256_cpp(
        h_i8_v02_35, h_sc_v02_35, w_dn_i8_35, dn_sc_35, e_ids_35, tab_128_35
    )
    dn_bf16_v31_35 = sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
        h_i8_v31_35, h_sc_v31_35, w_dn_i8_35, dn_sc_35, e_ids_35, tab_128_35,
        out_buf=None, tok_idx=None, wts=None,
    )
    assert torch.equal(dn_bf16_v31_35, dn_bf16_v02_35), "[35a] down_scatter_64x256_pertok BF16 not bit-exact vs v0.2!"

    # FP32 scatter mode vs exact FP32 reference and vs v0.2 + weighted_scatter_add
    out_v31_f32_35 = torch.zeros((S_35, D_out_35), dtype=torch.float32, device=dev)
    sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
        h_i8_v31_35, h_sc_v31_35, w_dn_i8_35, dn_sc_35, e_ids_35, tab_128_35,
        out_buf=out_v31_f32_35, tok_idx=sorted_toks_35, wts=sorted_wts_35,
    )
    out_v02_f32_35 = torch.zeros((S_35, D_out_35), dtype=torch.float32, device=dev)
    sm80_ext.weighted_scatter_add_i32_cpp(dn_bf16_v02_35, sorted_toks_35, sorted_wts_35, out_v02_f32_35)

    h_f32_35 = h_i8_v31_35.float() * h_sc_v31_35.unsqueeze(1)
    w_dn_f32_35 = w_dn_i8_35.float() * dn_sc_35[e_ids_35.long()].unsqueeze(-1)
    out_ref_f32_35 = torch.zeros((S_35, D_out_35), dtype=torch.float32, device=dev)
    prev_tf32_35 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        row_off_35 = 0
        for e_35, cnt_35 in enumerate(counts_35):
            r0_35, r1_35 = row_off_35, row_off_35 + cnt_35
            y_e_35 = h_f32_35[r0_35:r1_35] @ w_dn_f32_35[e_35].t()
            out_ref_f32_35.index_add_(
                0,
                sorted_toks_35[r0_35:r1_35].long(),
                y_e_35 * sorted_wts_35[r0_35:r1_35].unsqueeze(1),
            )
            row_off_35 = r1_35
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_35
    cos_f32_35 = F.cosine_similarity(out_v31_f32_35.flatten(), out_ref_f32_35.flatten(), dim=0).item()
    cos_v02_35 = F.cosine_similarity(out_v31_f32_35.flatten(), out_v02_f32_35.flatten(), dim=0).item()
    print(
        f"[35a] MoE v3.1 per-token exact parity: gate_up bit-exact (indirect+contiguous) | "
        f"down BF16 bit-exact | scatter cos_f32={cos_f32_35:.6f} cos_v02={cos_v02_35:.6f}",
        flush=True,
    )
    assert cos_f32_35 >= 0.9999, f"[35a] scatter vs FP32 ref cosine too low: {cos_f32_35}"
    assert cos_v02_35 >= 0.9995, f"[35a] scatter vs v0.2 cosine too low: {cos_v02_35}"

    # [35b] 540p Realistic Single-Batch Microbench (S=M=32344, E=32, D_in=512, D_exp=2048, D_out=512)
    S_35b, M_35b, E_35b, D_in_35b, D_exp_35b, D_out_35b = 32344, 32344, 32, 512, 2048, 512
    counts_35b = [int(1010 + ((e * 137) % 41) - 20) for e in range(E_35b)]
    counts_35b[-1] += M_35b - sum(counts_35b)
    tab_128_35b = build_tile_table_bm64_fast(counts_35b, dev, bm=128)
    e_ids_35b = torch.arange(E_35b, dtype=torch.int32, device=dev)
    head_x_i8_35b = torch.randint(-127, 128, (S_35b, D_in_35b), dtype=torch.int8, device=dev)
    head_x_sc_35b = torch.rand((S_35b,), dtype=torch.float32, device=dev) * 0.02 + 0.001
    sorted_toks_35b = torch.randint(0, S_35b, (M_35b,), dtype=torch.int32, device=dev)
    sorted_wts_35b = torch.rand((M_35b,), dtype=torch.float32, device=dev) / E_35b
    gu_sc_35b = torch.randn((E_35b, 2 * D_exp_35b), dtype=torch.float32, device=dev) * 0.02
    dn_sc_35b = torch.randn((E_35b, D_out_35b), dtype=torch.float32, device=dev) * 0.02
    w_gu_i8_35b = torch.randint(-127, 128, (E_35b, 2 * D_exp_35b, D_in_35b), dtype=torch.int8, device=dev)
    w_dn_i8_35b = torch.randint(-127, 128, (E_35b, D_out_35b, D_exp_35b), dtype=torch.int8, device=dev)
    tmp_h_bf16_35b = torch.empty((M_35b, D_exp_35b), dtype=torch.bfloat16, device=dev)
    h_i8_35b = torch.empty((M_35b, D_exp_35b), dtype=torch.int8, device=dev)
    h_sc_35b = torch.empty((M_35b,), dtype=torch.float32, device=dev)
    x_i8_g_35b = torch.empty((M_35b, D_in_35b), dtype=torch.int8, device=dev)
    x_sc_g_35b = torch.empty((M_35b,), dtype=torch.float32, device=dev)
    dn_bf16_35b = torch.empty((M_35b, D_out_35b), dtype=torch.bfloat16, device=dev)
    out_f32_35b = torch.zeros((S_35b, D_out_35b), dtype=torch.float32, device=dev)

    def _v02_bench_35b():
        out_f32_35b.zero_()
        xi8, xsc = sm80_ext.gather_rows_i8_blk256_cpp(
            head_x_i8_35b, head_x_sc_35b, sorted_toks_35b,
            dst_i8=x_i8_g_35b, dst_scales=x_sc_g_35b,
        )
        hi8, hsc = sm80_ext.moe_gate_up_swiglu_fwht_i8_cpp(
            xi8, xsc, w_gu_i8_35b, gu_sc_35b, e_ids_35b, tab_128_35b,
            out_h_i8=h_i8_35b, out_h_scales=h_sc_35b, tmp_h_bf16=tmp_h_bf16_35b,
        )
        dn = sm80_ext.moe_down_i8_blk256_cpp(
            hi8, hsc, w_dn_i8_35b, dn_sc_35b, e_ids_35b, tab_128_35b, out_bf16=dn_bf16_35b
        )
        sm80_ext.weighted_scatter_add_i32_cpp(dn, sorted_toks_35b, sorted_wts_35b, out_f32_35b)

    def _v31_bench_35b():
        out_f32_35b.zero_()
        hi8, hsc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v31_cpp(
            head_x_i8_35b, head_x_sc_35b, w_gu_i8_35b, gu_sc_35b, e_ids_35b, tab_128_35b,
            tok_idx=sorted_toks_35b, tmp_h_bf16=tmp_h_bf16_35b,
            out_h_i8=h_i8_35b, out_h_scales=h_sc_35b, max_rows=M_35b,
        )
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            hi8, hsc, w_dn_i8_35b, dn_sc_35b, e_ids_35b, tab_128_35b,
            out_buf=out_f32_35b, tok_idx=sorted_toks_35b, wts=sorted_wts_35b,
        )

    ms_v02_35b = bench(_v02_bench_35b, 3, 10)
    ms_v31_35b = bench(_v31_bench_35b, 3, 10)
    tops_v02_35b = 6.0 * M_35b * D_exp_35b * D_in_35b / (ms_v02_35b * 1e-3) / 1e12
    tops_v31_35b = 6.0 * M_35b * D_exp_35b * D_in_35b / (ms_v31_35b * 1e-3) / 1e12
    print(
        f"[35b] MoE v3.1 microbench S={S_35b} M={M_35b} E={E_35b}: "
        f"v0.2={ms_v02_35b:.2f}ms ({tops_v02_35b:.1f} TOPS) | "
        f"v3.1={ms_v31_35b:.2f}ms ({tops_v31_35b:.1f} TOPS) | "
        f"speedup={ms_v02_35b / ms_v31_35b:.2f}x",
        flush=True,
    )

    # 36. v0.5 Track E1 — INT8 grp128 Pack/Unpack + Strided H2S Sigmoid Gate
    # [36a] Mixed-regime INT8 grp128 vs FP8 E4M3 grp128 precision (INT8 strictly higher precision)
    rows_36a, cols_36a = 512, 512
    x_i8q_36a = torch.randn((rows_36a, cols_36a), dtype=torch.bfloat16, device=dev)
    x_i8q_36a[0:8].zero_()
    x_i8q_36a[8:16] = (torch.randn((8, cols_36a), device=dev) * 1e-3).bfloat16()
    x_i8q_36a[16:24, :32] *= 35.0
    x_i8q_36a[24:32] = torch.tensor(1e-5, dtype=torch.bfloat16, device=dev)
    i8_u8_36a, sc_i8_36a = sm80_ext.bf16_to_i8_grp128_cpp(x_i8q_36a)
    assert i8_u8_36a.dtype == torch.int8 and sc_i8_36a.dtype == torch.float16
    out_i8_36a = sm80_ext.i8_to_bf16_grp128_cpp(i8_u8_36a, sc_i8_36a)
    q_dec_i8 = out_i8_36a.reshape(rows_36a, cols_36a)
    assert q_dec_i8[0:8].abs().max().item() == 0.0, "[36a] zero input rows must stay exact 0.0"
    assert torch.isfinite(out_i8_36a.float()).all(), "[36a] INT8 pack/unpack produced NaN/Inf"
    fp8_u8_36a, sc_fp8_36a = sm80_ext.bf16_to_fp8_grp128_cpp(x_i8q_36a)
    assert fp8_u8_36a.dtype == torch.uint8 and sc_fp8_36a.dtype == torch.float16
    out_fp8_36a = sm80_ext.fp8_to_bf16_grp128_cpp(fp8_u8_36a, sc_fp8_36a)
    assert torch.isfinite(out_fp8_36a.float()).all(), "[36a] FP8 pack/unpack produced NaN/Inf"
    in_f_36a = x_i8q_36a.float().flatten()
    out_i8_f_36a = out_i8_36a.reshape(-1).float()
    out_fp8_f_36a = out_fp8_36a.reshape(-1).float()
    cos_i8_36a = F.cosine_similarity(out_i8_f_36a, in_f_36a, dim=0).item()
    rel_i8_36a = (
        (out_i8_f_36a - in_f_36a).pow(2).sum().sqrt()
        / in_f_36a.pow(2).sum().sqrt().clamp(min=1e-12)
    ).item()
    rel_fp8_36a = (
        (out_fp8_f_36a - in_f_36a).pow(2).sum().sqrt()
        / in_f_36a.pow(2).sum().sqrt().clamp(min=1e-12)
    ).item()
    print(
        f"[36a] grp128 round-trip: INT8 cos={cos_i8_36a:.6f} rel_L2={rel_i8_36a:.6f} | "
        f"FP8 cos={F.cosine_similarity(out_fp8_f_36a, in_f_36a, dim=0).item():.6f} rel_L2={rel_fp8_36a:.6f}",
        flush=True,
    )
    assert cos_i8_36a >= 0.9999, f"[36a] INT8 round-trip cosine too low: {cos_i8_36a}"
    assert rel_i8_36a < 0.015, f"[36a] INT8 round-trip rel_L2 too high: {rel_i8_36a}"
    assert rel_i8_36a < rel_fp8_36a, (
        f"[36a] INT8 grp128 must beat FP8 E4M3: rel_i8={rel_i8_36a} vs rel_fp8={rel_fp8_36a}"
    )

    # Pure x*1e-5 subnormal fp16 scale round-trip (finite & rel < 0.05)
    x_sub_36a = torch.randn((64, 128), device=dev) * 1e-5
    x_sub_36a = (x_sub_36a * (3.03e-5 / x_sub_36a.abs().max().clamp(min=1e-12))).bfloat16()
    i8_sub_36a, sc_sub_36a = sm80_ext.bf16_to_i8_grp128_cpp(x_sub_36a)
    out_sub_36a = sm80_ext.i8_to_bf16_grp128_cpp(i8_sub_36a, sc_sub_36a)
    assert torch.isfinite(out_sub_36a.float()).all(), "[36a] subnormal-scale INT8 produced NaN/Inf"
    in_sub_f_36a = x_sub_36a.float().flatten()
    out_sub_f_36a = out_sub_36a.float().flatten()
    rel_sub_36a = (
        (out_sub_f_36a - in_sub_f_36a).pow(2).sum().sqrt()
        / in_sub_f_36a.pow(2).sum().sqrt().clamp(min=1e-12)
    ).item()
    print(f"[36a] pure 1e-5 subnormal-scale round-trip: rel_L2={rel_sub_36a:.6f}", flush=True)
    assert rel_sub_36a < 0.05, f"[36a] subnormal-scale rel_L2 too high: {rel_sub_36a}"

    # [36b] Strided chunked H2S sigmoid gate vs reference chunked gate (BIT-EXACT)
    ws_36b, s_36b, gate_h_loc_tot_36b, D_36b = 4, 257, 16, 128
    g_36b = torch.Generator(device=dev).manual_seed(3636)
    recv_c_36b = [
        torch.randn((ws_36b, s_36b, 4, D_36b), generator=g_36b, device=dev, dtype=torch.bfloat16)
        for _ in range(4)
    ]
    perm_36b = torch.randperm(s_36b, generator=g_36b, device=dev, dtype=torch.int64)
    gate_36b = torch.randn((s_36b, ws_36b * gate_h_loc_tot_36b), generator=g_36b, device=dev, dtype=torch.float32)
    out_ref_36b = torch.empty((s_36b, ws_36b * gate_h_loc_tot_36b, D_36b), dtype=torch.bfloat16, device=dev)
    for ci_36b in range(4):
        sm80_ext.h2s_perm_sigmoid_gate_chunk_cpp(
            recv_c_36b[ci_36b], perm_36b, gate_36b, out_ref_36b,
            h_loc_tot=gate_h_loc_tot_36b, h_lo=ci_36b * 4,
        )
    out_012_36b = torch.empty((s_36b, ws_36b * 12, D_36b), dtype=torch.bfloat16, device=dev)
    for ci_36b in range(3):
        sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
            recv_c_36b[ci_36b], perm_36b, gate_36b, out_012_36b,
            gate_h_loc_tot=gate_h_loc_tot_36b, gate_h_lo=ci_36b * 4,
            out_h_loc_tot=12, out_h_lo=ci_36b * 4,
        )
    out_3_36b = torch.empty((s_36b, ws_36b * 4, D_36b), dtype=torch.bfloat16, device=dev)
    sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
        recv_c_36b[3], perm_36b, gate_36b, out_3_36b,
        gate_h_loc_tot=gate_h_loc_tot_36b, gate_h_lo=12,
        out_h_loc_tot=4, out_h_lo=0,
    )
    out_cat_36b = torch.cat(
        [out_012_36b.view(s_36b, ws_36b, 12, D_36b), out_3_36b.view(s_36b, ws_36b, 4, D_36b)], dim=2
    ).reshape(s_36b, ws_36b * gate_h_loc_tot_36b, D_36b)
    assert torch.equal(out_cat_36b, out_ref_36b), "[36b] strided H2S gate not bit-exact vs chunked reference!"
    # Also verify 2D out shape [rows, 4*12*D] (matching w4a8_ep4.py fast path).
    out_012_2d_36b = torch.empty((s_36b, ws_36b * 12 * D_36b), dtype=torch.bfloat16, device=dev)
    for ci_36b in range(3):
        sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
            recv_c_36b[ci_36b], perm_36b, gate_36b, out_012_2d_36b,
            gate_h_loc_tot=gate_h_loc_tot_36b, gate_h_lo=ci_36b * 4,
            out_h_loc_tot=12, out_h_lo=ci_36b * 4,
        )
    out_3_2d_36b = torch.empty((s_36b, ws_36b * 4 * D_36b), dtype=torch.bfloat16, device=dev)
    sm80_ext.h2s_perm_sigmoid_gate_chunk_strided_cpp(
        recv_c_36b[3], perm_36b, gate_36b, out_3_2d_36b,
        gate_h_loc_tot=gate_h_loc_tot_36b, gate_h_lo=12,
        out_h_loc_tot=4, out_h_lo=0,
    )
    out_cat_2d_36b = torch.cat(
        [out_012_2d_36b.view(s_36b, ws_36b, 12, D_36b), out_3_2d_36b.view(s_36b, ws_36b, 4, D_36b)], dim=2
    ).reshape(s_36b, ws_36b * gate_h_loc_tot_36b * D_36b)
    assert torch.equal(
        out_cat_2d_36b, out_ref_36b.reshape(s_36b, ws_36b * gate_h_loc_tot_36b * D_36b)
    ), "[36b] 2D out strided H2S gate not bit-exact vs reference!"
    print("[36b] strided H2S sigmoid gate (out_h_loc_tot 12+4 vs gate 16): BIT-EXACT 4/4 chunks (3D + 2D out)", flush=True)

    # 37. v0.5 Track E1B — Tail-Split W_proj (d_h=128) & W_merge (d_h=512) K-Split Parity
    M_37, N_37, K_37 = 256, 512, 8192
    for tag_37, d_h_37, n_heads_rank_37, k012_heads_37 in [
        ("W_proj", 128, 16, 12),
        ("W_merge", 512, 4, 3),
    ]:
        n_total_heads_37 = 4 * n_heads_rank_37
        assert n_total_heads_37 * d_h_37 == K_37
        x_37 = torch.randn((M_37, K_37), dtype=torch.bfloat16, device=dev) * 0.2
        q_37 = torch.randint(0, 256, (N_37, K_37 // 2), dtype=torch.uint8, device=dev)
        sr_37 = torch.randn((N_37, K_37 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
        sc_37 = torch.randn((N_37,), dtype=torch.float32, device=dev) * 0.02
        cb_37 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
        heads_012_37 = [
            rk * n_heads_rank_37 + h
            for rk in range(4)
            for h in range(k012_heads_37)
        ]
        heads_3_37 = [
            rk * n_heads_rank_37 + h
            for rk in range(4)
            for h in range(k012_heads_37, n_heads_rank_37)
        ]
        idx012_37 = torch.tensor(heads_012_37, dtype=torch.int64, device=dev)
        idx3_37 = torch.tensor(heads_3_37, dtype=torch.int64, device=dev)
        q_h_37 = q_37.view(N_37, n_total_heads_37, d_h_37 // 2)
        sr_h_37 = sr_37.view(torch.uint8).view(N_37, n_total_heads_37, d_h_37 // 16)
        x_h_37 = x_37.view(M_37, n_total_heads_37, d_h_37)
        q_012_37 = q_h_37.index_select(1, idx012_37).reshape(N_37, -1).contiguous()
        sr_012_37 = sr_h_37.index_select(1, idx012_37).reshape(N_37, -1).contiguous().view(torch.float8_e4m3fn)
        q_3_37 = q_h_37.index_select(1, idx3_37).reshape(N_37, -1).contiguous()
        sr_3_37 = sr_h_37.index_select(1, idx3_37).reshape(N_37, -1).contiguous().view(torch.float8_e4m3fn)
        x_012_37 = x_h_37.index_select(1, idx012_37).reshape(M_37, -1).contiguous()
        x_3_37 = x_h_37.index_select(1, idx3_37).reshape(M_37, -1).contiguous()
        assert int(q_012_37.shape[1]) + int(q_3_37.shape[1]) == K_37 // 2
        assert int(x_012_37.shape[1]) + int(x_3_37.shape[1]) == K_37
        y_full_37 = sm80_ext.w4a16_linear_bf16_cpp(x_37, q_37, sr_37, sc_37, cb_37, rot_size=256)
        y_012_37 = sm80_ext.w4a16_linear_bf16_cpp(x_012_37, q_012_37, sr_012_37, sc_37, cb_37, rot_size=256)
        y_3_37 = sm80_ext.w4a16_linear_bf16_cpp(x_3_37, q_3_37, sr_3_37, sc_37, cb_37, rot_size=256)
        y_split_37 = y_012_37.float() + y_3_37.float()
        y_full_f_37 = y_full_37.float()
        assert torch.isfinite(y_full_f_37).all(), f"[37] {tag_37} full output has NaN/Inf"
        assert torch.isfinite(y_split_37).all(), f"[37] {tag_37} split output has NaN/Inf"
        cos_37 = F.cosine_similarity(y_split_37.flatten(), y_full_f_37.flatten(), dim=0).item()
        print(
            f"[37] tail-split {tag_37} d_h={d_h_37} heads={k012_heads_37}+{n_heads_rank_37 - k012_heads_37} "
            f"K={int(x_012_37.shape[1])}+{int(x_3_37.shape[1])}: cosine={cos_37:.6f}",
            flush=True,
        )
        assert cos_37 >= 0.9999, f"[37] {tag_37} split vs full cosine too low: {cos_37}"

    # 38. v0.5 Track E2 — MoE v3.2 (mode=0 2-pass 128x128, mode=1 1-pass sim64, mode=2 1-pass sim64_bf16) Parity + 540p Microbench
    # [38a] Non-identity e_ids, non-divisible counts + empty expert + tail rows, indirect & contiguous
    S_38, M_38, E_38, lE_38 = 1024, 2560, 32, 32
    D_in_38, D_exp_38, D_out_38 = 512, 2048, 512
    cb_38 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    e_ids_38 = torch.randperm(lE_38, dtype=torch.int32, device=dev)
    assert int(e_ids_38.numel()) == E_38
    gu_q_38 = torch.randint(0, 256, (lE_38, 2 * D_exp_38, D_in_38 // 2), dtype=torch.uint8, device=dev)
    gu_sr_38 = torch.randn((lE_38, 2 * D_exp_38, D_in_38 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc_38 = torch.randn((lE_38, 2 * D_exp_38), dtype=torch.float32, device=dev) * 0.02
    dn_q_38 = torch.randint(0, 256, (lE_38, D_out_38, D_exp_38 // 2), dtype=torch.uint8, device=dev)
    dn_sr_38 = torch.randn((lE_38, D_out_38, D_exp_38 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_38 = torch.randn((lE_38, D_out_38), dtype=torch.float32, device=dev) * 0.02
    w_gu_i8_38 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_38, gu_sr_38, cb_38, e_ids_38)
    w_dn_i8_38 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_38, dn_sr_38, cb_38, e_ids_38)
    w_gu_ref_38 = sm80_ext.unpack_w4a8_indexed_cpp(gu_q_38, gu_sr_38, gu_sc_38, cb_38, e_ids_38).float()
    w_dn_ref_38 = sm80_ext.unpack_w4a8_indexed_cpp(dn_q_38, dn_sr_38, dn_sc_38, cb_38, e_ids_38).float()
    x_38 = torch.randn((S_38, D_in_38), dtype=torch.bfloat16, device=dev) * 0.3
    head_x_i8_38, head_x_sc_38 = sm80_ext.fwht256_to_i8_blk256_cpp(x_38)
    counts_38 = [int(55 + (e * 37) % 53) for e in range(E_38)]
    counts_38[5] = 0
    counts_38[17] = 0
    counts_38[-1] += M_38 - sum(counts_38)
    assert sum(counts_38) == M_38 and all(c >= 0 for c in counts_38)
    assert counts_38[5] == 0 and counts_38[17] == 0, "[38a] expected empty experts"
    assert any(c % 128 != 0 for c in counts_38 if c > 0), "[38a] expected non-divisible counts"
    assert counts_38[-1] % 128 != 0, "[38a] expected tail rows in last expert"
    tab_128_38 = build_tile_table_bm64_fast(counts_38, dev, bm=128)
    sorted_toks_38 = torch.randint(0, S_38, (M_38,), dtype=torch.int32, device=dev)
    sorted_wts_38 = torch.rand((M_38,), dtype=torch.float32, device=dev) / E_38
    x_i8_g_38, x_sc_g_38 = sm80_ext.gather_rows_i8_blk256_cpp(head_x_i8_38, head_x_sc_38, sorted_toks_38)

    # Exact FP32 reference (gather -> gate_up -> SwiGLU7 -> FWHT-256 -> down -> weighted scatter)
    h256_f_38 = get_hadamard(256, dev).float()
    x_rot_f_38 = (x_38.float().reshape(S_38, D_in_38 // 256, 256) @ h256_f_38).reshape(S_38, D_in_38)
    out_ref_f32_38 = torch.zeros((S_38, D_out_38), dtype=torch.float32, device=dev)
    prev_tf32_38 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        row_off_38 = 0
        for e_local_38, cnt_38 in enumerate(counts_38):
            r0_38, r1_38 = row_off_38, row_off_38 + cnt_38
            row_off_38 = r1_38
            if cnt_38 == 0:
                continue
            t_e_38 = sorted_toks_38[r0_38:r1_38].long()
            gu_38 = x_rot_f_38.index_select(0, t_e_38) @ w_gu_ref_38[e_local_38].t()
            g_38 = gu_38[:, :D_exp_38].clamp(max=7.0)
            u_38 = gu_38[:, D_exp_38:].clamp(min=-7.0, max=7.0)
            h_38 = g_38 * torch.sigmoid(1.702 * g_38) * (u_38 + 1.0)
            h_rot_38 = (h_38.reshape(-1, D_exp_38 // 256, 256) @ h256_f_38).reshape(-1, D_exp_38)
            y_38 = h_rot_38 @ w_dn_ref_38[e_local_38].t()
            out_ref_f32_38.index_add_(0, t_e_38, y_38 * sorted_wts_38[r0_38:r1_38].unsqueeze(1))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_38

    # v3.1 reference (indirect gather + fused FP32 scatter)
    out_v31_38 = torch.zeros((S_38, D_out_38), dtype=torch.float32, device=dev)
    h_i8_v31_38, h_sc_v31_38 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v31_cpp(
        head_x_i8_38, head_x_sc_38, w_gu_i8_38, gu_sc_38, e_ids_38, tab_128_38,
        tok_idx=sorted_toks_38, max_rows=M_38,
    )
    sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
        h_i8_v31_38, h_sc_v31_38, w_dn_i8_38, dn_sc_38, e_ids_38, tab_128_38,
        out_buf=out_v31_38, tok_idx=sorted_toks_38, wts=sorted_wts_38,
    )

    tmp_h_bf16_38 = torch.empty((M_38, D_exp_38), dtype=torch.bfloat16, device=dev)
    for mode_38 in (0, 1, 2):
        # Indirect tok_idx chain (v3.2 gate_up + champion 64x256 down/scatter)
        out_v32_ind_38 = torch.zeros((S_38, D_out_38), dtype=torch.float32, device=dev)
        if mode_38 == 2:
            h_i8_ind_38, h_sc_ind_38 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                head_x_i8_38, head_x_sc_38, w_gu_i8_38, gu_sc_38, e_ids_38, tab_128_38,
                tok_idx=sorted_toks_38, tmp_h_bf16=tmp_h_bf16_38, max_rows=M_38, mode=2,
            )
        else:
            h_i8_ind_38, h_sc_ind_38 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                head_x_i8_38, head_x_sc_38, w_gu_i8_38, gu_sc_38, e_ids_38, tab_128_38,
                tok_idx=sorted_toks_38, max_rows=M_38, mode=mode_38,
            )
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            h_i8_ind_38, h_sc_ind_38, w_dn_i8_38, dn_sc_38, e_ids_38, tab_128_38,
            out_buf=out_v32_ind_38, tok_idx=sorted_toks_38, wts=sorted_wts_38,
        )
        # Contiguous chain (tok_idx=None on gathered rows + BF16 down + scatter)
        if mode_38 == 2:
            h_i8_cont_38, h_sc_cont_38 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                x_i8_g_38, x_sc_g_38, w_gu_i8_38, gu_sc_38, e_ids_38, tab_128_38,
                tok_idx=None, tmp_h_bf16=tmp_h_bf16_38, max_rows=M_38, mode=2,
            )
        else:
            h_i8_cont_38, h_sc_cont_38 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                x_i8_g_38, x_sc_g_38, w_gu_i8_38, gu_sc_38, e_ids_38, tab_128_38,
                tok_idx=None, max_rows=M_38, mode=mode_38,
            )
        dn_bf16_cont_38 = sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            h_i8_cont_38, h_sc_cont_38, w_dn_i8_38, dn_sc_38, e_ids_38, tab_128_38,
            out_buf=None, tok_idx=None, wts=None,
        )
        out_v32_cont_38 = torch.zeros((S_38, D_out_38), dtype=torch.float32, device=dev)
        out_v32_cont_38.index_add_(
            0, sorted_toks_38.long(), dn_bf16_cont_38.float() * sorted_wts_38.unsqueeze(1)
        )
        assert torch.isfinite(out_v32_ind_38).all(), f"[38a] mode={mode_38} indirect non-finite"
        assert torch.isfinite(out_v32_cont_38).all(), f"[38a] mode={mode_38} contiguous non-finite"
        cos_v31_ind_38 = F.cosine_similarity(out_v32_ind_38.flatten(), out_v31_38.flatten(), dim=0).item()
        cos_f32_ind_38 = F.cosine_similarity(out_v32_ind_38.flatten(), out_ref_f32_38.flatten(), dim=0).item()
        cos_v31_cont_38 = F.cosine_similarity(out_v32_cont_38.flatten(), out_v31_38.flatten(), dim=0).item()
        cos_f32_cont_38 = F.cosine_similarity(out_v32_cont_38.flatten(), out_ref_f32_38.flatten(), dim=0).item()
        print(
            f"[38a] MoE v3.2 mode={mode_38} (S={S_38} M={M_38} E={E_38}, e_ids non-identity, 2 empty experts): "
            f"indirect cos_v31={cos_v31_ind_38:.6f} cos_f32={cos_f32_ind_38:.6f} | "
            f"contiguous cos_v31={cos_v31_cont_38:.6f} cos_f32={cos_f32_cont_38:.6f}",
            flush=True,
        )
        thr_v31_38 = 0.9995 if mode_38 == 2 else 0.999
        assert cos_v31_ind_38 >= thr_v31_38, f"[38a] mode={mode_38} indirect cos_v31 too low: {cos_v31_ind_38}"
        assert cos_f32_ind_38 >= 0.9985, f"[38a] mode={mode_38} indirect cos_f32 too low: {cos_f32_ind_38}"
        assert cos_v31_cont_38 >= thr_v31_38, f"[38a] mode={mode_38} contiguous cos_v31 too low: {cos_v31_cont_38}"
        assert cos_f32_cont_38 >= 0.9985, f"[38a] mode={mode_38} contiguous cos_f32 too low: {cos_f32_cont_38}"

    # [38a-2] Generic FWHT (D_exp=1024) with strict subset B < lE (8 of 16 active experts) for mode 0/1/2
    S_sub, M_sub, lE_sub, B_sub = 256, 512, 16, 8
    D_in_sub, D_exp_sub, D_out_sub = 512, 1024, 512
    e_ids_sub = torch.randperm(lE_sub, dtype=torch.int32, device=dev)[:B_sub].contiguous()
    assert int(e_ids_sub.numel()) == B_sub and B_sub < lE_sub
    w_gu_i8_sub = torch.randint(-127, 128, (B_sub, 2 * D_exp_sub, D_in_sub), dtype=torch.int8, device=dev)
    gu_sc_sub = torch.randn((lE_sub, 2 * D_exp_sub), dtype=torch.float32, device=dev) * 0.02
    w_dn_i8_sub = torch.randint(-127, 128, (B_sub, D_out_sub, D_exp_sub), dtype=torch.int8, device=dev)
    dn_sc_sub = torch.randn((lE_sub, D_out_sub), dtype=torch.float32, device=dev) * 0.02
    x_sub = torch.randn((S_sub, D_in_sub), dtype=torch.bfloat16, device=dev) * 0.3
    head_x_i8_sub, head_x_sc_sub = sm80_ext.fwht256_to_i8_blk256_cpp(x_sub)
    counts_sub = [80, 0, 120, 48, 0, 64, 100, 100]
    assert len(counts_sub) == B_sub and sum(counts_sub) == M_sub
    tab_sub = build_tile_table_bm64_fast(counts_sub, dev, bm=128)
    sorted_toks_sub = torch.randint(0, S_sub, (M_sub,), dtype=torch.int32, device=dev)
    sorted_wts_sub = torch.rand((M_sub,), dtype=torch.float32, device=dev) / B_sub
    # Exact FP32 reference with generic FWHT-256 blocks over D_exp=1024
    h256_sub = get_hadamard(256, dev).float()
    x_rot_f_sub = (x_sub.float().reshape(S_sub, D_in_sub // 256, 256) @ h256_sub).reshape(S_sub, D_in_sub)
    w_gu_ref_sub = w_gu_i8_sub.float() * gu_sc_sub.index_select(0, e_ids_sub.long()).unsqueeze(2)
    w_dn_ref_sub = w_dn_i8_sub.float() * dn_sc_sub.index_select(0, e_ids_sub.long()).unsqueeze(2)
    out_ref_f32_sub = torch.zeros((S_sub, D_out_sub), dtype=torch.float32, device=dev)
    prev_tf32_sub = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        row_off_sub = 0
        for e_local_sub, cnt_sub in enumerate(counts_sub):
            r0_sub, r1_sub = row_off_sub, row_off_sub + cnt_sub
            row_off_sub = r1_sub
            if cnt_sub == 0:
                continue
            t_e_sub = sorted_toks_sub[r0_sub:r1_sub].long()
            gu_sub = x_rot_f_sub.index_select(0, t_e_sub) @ w_gu_ref_sub[e_local_sub].t()
            g_sub = gu_sub[:, :D_exp_sub].clamp(max=7.0)
            u_sub = gu_sub[:, D_exp_sub:].clamp(min=-7.0, max=7.0)
            h_sub = g_sub * torch.sigmoid(1.702 * g_sub) * (u_sub + 1.0)
            h_rot_sub = (h_sub.reshape(-1, D_exp_sub // 256, 256) @ h256_sub).reshape(-1, D_exp_sub)
            y_sub = h_rot_sub @ w_dn_ref_sub[e_local_sub].t()
            out_ref_f32_sub.index_add_(0, t_e_sub, y_sub * sorted_wts_sub[r0_sub:r1_sub].unsqueeze(1))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_sub
    tmp_h_bf16_sub = torch.empty((M_sub, D_exp_sub), dtype=torch.bfloat16, device=dev)
    tmp_h_i8_sub = torch.empty((M_sub, D_exp_sub), dtype=torch.int8, device=dev)
    tmp_h_sc0_sub = torch.empty((M_sub, D_exp_sub // 128), dtype=torch.float16, device=dev)
    tmp_h_sc1_sub = torch.empty((M_sub, D_exp_sub // 64), dtype=torch.float16, device=dev)
    for mode_sub in (0, 1, 2):
        out_v32_sub = torch.zeros((S_sub, D_out_sub), dtype=torch.float32, device=dev)
        if mode_sub == 2:
            h_i8_sub, h_sc_sub = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                head_x_i8_sub, head_x_sc_sub, w_gu_i8_sub, gu_sc_sub, e_ids_sub, tab_sub,
                tok_idx=sorted_toks_sub, tmp_h_bf16=tmp_h_bf16_sub, max_rows=M_sub, mode=2,
            )
        elif mode_sub == 0:
            h_i8_sub, h_sc_sub = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                head_x_i8_sub, head_x_sc_sub, w_gu_i8_sub, gu_sc_sub, e_ids_sub, tab_sub,
                tok_idx=sorted_toks_sub, tmp_h_i8=tmp_h_i8_sub, tmp_h_sc_f16=tmp_h_sc0_sub,
                max_rows=M_sub, mode=0,
            )
        else:
            h_i8_sub, h_sc_sub = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                head_x_i8_sub, head_x_sc_sub, w_gu_i8_sub, gu_sc_sub, e_ids_sub, tab_sub,
                tok_idx=sorted_toks_sub, tmp_h_i8=tmp_h_i8_sub, tmp_h_sc_f16=tmp_h_sc1_sub,
                max_rows=M_sub, mode=1,
            )
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            h_i8_sub, h_sc_sub, w_dn_i8_sub, dn_sc_sub, e_ids_sub, tab_sub,
            out_buf=out_v32_sub, tok_idx=sorted_toks_sub, wts=sorted_wts_sub,
        )
        assert torch.isfinite(out_v32_sub).all(), f"[38a] generic FWHT D_exp=1024 mode={mode_sub} non-finite"
        cos_sub = F.cosine_similarity(out_v32_sub.flatten(), out_ref_f32_sub.flatten(), dim=0).item()
        print(
            f"[38a] generic FWHT D_exp=1024 subset B={B_sub}/{lE_sub} mode={mode_sub} "
            f"cos_f32={cos_sub:.6f}",
            flush=True,
        )
        assert cos_sub >= 0.9985, f"[38a] generic FWHT D_exp=1024 mode={mode_sub} cos too low: {cos_sub}"

    # [38b] Single-batch 540p microbench: v3.1 (BF16 Tmp_h) vs v3.2 mode=0 (INT8 128x128) vs mode=1 (sim64) vs mode=2 (sim64_bf16)
    S_38b, M_38b, E_38b = 32344, 32344, 32
    D_in_38b, D_exp_38b, D_out_38b = 512, 2048, 512
    counts_38b = [int(1010 + ((e * 137) % 41) - 20) for e in range(E_38b)]
    counts_38b[-1] += M_38b - sum(counts_38b)
    tab_128_38b = build_tile_table_bm64_fast(counts_38b, dev, bm=128)
    e_ids_38b = torch.arange(E_38b, dtype=torch.int32, device=dev)
    head_x_i8_38b = torch.randint(-127, 128, (S_38b, D_in_38b), dtype=torch.int8, device=dev)
    head_x_sc_38b = torch.rand((S_38b,), dtype=torch.float32, device=dev) * 0.02 + 0.001
    sorted_toks_38b = torch.randint(0, S_38b, (M_38b,), dtype=torch.int32, device=dev)
    sorted_wts_38b = torch.rand((M_38b,), dtype=torch.float32, device=dev) / E_38b
    gu_sc_38b = torch.randn((E_38b, 2 * D_exp_38b), dtype=torch.float32, device=dev) * 0.02
    dn_sc_38b = torch.randn((E_38b, D_out_38b), dtype=torch.float32, device=dev) * 0.02
    w_gu_i8_38b = torch.randint(-127, 128, (E_38b, 2 * D_exp_38b, D_in_38b), dtype=torch.int8, device=dev)
    w_dn_i8_38b = torch.randint(-127, 128, (E_38b, D_out_38b, D_exp_38b), dtype=torch.int8, device=dev)
    tmp_h_bf16_38b = torch.empty((M_38b, D_exp_38b), dtype=torch.bfloat16, device=dev)
    tmp_h_i8_38b = torch.empty((M_38b, D_exp_38b), dtype=torch.int8, device=dev)
    tmp_h_sc0_38b = torch.empty((M_38b, D_exp_38b // 128), dtype=torch.float16, device=dev)
    tmp_h_sc1_38b = torch.empty((M_38b, D_exp_38b // 64), dtype=torch.float16, device=dev)
    h_i8_38b = torch.empty((M_38b, D_exp_38b), dtype=torch.int8, device=dev)
    h_sc_38b = torch.empty((M_38b,), dtype=torch.float32, device=dev)
    out_f32_38b = torch.zeros((S_38b, D_out_38b), dtype=torch.float32, device=dev)

    def _v31_bench_38b():
        out_f32_38b.zero_()
        hi8, hsc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v31_cpp(
            head_x_i8_38b, head_x_sc_38b, w_gu_i8_38b, gu_sc_38b, e_ids_38b, tab_128_38b,
            tok_idx=sorted_toks_38b, tmp_h_bf16=tmp_h_bf16_38b,
            out_h_i8=h_i8_38b, out_h_scales=h_sc_38b, max_rows=M_38b,
        )
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            hi8, hsc, w_dn_i8_38b, dn_sc_38b, e_ids_38b, tab_128_38b,
            out_buf=out_f32_38b, tok_idx=sorted_toks_38b, wts=sorted_wts_38b,
        )

    def _v32_bench_38b(mode_38b):
        out_f32_38b.zero_()
        if mode_38b == 2:
            hi8, hsc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                head_x_i8_38b, head_x_sc_38b, w_gu_i8_38b, gu_sc_38b, e_ids_38b, tab_128_38b,
                tok_idx=sorted_toks_38b, tmp_h_bf16=tmp_h_bf16_38b,
                out_h_i8=h_i8_38b, out_h_scales=h_sc_38b, max_rows=M_38b, mode=2,
            )
        else:
            tmp_sc_38b = tmp_h_sc0_38b if mode_38b == 0 else tmp_h_sc1_38b
            hi8, hsc = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
                head_x_i8_38b, head_x_sc_38b, w_gu_i8_38b, gu_sc_38b, e_ids_38b, tab_128_38b,
                tok_idx=sorted_toks_38b, tmp_h_i8=tmp_h_i8_38b, tmp_h_sc_f16=tmp_sc_38b,
                out_h_i8=h_i8_38b, out_h_scales=h_sc_38b, max_rows=M_38b, mode=mode_38b,
            )
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            hi8, hsc, w_dn_i8_38b, dn_sc_38b, e_ids_38b, tab_128_38b,
            out_buf=out_f32_38b, tok_idx=sorted_toks_38b, wts=sorted_wts_38b,
        )

    ms_v31_38b = bench(_v31_bench_38b, 3, 10)
    ms_v32m0_38b = bench(lambda: _v32_bench_38b(0), 3, 10)
    ms_v32m1_38b = bench(lambda: _v32_bench_38b(1), 3, 10)
    ms_v32m2_38b = bench(lambda: _v32_bench_38b(2), 3, 10)
    tops_v31_38b = 6.0 * M_38b * D_exp_38b * D_in_38b / (ms_v31_38b * 1e-3) / 1e12
    tops_v32m0_38b = 6.0 * M_38b * D_exp_38b * D_in_38b / (ms_v32m0_38b * 1e-3) / 1e12
    tops_v32m1_38b = 6.0 * M_38b * D_exp_38b * D_in_38b / (ms_v32m1_38b * 1e-3) / 1e12
    tops_v32m2_38b = 6.0 * M_38b * D_exp_38b * D_in_38b / (ms_v32m2_38b * 1e-3) / 1e12
    print(
        f"[38b] MoE 540p microbench S=M={M_38b} E={E_38b}: "
        f"v3.1={ms_v31_38b:.2f}ms ({tops_v31_38b:.1f} TOPS) | "
        f"v3.2 mode=0={ms_v32m0_38b:.2f}ms ({tops_v32m0_38b:.1f} TOPS, {ms_v31_38b / ms_v32m0_38b:.2f}x) | "
        f"v3.2 mode=1 sim64={ms_v32m1_38b:.2f}ms ({tops_v32m1_38b:.1f} TOPS, {ms_v31_38b / ms_v32m1_38b:.2f}x) | "
        f"v3.2 mode=2 sim64_bf16={ms_v32m2_38b:.2f}ms ({tops_v32m2_38b:.1f} TOPS, {ms_v31_38b / ms_v32m2_38b:.2f}x)",
        flush=True,
    )

    # 39. v0.5 /dev/shm strip IPC + dedicated unpack-stream async W_down parity stress
    # [39a] M2ST BF16 strip round-trip, invalid-magic rejection, ffmpeg preset validation
    from magi2_4gpu import run_4gpu as _r4
    with tempfile.TemporaryDirectory() as _td_39:
        _tdp_39 = Path(_td_39)
        dec_39 = torch.randn((3, 4, 32, 40), dtype=torch.bfloat16, device=dev)
        wy_39 = torch.linspace(0.0, 1.0, 32, dtype=torch.float32, device=dev)
        _sp_39 = _tdp_39 / "strip_39.bin"
        _r4._write_strip_bin(_sp_39, 2, 4, dec_39, wy_39)
        assert _sp_39.read_bytes()[:4] == b"M2ST", "[39a] strip magic M2ST missing"
        y0_39, y1_39, dec_rd_39, wy_rd_39 = _r4._read_strip_bin(_sp_39)
        assert (y0_39, y1_39) == (2, 4), f"[39a] strip bounds mismatch: {(y0_39, y1_39)}"
        assert torch.equal(dec_rd_39, dec_39.cpu()), "[39a] BF16 strip round-trip not bit-exact"
        assert torch.equal(wy_rd_39, wy_39.cpu()), "[39a] wy strip round-trip not bit-exact"
        _bad_39 = _tdp_39 / "strip_39_bad.bin"
        _raw_39 = bytearray(_sp_39.read_bytes())
        _raw_39[0:4] = b"XXXX"
        _bad_39.write_bytes(bytes(_raw_39))
        _bad_rejected_39 = False
        try:
            _r4._read_strip_bin(_bad_39)
        except (RuntimeError, ValueError):
            _bad_rejected_39 = True
        assert _bad_rejected_39, "[39a] invalid M2ST magic was not rejected"
        _old_preset_39 = os.environ.get("MAGI2_FFMPEG_PRESET")
        try:
            os.environ["MAGI2_FFMPEG_PRESET"] = "bogus-preset-39"
            _preset_rejected_39 = False
            try:
                _r4._save_mp4(
                    np.zeros((1, 4, 4, 3), dtype=np.uint8),
                    np.zeros((16,), dtype=np.float32),
                    12.5,
                    16000,
                    _tdp_39 / "x.mp4",
                )
            except ValueError:
                _preset_rejected_39 = True
            assert _preset_rejected_39, "[39a] invalid MAGI2_FFMPEG_PRESET was not rejected"
            os.environ["MAGI2_FFMPEG_PRESET"] = "veryfast"
            assert _r4._resolve_ffmpeg_preset() == "veryfast"
        finally:
            if _old_preset_39 is None:
                os.environ.pop("MAGI2_FFMPEG_PRESET", None)
            else:
                os.environ["MAGI2_FFMPEG_PRESET"] = _old_preset_39
        print("[39a] M2ST strip round-trip + magic rejection + ffmpeg preset validation: OK", flush=True)

    # [39b] Dedicated _unpack_stream 2-stream W_down async unpack + mode=2 sim64_bf16 stress
    S_39b, M_39b, E_39b = 256, 512, 32
    D_in_39b, D_exp_39b, D_out_39b = 512, 2048, 512
    cb_39b = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    e_ids_39b = torch.arange(E_39b, dtype=torch.int32, device=dev)
    e_ids_alt_39b = torch.roll(e_ids_39b, shifts=1).contiguous()
    gu_q_39b = torch.randint(0, 256, (E_39b, 2 * D_exp_39b, D_in_39b // 2), dtype=torch.uint8, device=dev)
    gu_sr_39b = torch.randn((E_39b, 2 * D_exp_39b, D_in_39b // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc_39b = torch.randn((E_39b, 2 * D_exp_39b), dtype=torch.float32, device=dev) * 0.02
    dn_q_39b = torch.randint(0, 256, (E_39b, D_out_39b, D_exp_39b // 2), dtype=torch.uint8, device=dev)
    dn_sr_39b = torch.randn((E_39b, D_out_39b, D_exp_39b // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_q_alt_39b = torch.randint(0, 256, (E_39b, D_out_39b, D_exp_39b // 2), dtype=torch.uint8, device=dev)
    dn_sr_alt_39b = torch.randn((E_39b, D_out_39b, D_exp_39b // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_39b = torch.randn((E_39b, D_out_39b), dtype=torch.float32, device=dev) * 0.02
    counts_39b = [int(12 + (e * 7) % 9) for e in range(E_39b)]
    counts_39b[-1] += M_39b - sum(counts_39b)
    assert sum(counts_39b) == M_39b and all(c >= 0 for c in counts_39b)
    tab_39b = build_tile_table_bm64_fast(counts_39b, dev, bm=128)
    sorted_toks_39b = torch.randint(0, S_39b, (M_39b,), dtype=torch.int32, device=dev)
    sorted_wts_39b = torch.rand((M_39b,), dtype=torch.float32, device=dev) / E_39b
    head_x_i8_39b = torch.randint(-127, 128, (S_39b, D_in_39b), dtype=torch.int8, device=dev)
    head_x_sc_39b = torch.rand((S_39b,), dtype=torch.float32, device=dev) * 0.02 + 0.001
    tmp_h_bf16_39b = torch.empty((M_39b, D_exp_39b), dtype=torch.bfloat16, device=dev)
    h_i8_39b = torch.empty((M_39b, D_exp_39b), dtype=torch.int8, device=dev)
    h_sc_39b = torch.empty((M_39b,), dtype=torch.float32, device=dev)
    w_gu_buf_39b = torch.empty((E_39b, 2 * D_exp_39b, D_in_39b), dtype=torch.int8, device=dev)
    w_dn_buf_39b = torch.empty((E_39b, D_out_39b, D_exp_39b), dtype=torch.int8, device=dev)
    out_sync_39b = torch.zeros((S_39b, D_out_39b), dtype=torch.float32, device=dev)
    out_sync_alt_39b = torch.zeros((S_39b, D_out_39b), dtype=torch.float32, device=dev)
    # Synchronous references (no unpack-stream overlap), one per alternating weight set
    w_gu_sync_39b = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_39b, gu_sr_39b, cb_39b, e_ids_39b, out_buf=w_gu_buf_39b)
    w_dn_sync_39b = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_39b, dn_sr_39b, cb_39b, e_ids_39b, out_buf=w_dn_buf_39b)
    hi8_sync_39b, hsc_sync_39b = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
        head_x_i8_39b, head_x_sc_39b, w_gu_sync_39b, gu_sc_39b, e_ids_39b, tab_39b,
        tok_idx=sorted_toks_39b, tmp_h_bf16=tmp_h_bf16_39b,
        out_h_i8=h_i8_39b, out_h_scales=h_sc_39b, max_rows=M_39b, mode=2,
    )
    sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
        hi8_sync_39b, hsc_sync_39b, w_dn_sync_39b, dn_sc_39b, e_ids_39b, tab_39b,
        out_buf=out_sync_39b, tok_idx=sorted_toks_39b, wts=sorted_wts_39b,
    )
    w_gu_sync_alt_39b = sm80_ext.unpack_w4a8_to_i8_cpp(
        gu_q_39b, gu_sr_39b, cb_39b, e_ids_alt_39b, out_buf=w_gu_buf_39b
    )
    w_dn_sync_alt_39b = sm80_ext.unpack_w4a8_to_i8_cpp(
        dn_q_alt_39b, dn_sr_alt_39b, cb_39b, e_ids_alt_39b, out_buf=w_dn_buf_39b
    )
    hi8_sync_alt_39b, hsc_sync_alt_39b = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
        head_x_i8_39b, head_x_sc_39b, w_gu_sync_alt_39b, gu_sc_39b, e_ids_alt_39b, tab_39b,
        tok_idx=sorted_toks_39b, tmp_h_bf16=tmp_h_bf16_39b,
        out_h_i8=h_i8_39b, out_h_scales=h_sc_39b, max_rows=M_39b, mode=2,
    )
    sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
        hi8_sync_alt_39b, hsc_sync_alt_39b, w_dn_sync_alt_39b, dn_sc_39b, e_ids_alt_39b, tab_39b,
        out_buf=out_sync_alt_39b, tok_idx=sorted_toks_39b, wts=sorted_wts_39b,
    )
    main_s_39b = torch.cuda.current_stream(dev)
    unpack_s_39b = torch.cuda.Stream(device=dev)
    ev_start_list_39b = [torch.cuda.Event(enable_timing=False) for _ in range(16)]
    ev_done_list_39b = [torch.cuda.Event(enable_timing=False) for _ in range(16)]
    out_async_list_39b = [
        torch.zeros((S_39b, D_out_39b), dtype=torch.float32, device=dev) for _ in range(16)
    ]
    # True back-to-back unsynchronized stress: alternate two distinct weight sets every
    # iteration with NO device sync inside the loop, writing to 16 distinct output buffers.
    for it_39b in range(16):
        use_alt_39b = (it_39b % 2) == 1
        dn_q_cur_39b = dn_q_alt_39b if use_alt_39b else dn_q_39b
        dn_sr_cur_39b = dn_sr_alt_39b if use_alt_39b else dn_sr_39b
        e_ids_cur_39b = e_ids_alt_39b if use_alt_39b else e_ids_39b
        ev_start_39b = ev_start_list_39b[it_39b]
        ev_done_39b = ev_done_list_39b[it_39b]
        w_gu_39b = sm80_ext.unpack_w4a8_to_i8_cpp(
            gu_q_39b, gu_sr_39b, cb_39b, e_ids_cur_39b, out_buf=w_gu_buf_39b
        )
        ev_start_39b.record(main_s_39b)
        unpack_s_39b.wait_event(ev_start_39b)
        e_ids_cur_39b.record_stream(unpack_s_39b)
        w_dn_buf_39b.record_stream(unpack_s_39b)
        with torch.cuda.stream(unpack_s_39b):
            w_dn_39b = sm80_ext.unpack_w4a8_to_i8_cpp(
                dn_q_cur_39b, dn_sr_cur_39b, cb_39b, e_ids_cur_39b, out_buf=w_dn_buf_39b
            )
            ev_done_39b.record(unpack_s_39b)
        hi8_39b, hsc_39b = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
            head_x_i8_39b, head_x_sc_39b, w_gu_39b, gu_sc_39b, e_ids_cur_39b, tab_39b,
            tok_idx=sorted_toks_39b, tmp_h_bf16=tmp_h_bf16_39b,
            out_h_i8=h_i8_39b, out_h_scales=h_sc_39b, max_rows=M_39b, mode=2,
        )
        main_s_39b.wait_event(ev_done_39b)
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            hi8_39b, hsc_39b, w_dn_39b, dn_sc_39b, e_ids_cur_39b, tab_39b,
            out_buf=out_async_list_39b[it_39b], tok_idx=sorted_toks_39b, wts=sorted_wts_39b,
        )
    torch.cuda.synchronize(dev)
    max_diff_39b = 0.0
    min_cos_39b = 1.0
    for it_39b in range(16):
        out_async_39b = out_async_list_39b[it_39b]
        ref_39b = out_sync_alt_39b if (it_39b % 2) == 1 else out_sync_39b
        assert torch.isfinite(out_async_39b).all(), f"[39b] iter={it_39b} async output non-finite"
        d_39b = (out_async_39b - ref_39b).abs().max().item()
        max_diff_39b = max(max_diff_39b, d_39b)
        cos_39b = F.cosine_similarity(out_async_39b.flatten(), ref_39b.flatten(), dim=0).item()
        min_cos_39b = min(min_cos_39b, cos_39b)
        assert d_39b <= 1e-4 and cos_39b >= 0.999999, (
            f"[39b] iter={it_39b} 2-stream async W_down unpack diverged: max_diff={d_39b} cos={cos_39b}"
        )
    print(
        f"[39b] dedicated unpack stream + mode=2 sim64_bf16 async W_down: "
        f"16/16 back-to-back alternating-weight outputs matched sync refs, "
        f"max_diff={max_diff_39b:.2e}, min_cos={min_cos_39b:.7f}",
        flush=True,
    )

    # 40. v0.6 Track F3 Magic-FADD W4A8 MoE bit-exactness & 540p microbench
    # [40a] Random packed W4A8 weights, non-identity e_ids subset B=8<lE=16, 2 empty experts,
    # indirect (tok_idx) AND contiguous (tok_idx=None + BF16 down), D_exp=2048 and 1024.
    for D_exp_40 in (2048, 1024):
        S_40, M_40, lE_40, B_40 = 512, 2048, 16, 8
        D_in_40, D_out_40 = 512, 512
        cb_40 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
        e_ids_40 = torch.randperm(lE_40, dtype=torch.int32, device=dev)[:B_40].contiguous()
        assert int(e_ids_40.numel()) == B_40 and B_40 < lE_40
        gu_q_40 = torch.randint(0, 256, (lE_40, 2 * D_exp_40, D_in_40 // 2), dtype=torch.uint8, device=dev)
        gu_sr_40 = torch.randn((lE_40, 2 * D_exp_40, D_in_40 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
        gu_sc_40 = torch.randn((lE_40, 2 * D_exp_40), dtype=torch.float32, device=dev) * 0.02
        dn_q_40 = torch.randint(0, 256, (lE_40, D_out_40, D_exp_40 // 2), dtype=torch.uint8, device=dev)
        dn_sr_40 = torch.randn((lE_40, D_out_40, D_exp_40 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
        dn_sc_40 = torch.randn((lE_40, D_out_40), dtype=torch.float32, device=dev) * 0.02
        x_40 = torch.randn((S_40, D_in_40), dtype=torch.bfloat16, device=dev) * 0.3
        head_x_i8_40, head_x_sc_40 = sm80_ext.fwht256_to_i8_blk256_cpp(x_40)
        counts_40 = [300, 0, 250, 270, 0, 320, 290, 618]
        assert len(counts_40) == B_40 and sum(counts_40) == M_40
        assert counts_40[1] == 0 and counts_40[4] == 0
        tab_40 = build_tile_table_bm64_fast(counts_40, dev, bm=128)
        sorted_toks_40 = torch.randint(0, S_40, (M_40,), dtype=torch.int32, device=dev)
        sorted_wts_40 = torch.rand((M_40,), dtype=torch.float32, device=dev) / B_40
        x_i8_g_40, x_sc_g_40 = sm80_ext.gather_rows_i8_blk256_cpp(head_x_i8_40, head_x_sc_40, sorted_toks_40)
        tmp_h_40 = torch.empty((M_40, D_exp_40), dtype=torch.bfloat16, device=dev)

        # v0.5 reference: unpack -> v3.2 mode=2 sim64_bf16 -> champion down+scatter
        w_gu_i8_40 = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_40, gu_sr_40, cb_40, e_ids_40)
        w_dn_i8_40 = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_40, dn_sr_40, cb_40, e_ids_40)
        h_i8_ref_40, h_sc_ref_40 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
            head_x_i8_40, head_x_sc_40, w_gu_i8_40, gu_sc_40, e_ids_40, tab_40,
            tok_idx=sorted_toks_40, tmp_h_bf16=tmp_h_40, max_rows=M_40, mode=2,
        )
        out_ref_ind_40 = torch.zeros((S_40, D_out_40), dtype=torch.float32, device=dev)
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            h_i8_ref_40, h_sc_ref_40, w_dn_i8_40, dn_sc_40, e_ids_40, tab_40,
            out_buf=out_ref_ind_40, tok_idx=sorted_toks_40, wts=sorted_wts_40,
        )
        h_i8_ref_cont_40, h_sc_ref_cont_40 = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
            x_i8_g_40, x_sc_g_40, w_gu_i8_40, gu_sc_40, e_ids_40, tab_40,
            tok_idx=None, tmp_h_bf16=tmp_h_40, max_rows=M_40, mode=2,
        )
        dn_bf16_ref_40 = sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            h_i8_ref_cont_40, h_sc_ref_cont_40, w_dn_i8_40, dn_sc_40, e_ids_40, tab_40,
            out_buf=None, tok_idx=None, wts=None,
        )

        # v0.6 F3: fused on-the-fly W4A8->INT8 MoE (zero unpack, zero W_i8 scratch)
        h_i8_f3_40, h_sc_f3_40 = sm80_ext.moe_gate_up_swiglu_fwht_w4_sim64_cpp(
            head_x_i8_40, head_x_sc_40, gu_q_40, gu_sr_40, gu_sc_40, cb_40, e_ids_40, tab_40,
            tok_idx=sorted_toks_40, tmp_h_bf16=tmp_h_40, max_rows=M_40,
        )
        out_f3_ind_40 = torch.zeros((S_40, D_out_40), dtype=torch.float32, device=dev)
        sm80_ext.moe_down_scatter_w4_64x256_pertok_cpp(
            h_i8_f3_40, h_sc_f3_40, dn_q_40, dn_sr_40, dn_sc_40, cb_40, e_ids_40, tab_40,
            out_buf=out_f3_ind_40, tok_idx=sorted_toks_40, wts=sorted_wts_40,
        )
        h_i8_f3_cont_40, h_sc_f3_cont_40 = sm80_ext.moe_gate_up_swiglu_fwht_w4_sim64_cpp(
            x_i8_g_40, x_sc_g_40, gu_q_40, gu_sr_40, gu_sc_40, cb_40, e_ids_40, tab_40,
            tok_idx=None, tmp_h_bf16=tmp_h_40, max_rows=M_40,
        )
        dn_bf16_f3_40 = sm80_ext.moe_down_scatter_w4_64x256_pertok_cpp(
            h_i8_f3_cont_40, h_sc_f3_cont_40, dn_q_40, dn_sr_40, dn_sc_40, cb_40, e_ids_40, tab_40,
            out_buf=None, tok_idx=None, wts=None,
        )
        out_f3_cont_40 = torch.zeros((S_40, D_out_40), dtype=torch.float32, device=dev)
        out_f3_cont_40.index_add_(0, sorted_toks_40.long(), dn_bf16_f3_40.float() * sorted_wts_40.unsqueeze(1))
        out_ref_cont_40 = torch.zeros((S_40, D_out_40), dtype=torch.float32, device=dev)
        out_ref_cont_40.index_add_(0, sorted_toks_40.long(), dn_bf16_ref_40.float() * sorted_wts_40.unsqueeze(1))

        assert torch.isfinite(out_f3_ind_40).all() and torch.isfinite(out_f3_cont_40).all()
        assert torch.isfinite(dn_bf16_f3_40).all()
        h_i8_exact_40 = torch.equal(h_i8_f3_40, h_i8_ref_40)
        h_sc_close_40 = torch.allclose(h_sc_f3_40, h_sc_ref_40, rtol=1e-4, atol=1e-7)
        cos_h_40 = F.cosine_similarity(
            (h_i8_f3_40.float() * h_sc_f3_40[:, None]).flatten(),
            (h_i8_ref_40.float() * h_sc_ref_40[:, None]).flatten(), dim=0,
        ).item()
        cos_ind_40 = F.cosine_similarity(out_f3_ind_40.flatten(), out_ref_ind_40.flatten(), dim=0).item()
        max_abs_cont_40 = (dn_bf16_f3_40.float() - dn_bf16_ref_40.float()).abs().max().item()
        cos_cont_40 = F.cosine_similarity(dn_bf16_f3_40.float().flatten(), dn_bf16_ref_40.float().flatten(), dim=0).item()
        cos_cont_full_40 = F.cosine_similarity(out_f3_cont_40.flatten(), out_ref_cont_40.flatten(), dim=0).item()
        print(
            f"[40a] F3 MoE W4A8 D_exp={D_exp_40} (B={B_40}/{lE_40}, 2 empty experts, non-id e_ids): "
            f"h_i8_equal={h_i8_exact_40} h_sc_close={h_sc_close_40} cos_h={cos_h_40:.7f} | "
            f"indirect cos={cos_ind_40:.7f} | contiguous max_abs={max_abs_cont_40:.2e} cos={cos_cont_40:.7f} full_cos={cos_cont_full_40:.7f}",
            flush=True,
        )
        assert h_i8_exact_40, f"[40a] D_exp={D_exp_40} F3 h_i8 not bit-exact vs v3.2 unpack"
        assert h_sc_close_40, f"[40a] D_exp={D_exp_40} F3 h_scales mismatch"
        assert cos_ind_40 >= 0.9999, f"[40a] D_exp={D_exp_40} indirect scatter cosine too low: {cos_ind_40}"
        assert max_abs_cont_40 <= 1e-3, f"[40a] D_exp={D_exp_40} contiguous BF16 down max_abs too high: {max_abs_cont_40}"
        assert cos_cont_40 >= 0.99999, f"[40a] D_exp={D_exp_40} contiguous cosine too low: {cos_cont_40}"
        assert cos_cont_full_40 >= 0.9999, f"[40a] D_exp={D_exp_40} contiguous full cosine too low: {cos_cont_full_40}"

    # [40b] 540p single-batch microbench: v0.5 (unpack_gu + sim64_bf16 + unpack_dn + down_scatter)
    # vs v0.6 F3 (w4_sim64 + w4_down_scatter)
    S_40b, M_40b, E_40b = 32344, 32344, 32
    D_in_40b, D_exp_40b, D_out_40b = 512, 2048, 512
    cb_40b = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    e_ids_40b = torch.arange(E_40b, dtype=torch.int32, device=dev)
    gu_q_40b = torch.randint(0, 256, (E_40b, 2 * D_exp_40b, D_in_40b // 2), dtype=torch.uint8, device=dev)
    gu_sr_40b = torch.randn((E_40b, 2 * D_exp_40b, D_in_40b // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    gu_sc_40b = torch.randn((E_40b, 2 * D_exp_40b), dtype=torch.float32, device=dev) * 0.02
    dn_q_40b = torch.randint(0, 256, (E_40b, D_out_40b, D_exp_40b // 2), dtype=torch.uint8, device=dev)
    dn_sr_40b = torch.randn((E_40b, D_out_40b, D_exp_40b // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    dn_sc_40b = torch.randn((E_40b, D_out_40b), dtype=torch.float32, device=dev) * 0.02
    counts_40b = [int(1010 + ((e * 137) % 41) - 20) for e in range(E_40b)]
    counts_40b[-1] += M_40b - sum(counts_40b)
    assert sum(counts_40b) == M_40b and all(c > 0 for c in counts_40b)
    tab_40b = build_tile_table_bm64_fast(counts_40b, dev, bm=128)
    head_x_i8_40b = torch.randint(-127, 128, (S_40b, D_in_40b), dtype=torch.int8, device=dev)
    head_x_sc_40b = torch.rand((S_40b,), dtype=torch.float32, device=dev) * 0.02 + 0.001
    sorted_toks_40b = torch.randint(0, S_40b, (M_40b,), dtype=torch.int32, device=dev)
    sorted_wts_40b = torch.rand((M_40b,), dtype=torch.float32, device=dev) / E_40b
    tmp_h_40b = torch.empty((M_40b, D_exp_40b), dtype=torch.bfloat16, device=dev)
    h_i8_40b = torch.empty((M_40b, D_exp_40b), dtype=torch.int8, device=dev)
    h_sc_40b = torch.empty((M_40b,), dtype=torch.float32, device=dev)
    out_f32_40b = torch.zeros((S_40b, D_out_40b), dtype=torch.float32, device=dev)
    w_gu_buf_40b = torch.empty((E_40b, 2 * D_exp_40b, D_in_40b), dtype=torch.int8, device=dev)
    w_dn_buf_40b = torch.empty((E_40b, D_out_40b, D_exp_40b), dtype=torch.int8, device=dev)

    def _v05_40b():
        out_f32_40b.zero_()
        w_gu_40b = sm80_ext.unpack_w4a8_to_i8_cpp(gu_q_40b, gu_sr_40b, cb_40b, e_ids_40b, out_buf=w_gu_buf_40b)
        hi8_40b, hsc_40b = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp(
            head_x_i8_40b, head_x_sc_40b, w_gu_40b, gu_sc_40b, e_ids_40b, tab_40b,
            tok_idx=sorted_toks_40b, tmp_h_bf16=tmp_h_40b,
            out_h_i8=h_i8_40b, out_h_scales=h_sc_40b, max_rows=M_40b, mode=2,
        )
        w_dn_40b = sm80_ext.unpack_w4a8_to_i8_cpp(dn_q_40b, dn_sr_40b, cb_40b, e_ids_40b, out_buf=w_dn_buf_40b)
        sm80_ext.moe_down_scatter_i8_64x256_pertok_cpp(
            hi8_40b, hsc_40b, w_dn_40b, dn_sc_40b, e_ids_40b, tab_40b,
            out_buf=out_f32_40b, tok_idx=sorted_toks_40b, wts=sorted_wts_40b,
        )

    def _v06_f3_40b():
        out_f32_40b.zero_()
        hi8_40b, hsc_40b = sm80_ext.moe_gate_up_swiglu_fwht_w4_sim64_cpp(
            head_x_i8_40b, head_x_sc_40b, gu_q_40b, gu_sr_40b, gu_sc_40b, cb_40b, e_ids_40b, tab_40b,
            tok_idx=sorted_toks_40b, tmp_h_bf16=tmp_h_40b,
            out_h_i8=h_i8_40b, out_h_scales=h_sc_40b, max_rows=M_40b,
        )
        sm80_ext.moe_down_scatter_w4_64x256_pertok_cpp(
            hi8_40b, hsc_40b, dn_q_40b, dn_sr_40b, dn_sc_40b, cb_40b, e_ids_40b, tab_40b,
            out_buf=out_f32_40b, tok_idx=sorted_toks_40b, wts=sorted_wts_40b,
        )

    ms_v05_40b = bench(_v05_40b, 3, 10)
    ms_f3_40b = bench(_v06_f3_40b, 3, 10)
    tops_v05_40b = 6.0 * M_40b * D_exp_40b * D_in_40b / (ms_v05_40b * 1e-3) / 1e12
    tops_f3_40b = 6.0 * M_40b * D_exp_40b * D_in_40b / (ms_f3_40b * 1e-3) / 1e12
    print(
        f"[40b] F3 MoE 540p microbench S=M={M_40b} E={E_40b}: "
        f"v0.5={ms_v05_40b:.2f}ms ({tops_v05_40b:.1f} TOPS) | "
        f"v0.6 F3={ms_f3_40b:.2f}ms ({tops_f3_40b:.1f} TOPS, {ms_v05_40b / ms_f3_40b:.2f}x)",
        flush=True,
    )
    assert ms_v05_40b > 0 and ms_f3_40b > 0

    # 41. v0.6 fast 1-pass FWHT-256 (D=6144 & D=8192) parity & bandwidth microbench
    h256_41 = get_hadamard(256, dev).float()
    for D_41 in (6144, 8192):
        M_41 = 8086
        x_41 = torch.randn((M_41, D_41), dtype=torch.bfloat16, device=dev)
        i8_41, sc_41 = sm80_ext.fwht256_to_i8_blk256_cpp(x_41)
        x_rot_41 = (x_41.float().reshape(M_41, D_41 // 256, 256) @ h256_41).reshape(M_41, D_41)
        denom_41 = x_rot_41.abs().amax(dim=1).clamp(min=1e-12)
        ref_sc_41 = denom_41 / 127.0
        ref_i8_41 = torch.round(x_rot_41 * (127.0 / denom_41)[:, None]).clamp(-127, 127).to(torch.int8)
        ref_deq_41 = ref_i8_41.float() * ref_sc_41[:, None]
        out_deq_41 = i8_41.float() * sc_41[:, None]
        cos_ref_41 = F.cosine_similarity(out_deq_41.flatten(), ref_deq_41.flatten(), dim=0).item()
        cos_rot_41 = F.cosine_similarity(out_deq_41.flatten(), x_rot_41.flatten(), dim=0).item()
        max_sc_rel_41 = ((sc_41 - ref_sc_41).abs() / ref_sc_41.abs().clamp(min=1e-12)).max().item()
        ms_41 = bench(lambda: sm80_ext.fwht256_to_i8_blk256_cpp(x_41), 3, 10)
        bytes_41 = M_41 * D_41 * 2 + M_41 * D_41 + M_41 * 4
        gbps_41 = bytes_41 / (ms_41 * 1e-3) / 1e9
        print(
            f"[41] fast FWHT-256->INT8 M={M_41} D={D_41}: cos_ref={cos_ref_41:.6f} cos_rot={cos_rot_41:.6f} "
            f"scale_max_rel={max_sc_rel_41:.2e} | {ms_41:.2f}ms ({gbps_41:.1f} GB/s)",
            flush=True,
        )
        assert cos_ref_41 >= 0.9999, f"[41] D={D_41} cosine vs ref too low: {cos_ref_41}"
        assert cos_rot_41 >= 0.9999, f"[41] D={D_41} cosine vs x_rot too low: {cos_rot_41}"
        assert max_sc_rel_41 <= 1e-4, f"[41] D={D_41} scale mismatch max_rel={max_sc_rel_41}"
        assert torch.allclose(sc_41, ref_sc_41, rtol=1e-4, atol=1e-7), f"[41] D={D_41} scales not close"

    # 42. v0.6 Track F4 w4a8_linear_i8_bf16_cpp parity & microbench vs comfy_kitchen.w4a8_int8_linear
    cb_42 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
    ck_42 = None
    try:
        import comfy_kitchen as ck_42  # type: ignore
    except Exception as exc_42:
        print(f"[42] comfy_kitchen unavailable ({type(exc_42).__name__}); skipping direct CK parity/bench", flush=True)

    def _w4a8_ref_42(x, q, sr, sc, rot):
        w_ref = sm80_ext.unpack_w4a8_indexed_cpp(
            q.unsqueeze(0).contiguous(), sr.unsqueeze(0).contiguous(),
            sc.unsqueeze(0).contiguous(), cb_42,
            torch.zeros((1,), dtype=torch.int32, device=x.device),
        )[0].float()
        x_in = sm80_ext.fwht256_cpp(x) if rot == 256 else x
        prev_tf32_42 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return F.linear(x_in.float(), w_ref)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_42

    cases_42a = [
        ("M257_K6144_N3072", 257, 6144, 3072, 256, 0.0),
        ("M257_K6144_N3072_beta1", 257, 6144, 3072, 256, 1.0),
        ("M257_K2048_N6144", 257, 2048, 6144, 256, 0.0),
        ("M257_K2048_N6144_beta1", 257, 2048, 6144, 256, 1.0),
        ("M257_K2048_N6144_rot0", 257, 2048, 6144, 0, 0.0),
        ("M129_K2048_N130_odd", 129, 2048, 130, 256, 0.0),
        ("M129_K2048_N130_odd_rot0", 129, 2048, 130, 0, 0.0),
    ]
    for tag_42, M_42, K_42, N_42, rot_42, beta_42 in cases_42a:
        q_42 = torch.randint(0, 256, (N_42, K_42 // 2), dtype=torch.uint8, device=dev)
        sr_42 = torch.randn((N_42, K_42 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
        sc_42 = torch.randn((N_42,), dtype=torch.float32, device=dev) * 0.02
        x_42 = torch.randn((M_42, K_42), dtype=torch.bfloat16, device=dev) * 0.2
        ref_y_42 = _w4a8_ref_42(x_42, q_42, sr_42, sc_42, rot_42)
        base_42 = None
        if beta_42 == 0.0:
            y_42 = sm80_ext.w4a8_linear_i8_bf16_cpp(
                x_42, q_42, sr_42, sc_42, cb_42, rot_size=rot_42, beta=0.0,
            )
            ref_total_42 = ref_y_42
        else:
            base_42 = torch.randn((M_42, N_42), dtype=torch.bfloat16, device=dev) * 0.5
            out_42 = base_42.clone()
            y_42 = sm80_ext.w4a8_linear_i8_bf16_cpp(
                x_42, q_42, sr_42, sc_42, cb_42, rot_size=rot_42, beta=1.0, out_buf=out_42,
            )
            ref_total_42 = ref_y_42 + base_42.float()
        assert torch.isfinite(y_42.float()).all(), f"[42a] {tag_42} non-finite output"
        cos_fp32_42 = F.cosine_similarity(y_42.float().flatten(), ref_total_42.flatten(), dim=0).item()
        print(f"[42a] {tag_42}: cos_fp32={cos_fp32_42:.6f}", flush=True)
        assert cos_fp32_42 >= 0.9985, f"[42a] {tag_42} FP32 dequant cosine too low: {cos_fp32_42}"
        if ck_42 is not None:
            try:
                ck_y_42 = ck_42.w4a8_int8_linear(
                    x_42, q_42.view(torch.int8), sr_42, sc_42, codebook=cb_42, group_size=16,
                    convrot_groupsize=rot_42, out_dtype=x_42.dtype,
                )
                ck_ref_42 = ck_y_42.float() if beta_42 == 0.0 else ck_y_42.float() + base_42.float()
                cos_ck_42 = F.cosine_similarity(y_42.float().flatten(), ck_ref_42.flatten(), dim=0).item()
                print(f"[42a] {tag_42}: cos_ck={cos_ck_42:.6f}", flush=True)
                assert cos_ck_42 >= 0.9995, f"[42a] {tag_42} CK cosine too low: {cos_ck_42}"
            except AssertionError:
                raise
            except Exception as exc_42b:
                print(f"[42a] {tag_42}: CK skipped ({type(exc_42b).__name__}: {exc_42b})", flush=True)

    # reuse_x_i8=True must be bit-exact with reuse_x_i8=False using the same workspace buffers
    M_r42, K_r42, N_r42 = 257, 6144, 3072
    q_r42 = torch.randint(0, 256, (N_r42, K_r42 // 2), dtype=torch.uint8, device=dev)
    sr_r42 = torch.randn((N_r42, K_r42 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
    sc_r42 = torch.randn((N_r42,), dtype=torch.float32, device=dev) * 0.02
    x_r42 = torch.randn((M_r42, K_r42), dtype=torch.bfloat16, device=dev) * 0.2
    x_i8_ws_42 = torch.empty((M_r42, K_r42), dtype=torch.int8, device=dev)
    x_sc_ws_42 = torch.empty((M_r42,), dtype=torch.float32, device=dev)
    y_q_42 = sm80_ext.w4a8_linear_i8_bf16_cpp(
        x_r42, q_r42, sr_r42, sc_r42, cb_42, rot_size=256, reuse_x_i8=False, beta=0.0,
        x_i8_ws=x_i8_ws_42, x_sc_ws=x_sc_ws_42,
    )
    y_reuse_42 = sm80_ext.w4a8_linear_i8_bf16_cpp(
        None, q_r42, sr_r42, sc_r42, cb_42, rot_size=256, reuse_x_i8=True, beta=0.0,
        x_i8_ws=x_i8_ws_42, x_sc_ws=x_sc_ws_42,
    )
    assert torch.equal(y_q_42, y_reuse_42), "[42a] reuse_x_i8=True not bit-exact vs reuse_x_i8=False"
    assert int(x_i8_ws_42.abs().sum().item()) > 0 and bool(torch.isfinite(x_sc_ws_42).all().item())
    print("[42a] reuse_x_i8=True bit-exact vs reuse_x_i8=False (workspace x_i8/x_sc populated)", flush=True)

    # [42b] 540p microbench vs comfy_kitchen.w4a8_int8_linear (+ y.add_() for beta=1.0)
    shapes_42b = [
        ("M8086_K6144_N3072", 8086, 6144, 3072, 0.0),
        ("M8086_K6144_N6144", 8086, 6144, 6144, 0.0),
        ("M8086_K2048_N6144_beta1", 8086, 2048, 6144, 1.0),
    ]
    for tag_b42, M_b42, K_b42, N_b42, beta_b42 in shapes_42b:
        q_b42 = torch.randint(0, 256, (N_b42, K_b42 // 2), dtype=torch.uint8, device=dev)
        sr_b42 = torch.randn((N_b42, K_b42 // 16), device=dev).abs().clamp(0.1, 4.0).to(torch.float8_e4m3fn)
        sc_b42 = torch.randn((N_b42,), dtype=torch.float32, device=dev) * 0.02
        x_b42 = torch.randn((M_b42, K_b42), dtype=torch.bfloat16, device=dev) * 0.2
        base_b42 = None
        if beta_b42 == 0.0:
            def _cpp_b42():
                return sm80_ext.w4a8_linear_i8_bf16_cpp(
                    x_b42, q_b42, sr_b42, sc_b42, cb_42, rot_size=256, beta=0.0,
                )
        else:
            base_b42 = torch.randn((M_b42, N_b42), dtype=torch.bfloat16, device=dev) * 0.01
            out_b42 = base_b42.clone()
            def _cpp_b42():
                return sm80_ext.w4a8_linear_i8_bf16_cpp(
                    x_b42, q_b42, sr_b42, sc_b42, cb_42, rot_size=256, beta=1.0, out_buf=out_b42,
                )
        ms_cpp_b42 = bench(_cpp_b42, 3, 10)
        tops_cpp_b42 = 2.0 * M_b42 * K_b42 * N_b42 / (ms_cpp_b42 * 1e-3) / 1e12
        if ck_42 is not None:
            try:
                if beta_b42 == 0.0:
                    def _ck_b42():
                        return ck_42.w4a8_int8_linear(
                            x_b42, q_b42.view(torch.int8), sr_b42, sc_b42, codebook=cb_42, group_size=16,
                            convrot_groupsize=256, out_dtype=x_b42.dtype,
                        )
                else:
                    def _ck_b42():
                        y_b42 = ck_42.w4a8_int8_linear(
                            x_b42, q_b42.view(torch.int8), sr_b42, sc_b42, codebook=cb_42, group_size=16,
                            convrot_groupsize=256, out_dtype=x_b42.dtype,
                        )
                        y_b42.add_(base_b42)
                        return y_b42
                ms_ck_b42 = bench(_ck_b42, 3, 10)
                tops_ck_b42 = 2.0 * M_b42 * K_b42 * N_b42 / (ms_ck_b42 * 1e-3) / 1e12
                print(
                    f"[42b] {tag_b42}: cpp={ms_cpp_b42:.2f}ms ({tops_cpp_b42:.1f} TOPS) | "
                    f"ck={ms_ck_b42:.2f}ms ({tops_ck_b42:.1f} TOPS) | speedup={ms_ck_b42 / ms_cpp_b42:.2f}x",
                    flush=True,
                )
            except Exception as exc_b42:
                print(
                    f"[42b] {tag_b42}: cpp={ms_cpp_b42:.2f}ms ({tops_cpp_b42:.1f} TOPS) | "
                    f"ck skipped ({type(exc_b42).__name__}: {exc_b42})",
                    flush=True,
                )
        else:
            print(
                f"[42b] {tag_b42}: cpp={ms_cpp_b42:.2f}ms ({tops_cpp_b42:.1f} TOPS) | ck unavailable",
                flush=True,
            )

    # 43. v0.6 Track F5b sage_attn_from_packed_qkv_d128_v2_cpp mask save/reuse exactness & microbench
    def _make_sparse_packed_43(valid_43, q_cnt_43, dev_43):
        n_kblk_43 = (valid_43 + 63) // 64
        centers_43 = torch.randn((n_kblk_43, 128), dtype=torch.float32, device=dev_43)
        k_rows_43 = []
        for kb_43 in range(n_kblk_43):
            cnt_43 = min(64, valid_43 - kb_43 * 64)
            rows_43 = centers_43[kb_43].unsqueeze(0).expand(cnt_43, 128) + 0.05 * torch.randn((cnt_43, 128), device=dev_43)
            k_rows_43.append(rows_43)
        k_43 = torch.cat(k_rows_43, dim=0).bfloat16().unsqueeze(1).contiguous()
        q_rows_43 = []
        n_qblk_43 = (valid_43 + 127) // 128
        for qb_43 in range(n_qblk_43):
            cnt_43 = min(128, valid_43 - qb_43 * 128)
            kb_dom_43 = min(2 * qb_43 + 1, n_kblk_43 - 1)
            center_43 = 2.0 * centers_43[kb_dom_43]
            q_rows_43.append(center_43.unsqueeze(0).expand(cnt_43, 128) + 0.05 * torch.randn((cnt_43, 128), device=dev_43))
        q_base_43 = torch.cat(q_rows_43, dim=0).bfloat16()
        q_43 = q_base_43.unsqueeze(1).expand(valid_43, q_cnt_43, 128).contiguous()
        q_43 = (q_43.float() + 0.01 * torch.randn((valid_43, q_cnt_43, 128), device=dev_43)).bfloat16().contiguous()
        v_43 = (torch.randn((valid_43, 1, 128), dtype=torch.bfloat16, device=dev_43) * 0.5).contiguous()
        return q_43, k_43, v_43

    valid_43, sm_scale_43 = 4099, 128 ** -0.5
    q8_43, k_43, v_43 = _make_sparse_packed_43(valid_43, 8, dev)
    recv6_43 = torch.cat([q8_43[:, :4], k_43, v_43], dim=1).contiguous()
    recv4_43 = q8_43[:, 4:8].contiguous()
    sinks_43 = torch.randn((8,), dtype=torch.float32, device=dev) * 0.5
    ws_bytes_43 = sm80_ext.sage_attn_v4_ws_bytes(valid_43, 4, 1, True)
    mask_bytes_43 = sm80_ext.sage_attn_v4_mask_bytes(valid_43, 4)
    expected_mask_bytes_43 = 4 * ((valid_43 + 127) // 128) * ((((valid_43 + 63) // 64) + 31) // 32) * 4
    assert mask_bytes_43 == expected_mask_bytes_43, (
        f"[43a] mask_bytes {mask_bytes_43} != expected {expected_mask_bytes_43}"
    )
    ws_ref_43 = torch.empty((ws_bytes_43,), dtype=torch.uint8, device=dev)
    out_ref_43 = torch.zeros((valid_43, 8, 128), dtype=torch.bfloat16, device=dev)
    sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
        recv6_43, sinks_43[:4].contiguous(), out_ref_43, ws_ref_43, valid_43, 4, 1,
        kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_43,
        sparse_top_p=0.92, sparse_local_radius=16, sparse_protected_tail=0,
    )
    sm80_ext.sage_attn_from_packed_qkv_d128_cpp(
        recv4_43, sinks_43[4:8].contiguous(), out_ref_43, ws_ref_43, valid_43, 4, 0,
        kv_shared_reuse=True, out_h_lo=4, sm_scale=sm_scale_43,
        sparse_top_p=0.92, sparse_local_radius=16, sparse_protected_tail=0,
    )
    mask0_43 = torch.zeros((mask_bytes_43,), dtype=torch.uint8, device=dev)
    mask1_43 = torch.zeros((mask_bytes_43,), dtype=torch.uint8, device=dev)
    ws_save_43 = torch.empty((ws_bytes_43,), dtype=torch.uint8, device=dev)
    out_save_43 = torch.zeros((valid_43, 8, 128), dtype=torch.bfloat16, device=dev)
    sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
        recv6_43, sinks_43[:4].contiguous(), out_save_43, ws_save_43, valid_43, 4, 1,
        ext_mask_bits=mask0_43, mask_mode=1, kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_43,
        sparse_top_p=0.92, sparse_local_radius=16, sparse_protected_tail=0,
    )
    sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
        recv4_43, sinks_43[4:8].contiguous(), out_save_43, ws_save_43, valid_43, 4, 0,
        ext_mask_bits=mask1_43, mask_mode=1, kv_shared_reuse=True, out_h_lo=4, sm_scale=sm_scale_43,
        sparse_top_p=0.92, sparse_local_radius=16, sparse_protected_tail=0,
    )
    assert torch.equal(out_save_43, out_ref_43), "[43a] v2 mask_mode=1 save not bit-exact vs v1 ref"
    assert bool(mask0_43.ne(0).any().item()) and bool(mask1_43.ne(0).any().item()), "[43a] saved mask bits empty"
    ws_reuse_43 = torch.empty((ws_bytes_43,), dtype=torch.uint8, device=dev)
    out_reuse_43 = torch.zeros((valid_43, 8, 128), dtype=torch.bfloat16, device=dev)
    sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
        recv6_43, sinks_43[:4].contiguous(), out_reuse_43, ws_reuse_43, valid_43, 4, 1,
        ext_mask_bits=mask0_43, mask_mode=2, kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_43,
        sparse_top_p=0.92, sparse_local_radius=16, sparse_protected_tail=0,
    )
    sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
        recv4_43, sinks_43[4:8].contiguous(), out_reuse_43, ws_reuse_43, valid_43, 4, 0,
        ext_mask_bits=mask1_43, mask_mode=2, kv_shared_reuse=True, out_h_lo=4, sm_scale=sm_scale_43,
        sparse_top_p=0.92, sparse_local_radius=16, sparse_protected_tail=0,
    )
    assert torch.equal(out_reuse_43, out_ref_43), "[43a] v2 mask_mode=2 reuse not bit-exact vs v1 ref"
    print(
        f"[43a] F5b packed-QKV v2 valid={valid_43}: mask_mode=1(save) & mask_mode=2(reuse) BIT-EXACT vs v1 "
        f"(chunk0 kv=1 + chunk1 kv_shared_reuse); mask_bytes={mask_bytes_43} == formula",
        flush=True,
    )

    # [43b] valid=32344 sparse microbench: mask_mode 0 vs 1 vs 2
    valid_43b = 32344
    q4_43b, k_43b, v_43b = _make_sparse_packed_43(valid_43b, 4, dev)
    recv6_43b = torch.cat([q4_43b, k_43b, v_43b], dim=1).contiguous()
    sinks_43b = torch.randn((4,), dtype=torch.float32, device=dev) * 0.5
    mask_bytes_43b = sm80_ext.sage_attn_v4_mask_bytes(valid_43b, 4)
    mask_43b = torch.zeros((mask_bytes_43b,), dtype=torch.uint8, device=dev)
    ws_43b = torch.empty((sm80_ext.sage_attn_v4_ws_bytes(valid_43b, 4, 1, True),), dtype=torch.uint8, device=dev)
    out_43b = torch.empty((valid_43b, 4, 128), dtype=torch.bfloat16, device=dev)
    common_43b = dict(
        kv_shared_reuse=False, out_h_lo=0, sm_scale=sm_scale_43,
        sparse_top_p=0.92, sparse_local_radius=16, sparse_protected_tail=0,
    )
    sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
        recv6_43b, sinks_43b, out_43b, ws_43b, valid_43b, 4, 1,
        ext_mask_bits=mask_43b, mask_mode=1, **common_43b,
    )
    torch.cuda.synchronize(dev)

    def _m0_43b():
        sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
            recv6_43b, sinks_43b, out_43b, ws_43b, valid_43b, 4, 1,
            ext_mask_bits=None, mask_mode=0, **common_43b,
        )

    def _m1_43b():
        sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
            recv6_43b, sinks_43b, out_43b, ws_43b, valid_43b, 4, 1,
            ext_mask_bits=mask_43b, mask_mode=1, **common_43b,
        )

    def _m2_43b():
        sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
            recv6_43b, sinks_43b, out_43b, ws_43b, valid_43b, 4, 1,
            ext_mask_bits=mask_43b, mask_mode=2, **common_43b,
        )

    ms_m0_43b = bench(_m0_43b, 2, 5)
    ms_m1_43b = bench(_m1_43b, 2, 5)
    ms_m2_43b = bench(_m2_43b, 2, 5)
    out0_43b = torch.empty_like(out_43b)
    out2_43b = torch.empty_like(out_43b)
    sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
        recv6_43b, sinks_43b, out0_43b, ws_43b, valid_43b, 4, 1,
        ext_mask_bits=None, mask_mode=0, **common_43b,
    )
    sm80_ext.sage_attn_from_packed_qkv_d128_v2_cpp(
        recv6_43b, sinks_43b, out2_43b, ws_43b, valid_43b, 4, 1,
        ext_mask_bits=mask_43b, mask_mode=2, **common_43b,
    )
    assert torch.equal(out0_43b, out2_43b), "[43b] valid=32344 mask_mode=2 not bit-exact vs mask_mode=0"
    print(
        f"[43b] F5b valid={valid_43b} sparse 0.92: mask_mem={mask_bytes_43b / 1024.0:.1f} KiB | "
        f"mode0={ms_m0_43b:.2f}ms mode1(save)={ms_m1_43b:.2f}ms mode2(reuse)={ms_m2_43b:.2f}ms | "
        f"delta={ms_m0_43b - ms_m2_43b:+.2f}ms",
        flush=True,
    )
    assert ms_m0_43b > 0 and ms_m1_43b > 0 and ms_m2_43b > 0

    # 44. v0.6 Track F1 mixed-precision video-span alignment & ABI smoke test
    import types as _types_44
    from magi2_4gpu import w4a8_ep4 as _ep4_44

    def _raw_video_row_span_44(inv_perm_44, v_len_44):
        n_44 = int(inv_perm_44.numel())
        is_v_44 = (inv_perm_44 < v_len_44)
        best_s_44 = best_e_44 = 0
        i_44 = 0
        while i_44 < n_44:
            if bool(is_v_44[i_44].item()):
                j_44 = i_44
                while j_44 < n_44 and bool(is_v_44[j_44].item()):
                    j_44 += 1
                if (j_44 - i_44) > (best_e_44 - best_s_44):
                    best_s_44, best_e_44 = i_44, j_44
                i_44 = j_44
            else:
                i_44 += 1
        return best_s_44, best_e_44

    def _span_expected_44(inv_perm_44, v_len_44, row_bytes_44):
        best_s_44, best_e_44 = _raw_video_row_span_44(inv_perm_44, v_len_44)
        off_raw_44 = best_s_44 * row_bytes_44
        end_raw_44 = best_e_44 * row_bytes_44
        off_al_44 = ((off_raw_44 + 15) // 16) * 16
        len_al_44 = ((end_raw_44 - off_al_44) & ~255) if end_raw_44 > off_al_44 else 0
        return off_al_44, len_al_44

    row_bytes_44 = 6 * 128 * 2  # 1536 bytes per packed-QKV row quarter
    cases_44 = [
        ("100pct_video", torch.arange(256, dtype=torch.int64, device=dev), [256, 0, 0], row_bytes_44),
        ("0pct_video", torch.arange(256, dtype=torch.int64, device=dev), [0, 128, 128], row_bytes_44),
        ("video_prefix_audio_tail", torch.arange(256, dtype=torch.int64, device=dev), [128, 128, 0], row_bytes_44),
        (
            "text_prefix_video_middle_audio_tail",
            torch.cat([
                torch.arange(256, 384, dtype=torch.int64, device=dev),
                torch.arange(0, 128, dtype=torch.int64, device=dev),
                torch.arange(128, 256, dtype=torch.int64, device=dev),
            ]),
            [128, 128, 128],
            row_bytes_44,
        ),
        (
            "odd_start_row_bytes128",
            torch.cat([
                torch.tensor([255], dtype=torch.int64, device=dev),
                torch.arange(255, dtype=torch.int64, device=dev),
            ]),
            [255, 1, 0],
            128,
        ),
    ]

    def _validate_span_44(tag_v44, inv_v44, sizes_v44, rb_v44, off_v44, len_v44):
        v_len_v44 = int(sizes_v44[0])
        total_v44 = int(inv_v44.numel()) * rb_v44
        assert off_v44 % 16 == 0, f"[44a] {tag_v44} off={off_v44} not %16"
        assert len_v44 % 256 == 0, f"[44a] {tag_v44} len={len_v44} not %256"
        assert 0 <= off_v44 and off_v44 + len_v44 <= total_v44, (
            f"[44a] {tag_v44} span [{off_v44},{off_v44 + len_v44}) out of [0,{total_v44})"
        )
        for r_v44 in range(int(inv_v44.numel())):
            if int(inv_v44[r_v44].item()) >= v_len_v44:
                r_lo_v44 = r_v44 * rb_v44
                r_hi_v44 = (r_v44 + 1) * rb_v44
                assert not (off_v44 < r_hi_v44 and r_lo_v44 < off_v44 + len_v44), (
                    f"[44a] {tag_v44} non-video row {r_v44} overlaps span [{off_v44},{off_v44 + len_v44})"
                )
        exp_off_v44, exp_len_v44 = _span_expected_44(inv_v44, v_len_v44, rb_v44)
        assert (off_v44, len_v44) == (exp_off_v44, exp_len_v44), (
            f"[44a] {tag_v44} span=({off_v44},{len_v44}) != expected=({exp_off_v44},{exp_len_v44})"
        )

    def _validate_aligned_44(tag_a44, off_a44, len_a44, total_a44):
        assert off_a44 % 16 == 0, f"[44a] {tag_a44} off={off_a44} not %16"
        assert len_a44 % 256 == 0, f"[44a] {tag_a44} len={len_a44} not %256"
        assert 0 <= off_a44 and off_a44 + len_a44 <= total_a44, (
            f"[44a] {tag_a44} span [{off_a44},{off_a44 + len_a44}) out of [0,{total_a44})"
        )

    old_env_44 = {
        k_44: os.environ.get(k_44)
        for k_44 in ("MAGI2_SM80_CPP", "MAGI2_SM80_A2A", "MAGI2_A2A_FP8_MIXED")
    }
    try:
        os.environ["MAGI2_SM80_CPP"] = "1"
        os.environ["MAGI2_SM80_A2A"] = "1"
        os.environ["MAGI2_A2A_FP8_MIXED"] = "h2s"
        for tag_44, inv_case_44, sizes_case_44, rb_case_44 in cases_44:
            rows_44 = int(inv_case_44.numel())
            v_len_44 = int(sizes_case_44[0])
            obj_44 = _ep4_44.DistributedW4A8Magi2.__new__(_ep4_44.DistributedW4A8Magi2)
            obj_44._use_dual_island_a2a = True
            obj_44._a2a_span_key = None
            obj_44._step_idx = 0
            obj_44._a2a_cur_rows = 0
            obj_44._a2a_moe_v_span = None
            obj_44._a2a_attn_v_span = None
            obj_44.device = torch.device("cpu")
            ctx_44 = _types_44.SimpleNamespace(sizes=sizes_case_44, inv_perm=inv_case_44, valid=rows_44 * 4)
            obj_44._refresh_a2a_video_spans(ctx_44, rows_44)
            assert obj_44._a2a_span_key == (0, rows_44, rows_44 * 4), (
                f"[44a] {tag_44} unexpected span key {obj_44._a2a_span_key}"
            )
            assert obj_44._a2a_moe_v_span == ([0], [v_len_44]), (
                f"[44a] {tag_44} moe span {obj_44._a2a_moe_v_span} != ([0],[{v_len_44}])"
            )
            raw_lo_44, raw_hi_44 = _raw_video_row_span_44(inv_case_44, v_len_44)
            assert obj_44._a2a_attn_v_span == ([raw_lo_44], [raw_hi_44]), (
                f"[44a] {tag_44} attn row span {obj_44._a2a_attn_v_span} != ([{raw_lo_44}],[{raw_hi_44}])"
            )
            # Exercise 4-rank aligned byte-span computation via _a2a_mixed_params.
            obj_44._a2a_cur_rows = rows_44
            obj_44._a2a_moe_v_span = ([0, 0, 0, 0], [v_len_44] * 4)
            obj_44._a2a_attn_v_span = ([raw_lo_44] * 4, [raw_hi_44] * 4)
            fake_recv_44 = _types_44.SimpleNamespace(
                dtype=torch.bfloat16, nbytes=4 * rows_44 * rb_case_44
            )
            fake_send_44 = _types_44.SimpleNamespace(
                dtype=torch.bfloat16, nbytes=4 * rows_44 * rb_case_44
            )
            mixed_44 = obj_44._a2a_mixed_params(fake_recv_44, fake_send_44, True, "attn")
            assert mixed_44 is not None, f"[44a] {tag_44} _a2a_mixed_params returned None"
            offs_44, lens_44 = mixed_44
            assert len(offs_44) == 4 and len(lens_44) == 4, (
                f"[44a] {tag_44} mixed spans len != 4"
            )
            for rk_44 in range(4):
                _validate_span_44(
                    tag_44, inv_case_44, sizes_case_44, rb_case_44,
                    int(offs_44[rk_44]), int(lens_44[rk_44]),
                )
            if tag_44 == "odd_start_row_bytes128":
                assert offs_44[0] % 256 != 0, (
                    f"[44a] expected off%256!=0 for row_bytes=128, got {offs_44[0]}"
                )
            # order="moe" uses the modality-order video span; order="exact" always falls back to BF16.
            mixed_moe_44 = obj_44._a2a_mixed_params(fake_recv_44, fake_send_44, True, "moe")
            assert mixed_moe_44 is not None, f"[44a] {tag_44} order='moe' returned None"
            for rk_44 in range(4):
                _validate_aligned_44(
                    f"{tag_44}_moe_r{rk_44}", int(mixed_moe_44[0][rk_44]),
                    int(mixed_moe_44[1][rk_44]), rows_44 * rb_case_44,
                )
            assert obj_44._a2a_mixed_params(fake_recv_44, fake_send_44, True, "exact") is None, (
                f"[44a] {tag_44} order='exact' must return None"
            )

        # (a) Asymmetric per-rank video spans across 4 ranks (distinct attn/moe boundaries).
        asym_rows_44 = 256
        asym_rb_44 = row_bytes_44
        asym_cases_44 = [
            (torch.arange(256, dtype=torch.int64, device=dev), [128, 128, 0]),
            (
                torch.cat([
                    torch.arange(128, 256, dtype=torch.int64, device=dev),
                    torch.arange(0, 128, dtype=torch.int64, device=dev),
                ]),
                [128, 0, 128],
            ),
            (
                torch.cat([
                    torch.arange(64, 128, dtype=torch.int64, device=dev),
                    torch.arange(0, 64, dtype=torch.int64, device=dev),
                    torch.arange(128, 256, dtype=torch.int64, device=dev),
                ]),
                [64, 64, 128],
            ),
            (
                torch.cat([
                    torch.arange(128, 144, dtype=torch.int64, device=dev),
                    torch.arange(0, 128, dtype=torch.int64, device=dev),
                    torch.arange(144, 256, dtype=torch.int64, device=dev),
                ]),
                [128, 64, 64],
            ),
        ]
        asym_attn_lo_44, asym_attn_hi_44, asym_moe_hi_44 = [], [], []
        for inv_a44, sizes_a44 in asym_cases_44:
            v_len_a44 = int(sizes_a44[0])
            raw_lo_a44, raw_hi_a44 = _raw_video_row_span_44(inv_a44, v_len_a44)
            asym_attn_lo_44.append(raw_lo_a44)
            asym_attn_hi_44.append(raw_hi_a44)
            asym_moe_hi_44.append(v_len_a44)
        assert len(set(zip(asym_attn_lo_44, asym_attn_hi_44))) == 4, (
            f"[44a] asymmetric 4-rank spans not distinct: {asym_attn_lo_44}, {asym_attn_hi_44}"
        )
        obj_a44 = _ep4_44.DistributedW4A8Magi2.__new__(_ep4_44.DistributedW4A8Magi2)
        obj_a44.device = torch.device("cpu")
        obj_a44._a2a_cur_rows = asym_rows_44
        obj_a44._a2a_moe_v_span = ([0] * 4, asym_moe_hi_44)
        obj_a44._a2a_attn_v_span = (asym_attn_lo_44, asym_attn_hi_44)
        fake_recv_a44 = _types_44.SimpleNamespace(
            dtype=torch.bfloat16, nbytes=4 * asym_rows_44 * asym_rb_44
        )
        fake_send_a44 = _types_44.SimpleNamespace(
            dtype=torch.bfloat16, nbytes=4 * asym_rows_44 * asym_rb_44
        )
        for ord_a44 in ("attn", "moe"):
            mixed_a44 = obj_a44._a2a_mixed_params(fake_recv_a44, fake_send_a44, True, ord_a44)
            assert mixed_a44 is not None, f"[44a] asymmetric order={ord_a44} returned None"
            offs_a44, lens_a44 = mixed_a44
            assert len(offs_a44) == 4 and len(lens_a44) == 4
            for rk_a44 in range(4):
                inv_r44, sizes_r44 = asym_cases_44[rk_a44]
                if ord_a44 == "attn":
                    _validate_span_44(
                        f"asym_attn_r{rk_a44}", inv_r44, sizes_r44, asym_rb_44,
                        int(offs_a44[rk_a44]), int(lens_a44[rk_a44]),
                    )
                else:
                    _validate_aligned_44(
                        f"asym_moe_r{rk_a44}", int(offs_a44[rk_a44]),
                        int(lens_a44[rk_a44]), asym_rows_44 * asym_rb_44,
                    )
        assert obj_a44._a2a_mixed_params(fake_recv_a44, fake_send_a44, True, "exact") is None
        print(
            f"[44a] F1 video-span alignment: {len(cases_44)}/{len(cases_44)} cases + asymmetric 4-rank spans "
            "via _refresh_a2a_video_spans + _a2a_mixed_params safe & aligned "
            "(off%16==0, len%256==0; order='moe'/'exact' verified)",
            flush=True,
        )
    finally:
        for k_44, old_v_44 in old_env_44.items():
            if old_v_44 is None:
                os.environ.pop(k_44, None)
            else:
                os.environ[k_44] = old_v_44

    lib_44 = sm80_ext.get_lib()
    assert lib_44 is not None, "[44b] libmagi2_sm80.so not loaded"
    for sym_44, nargs_44 in [("magi2_a2a_run_fp8_mixed", 14), ("magi2_a2a_run_async_fp8_mixed", 15)]:
        fn_sym_44 = getattr(lib_44, sym_44, None)
        assert fn_sym_44 is not None, f"[44b] missing symbol {sym_44} in get_lib()"
        argtypes_44 = getattr(fn_sym_44, "argtypes", None)
        assert argtypes_44 is not None and len(argtypes_44) == nargs_44, (
            f"[44b] {sym_44} argtypes count {None if argtypes_44 is None else len(argtypes_44)} != {nargs_44}"
        )
    for wn_44 in ("dual_island_all_to_all_fp8_mixed", "dual_island_all_to_all_async_fp8_mixed"):
        assert callable(getattr(sm80_ext, wn_44, None)), f"[44b] missing sm80_ext wrapper {wn_44}"
    print(
        "[44b] F1 ABI smoke: magi2_a2a_run_fp8_mixed(14 argtypes) & "
        "magi2_a2a_run_async_fp8_mixed(15 argtypes) bound OK",
        flush=True,
    )

    # 45. v0.6 Track F2 single-slot offload & _auto_resident_layers monotonicity test
    from magi2_4gpu.run_4gpu import _auto_resident_layers as _arl_45
    points_45 = [1000, 32344, 50000, 66000, 78000, 95000, 140000, 220000, 350000]
    exp_45 = {1000: 36, 32344: 36, 50000: 36, 66000: 34, 78000: 34, 95000: 33, 140000: 32, 220000: 29, 350000: 25}
    prev_res_45 = 999
    prev_vram_45 = 999
    for v_45 in points_45:
        r_45 = _arl_45(v_45, moe_int8=True, cache_mode="Off", single_slot_offload=True)
        assert r_45 == exp_45[v_45], f"[45] single_slot res({v_45})={r_45} != {exp_45[v_45]}"
        assert r_45 <= prev_res_45, f"[45] single_slot non-monotonic at {v_45}"
        vram_45 = 36 if r_45 >= 36 else r_45 + 1
        assert vram_45 <= prev_vram_45, f"[45] single_slot total VRAM layers non-monotonic at {v_45}"
        prev_res_45, prev_vram_45 = r_45, vram_45
    assert _arl_45(32344, single_slot_offload=True) == 36, "[45] 540p must stay 36/36 all-VRAM"
    assert _arl_45(66000, single_slot_offload=True) == 34, "[45] 720p 66K must be 34 resident"
    assert (34 + 1) == 35
    exp_legacy_45 = {1000: 36, 32344: 36, 50000: 36, 66000: 36, 78000: 36, 95000: 31, 140000: 31, 220000: 28, 350000: 24}
    prev_legacy_45 = 999
    for v_45 in points_45:
        rl_45 = _arl_45(v_45, moe_int8=True, cache_mode="Off", single_slot_offload=False)
        assert rl_45 == exp_legacy_45[v_45], f"[45] legacy res({v_45})={rl_45} != {exp_legacy_45[v_45]}"
        assert rl_45 <= prev_legacy_45, f"[45] legacy non-monotonic at {v_45}"
        prev_legacy_45 = rl_45
    print(
        "[45] F2 single-slot offload table + monotonicity: 540p->36, 720p 66K->34 (35 VRAM layers); "
        "legacy single_slot_offload=False exact v0.5 table unchanged",
        flush=True,
    )

    # [45] Track F2 pure-CPU fake-pack lifecycle: P1-4 CPU path + _offload_slot_layer lifecycle.
    obj_f2 = _ep4_44.DistributedW4A8Magi2.__new__(_ep4_44.DistributedW4A8Magi2)
    obj_f2.device = torch.device("cpu")
    obj_f2._single_slot_offload = True
    obj_f2._offload_slot_gpu = None
    obj_f2._offload_slot_layer = None
    obj_f2._offload_free_pending = False
    obj_f2._ev_offload_free = None
    obj_f2._ev_offload_ready = None
    obj_f2._copy_stream = None
    obj_f2._unpack_stream = None
    obj_f2._aux_stream = None
    obj_f2._prefetched_layer = None
    obj_f2._prefetched_gpu = None
    obj_f2._moe_is_resident = {0: True, 34: False, 35: False}
    obj_f2._moe_packs = {
        li: {
            **{
                k: torch.full((4, 8), li + 1, dtype=torch.int8)
                for k in ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc")
            },
            "gu_cb": torch.ones((16,), dtype=torch.float32),
            "dn_cb": torch.ones((16,), dtype=torch.float32),
        }
        for li in (0, 34, 35)
    }
    obj_f2._init_offload_slot_gpu()
    assert obj_f2._offload_slot_gpu is not None and obj_f2._offload_slot_layer is None
    pack_34, off_34 = obj_f2._acquire_moe_gpu_pack(34)
    assert off_34 is True and pack_34 is obj_f2._offload_slot_gpu
    assert obj_f2._offload_slot_layer == 34
    assert torch.equal(pack_34["gu_q"], obj_f2._moe_packs[34]["gu_q"])
    obj_f2._release_moe_gpu_pack(34, True)
    assert obj_f2._offload_slot_layer == 35, (
        f"[45] release(34) must prefetch 35 into single slot, got {obj_f2._offload_slot_layer}"
    )
    pack_35, off_35 = obj_f2._acquire_moe_gpu_pack(35)
    assert off_35 is True and pack_35 is obj_f2._offload_slot_gpu
    assert torch.equal(pack_35["dn_q"], obj_f2._moe_packs[35]["dn_q"])
    obj_f2._step_idx = 7
    obj_f2._consec_skips = 1
    obj_f2._total_skips = 1
    obj_f2._skip_moe_this_step = True
    obj_f2._cur_h2_cpu = None
    obj_f2._prev_h2_cpu = None
    obj_f2._prev_r_cpu = None
    obj_f2._parallel_a2a_order = "moe"
    obj_f2._a2a_span_key = (7, 256, 1024)
    obj_f2._a2a_moe_v_span = ([0], [128])
    obj_f2._a2a_attn_v_span = ([0], [128])
    obj_f2._a2a_cur_rows = 256
    obj_f2._w4a8_last_main_mk = (256, 6144)
    obj_f2._sage_mask_cache = {}
    obj_f2._sage_mask_saved_step = {}
    obj_f2._sage_mask_keys = {}
    obj_f2._sage_mask_valid = 1024
    obj_f2._hit_steps = []
    obj_f2._last_step_was_hit = False
    obj_f2._sage_mask_cache[(0, 0)] = torch.zeros((4,), dtype=torch.uint8)
    obj_f2._sage_mask_saved_step[(0, 0)] = 7
    obj_f2._sage_mask_keys[(0, 0)] = (1024, 0.92, 16, 0, 4)
    obj_f2._pin_h2_slots = [None, None]
    obj_f2._pin_r_buf = None
    obj_f2._pin_h2_idx = 0
    obj_f2._vram_cache_decision = None
    obj_f2._use_i8_vram_cache = False
    obj_f2._i8_vram_hist_cap = 3
    obj_f2._h2_i8_buf = None
    obj_f2._h2_sc_buf = None
    obj_f2._r_hist_i8 = []
    obj_f2._pin_r_hist_i8 = [None, None]
    obj_f2._pin_r_hist_idx = 0
    obj_f2._num_den_buf = None
    obj_f2.reset_cache()
    assert obj_f2._offload_slot_layer is None and obj_f2._offload_free_pending is False
    assert obj_f2._offload_slot_gpu is not None, "[45] reset_cache must keep single slot allocated"
    assert obj_f2._step_idx == 0 and obj_f2._parallel_a2a_order == "exact"
    assert not obj_f2._sage_mask_cache and not obj_f2._sage_mask_saved_step
    pack_34b, off_34b = obj_f2._acquire_moe_gpu_pack(34)
    assert off_34b is True and torch.equal(pack_34b["gu_q"], obj_f2._moe_packs[34]["gu_q"])
    print(
        "[45] F2 CPU fake-pack offload slot lifecycle: init/acquire/release/reset/re-acquire OK",
        flush=True,
    )

    # [46] Track G1 calibrated _CACHE_PRESETS, dynamic set_cache_mode, consec scaling & env
    from magi2_4gpu import w4a8_ep4
    _presets_46 = w4a8_ep4._CACHE_PRESETS
    for _name_46 in ("Fast", "Turbo", "Taylor", "TaylorTurbo"):
        assert _name_46 in _presets_46, f"[46] missing cache preset {_name_46}"
        _p_46 = _presets_46[_name_46]
        assert len(_p_46) == 8, f"[46] {_name_46} must be 8-tuple, got {len(_p_46)}"
        _w_46, _t_46, _mc_46, _v_thr_46, _a_thr_46, _v_cs_46, _a_cs_46, _to_46 = _p_46
        assert all(isinstance(x, int) for x in (_w_46, _t_46, _mc_46, _to_46))
        assert all(isinstance(x, float) for x in (_v_thr_46, _a_thr_46, _v_cs_46, _a_cs_46))
    assert _presets_46["Fast"][3] >= 0.088, "[46] Fast v_thr must be >= 0.088 (v0.6 720p 0-HIT fix)"
    assert _presets_46["Fast"][2] == 1, "[46] Fast max_consec must be 1"
    assert _presets_46["Fast"][7] == 2, "[46] Fast must use 2nd-order TaylorSeer"
    for _name_46 in ("Taylor", "TaylorTurbo"):
        assert _presets_46[_name_46][5] > _presets_46[_name_46][6] >= 1.5, (
            f"[46] {_name_46} must enforce stricter audio consecutive-skip guard"
        )
    _dummy_46 = w4a8_ep4.DistributedW4A8Magi2.__new__(w4a8_ep4.DistributedW4A8Magi2)
    _dummy_46.cache_mode = "Off"
    _dummy_46._total_skips = 0
    _dummy_46._hit_steps = []
    _dummy_46._vram_cache_decision = True
    _dummy_46.set_cache_mode("Taylor")
    assert _dummy_46.cache_mode == "Taylor"
    assert _dummy_46._vram_cache_decision is None, "[46] set_cache_mode must clear _vram_cache_decision"
    assert _dummy_46.get_cache_stats()["cache_mode"] == "Taylor"
    _dummy_46._vram_cache_decision = False
    _dummy_46.set_cache_mode("Off")
    assert _dummy_46.cache_mode == "Off" and _dummy_46._vram_cache_decision is None
    try:
        _dummy_46.set_cache_mode("NotAMode")
    except ValueError:
        pass
    else:
        raise AssertionError("[46] invalid cache_mode must raise ValueError")
    assert _dummy_46.cache_mode == "Off"
    # Consecutive-skip threshold scaling + MAGI2_CACHE_* env parsing
    _env46_keys = ("MAGI2_CACHE_CONSEC_SCALE", "MAGI2_CACHE_AUDIO_RATIO")
    _env46_saved = {k: os.environ.get(k) for k in _env46_keys}
    try:
        os.environ.pop("MAGI2_CACHE_CONSEC_SCALE", None)
        os.environ.pop("MAGI2_CACHE_AUDIO_RATIO", None)
        assert sm80_ext.sm80_cache_consec_scale() == 0.0
        assert sm80_ext.sm80_cache_audio_ratio() == 0.0
        os.environ["MAGI2_CACHE_CONSEC_SCALE"] = "1.5"
        os.environ["MAGI2_CACHE_AUDIO_RATIO"] = "1.2"
        assert sm80_ext.sm80_cache_consec_scale() == 1.5
        assert sm80_ext.sm80_cache_audio_ratio() == 1.2
        os.environ["MAGI2_CACHE_CONSEC_SCALE"] = "-1"
        os.environ["MAGI2_CACHE_AUDIO_RATIO"] = "nan"
        assert sm80_ext.sm80_cache_consec_scale() == 0.0
        assert sm80_ext.sm80_cache_audio_ratio() == 0.0
        os.environ.pop("MAGI2_CACHE_CONSEC_SCALE", None)
        os.environ.pop("MAGI2_CACHE_AUDIO_RATIO", None)

        _skip46 = w4a8_ep4.DistributedW4A8Magi2.__new__(w4a8_ep4.DistributedW4A8Magi2)
        _skip46.cache_mode = "Taylor"
        _skip46._moe_first = 0
        _skip46._moe_last = 1
        _skip46._step_idx = 5
        _skip46.total_steps = 16
        _skip46._consec_skips = 0
        _skip46._total_skips = 0
        _skip46._hit_steps = []
        _skip46._last_step_was_hit = False
        _skip46._use_i8_vram_cache = False
        _skip46._r_hist_i8 = []
        _x46 = torch.zeros(4, 16, dtype=torch.bfloat16, device=dev)
        _skip46._prev_h2_cpu = torch.zeros(4, 16, dtype=torch.bfloat16)
        _skip46._prev_r_cpu = torch.zeros(4, 16, dtype=torch.bfloat16)
        _skip46._skip_moe_this_step = False
        _delta46 = [0.0, 0.0]
        _skip46._global_modality_rel_l1 = lambda x, p, c: (_delta46[0], _delta46[1])
        _v_thr46 = _presets_46["Taylor"][3]
        _v_cs46 = _presets_46["Taylor"][5]
        _a_cs46 = _presets_46["Taylor"][6]
        # consec=0 uses base thresholds (1.0x); consec=1 scales by v_cscale / a_cscale
        _delta46[:] = [_v_thr46 * 1.05, 0.0]
        assert _skip46._maybe_skip_moe(_x46, None) is None, "[46] consec=0 must reject >1.0x base v_thr"
        _delta46[:] = [_v_thr46 * 0.9, 0.0]
        assert _skip46._maybe_skip_moe(_x46, None) is not None, "[46] consec=0 must accept <=1.0x base v_thr"
        assert _skip46._consec_skips == 1
        _delta46[:] = [_v_thr46 * (_v_cs46 * 0.9), 0.0]
        assert _skip46._maybe_skip_moe(_x46, None) is not None, "[46] consec=1 must accept <=v_cscale*v_thr"
        assert _skip46._consec_skips == 2
        _skip46._consec_skips = 1
        _delta46[:] = [_v_thr46 * (_v_cs46 * 1.1), 0.0]
        assert _skip46._maybe_skip_moe(_x46, None) is None, "[46] scaled v_thr must reject drift"
        _skip46._consec_skips = 1
        _delta46[:] = [0.0, _presets_46["Taylor"][4] * (_a_cs46 * 1.1)]
        assert _skip46._maybe_skip_moe(_x46, None) is None, "[46] scaled a_thr must reject drift"
        os.environ["MAGI2_CACHE_CONSEC_SCALE"] = "1.5"
        _skip46._consec_skips = 1
        _delta46[:] = [_v_thr46 * 1.6, 0.0]
        assert _skip46._maybe_skip_moe(_x46, None) is None, "[46] MAGI2_CACHE_CONSEC_SCALE must cap drift"
        _delta46[:] = [0.0, _presets_46["Taylor"][4] * 1.55]
        assert _skip46._maybe_skip_moe(_x46, None) is None, "[46] a_cscale must be clamped <= MAGI2_CACHE_CONSEC_SCALE"
        os.environ["MAGI2_CACHE_AUDIO_RATIO"] = "1.2"
        _skip46._consec_skips = 0
        _delta46[:] = [0.0, _v_thr46 * 1.3]
        assert _skip46._maybe_skip_moe(_x46, None) is None, "[46] MAGI2_CACHE_AUDIO_RATIO must cap audio drift"
    finally:
        for _k_46, _v_46 in _env46_saved.items():
            if _v_46 is None:
                os.environ.pop(_k_46, None)
            else:
                os.environ[_k_46] = _v_46
    print("[46] G1 calibrated _CACHE_PRESETS (Fast order=2/max_consec=1), set_cache_mode, consec scaling & env OK", flush=True)

    # [47] Track G2 per-layer _sage_mask_plan & MAGI2_SAGE_LAYER_SCHEDULE
    from types import SimpleNamespace
    _env47_keys = (
        "MAGI2_SAGE_LAYER_SCHEDULE",
        "MAGI2_SAGE_MASK_REUSE_START",
        "MAGI2_SAGE_MASK_REUSE_INTERVAL",
    )
    _env47_saved = {k: os.environ.get(k) for k in _env47_keys}
    try:
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "0"
        assert sm80_ext.sm80_sage_layer_schedule_enabled() is False
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "1"
        assert sm80_ext.sm80_sage_layer_schedule_enabled() is True
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "0"
        os.environ["MAGI2_SAGE_MASK_REUSE_START"] = "2"
        os.environ["MAGI2_SAGE_MASK_REUSE_INTERVAL"] = "2"
        _dummy_47 = w4a8_ep4.DistributedW4A8Magi2.__new__(w4a8_ep4.DistributedW4A8Magi2)
        _dummy_47.device = dev
        _dummy_47._step_idx = 2
        _dummy_47._sage_mask_cache = {}
        _dummy_47._sage_mask_saved_step = {}
        _dummy_47._sage_mask_keys = {}
        _dummy_47._sage_mask_valid = -1
        _ctx_47 = SimpleNamespace(valid=1024)
        _layers_47 = ((2, 0.92), (12, 0.86))
        for _step_47, _want_47 in ((2, 1), (3, 2), (4, 1)):
            _dummy_47._step_idx = _step_47
            for _li_47, _tp_47 in _layers_47:
                _mode_47, _buf_47 = _dummy_47._sage_mask_plan(
                    _ctx_47, _li_47, 0, 24, _tp_47, 16, 0
                )
                assert _mode_47 == _want_47, (
                    f"[47] step={_step_47} layer={_li_47} mask_mode={_mode_47} != {_want_47}"
                )
                assert _buf_47 is not None and _buf_47.is_cuda and _buf_47.numel() > 0
        assert len(_dummy_47._sage_mask_cache) == 2
        _ctx_47.valid = 2048
        _dummy_47._step_idx = 4
        for _li_47, _tp_47 in _layers_47:
            _mode_47, _buf_47 = _dummy_47._sage_mask_plan(
                _ctx_47, _li_47, 0, 24, _tp_47, 16, 0
            )
            assert _mode_47 == 1, f"[47] ctx.valid change must invalidate (layer={_li_47})"
            assert _buf_47 is not None and _buf_47.is_cuda and _buf_47.numel() > 0
        assert _dummy_47._sage_mask_valid == 2048
        # Changing top_p or loc_rad at fixed ctx.valid must invalidate _sage_mask_keys cleanly
        # even at step=5 (where step-saved_step=1 < interval=2 would otherwise reuse mode=2).
        _k47 = (2, 0)
        assert _dummy_47._sage_mask_keys[_k47][1] == 0.92
        _dummy_47._step_idx = 5
        _mode_47, _ = _dummy_47._sage_mask_plan(_ctx_47, 2, 0, 24, 0.86, 16, 0)
        assert _mode_47 == 1, "[47] top_p change must force mask recompute (mode=1, not reuse)"
        assert _dummy_47._sage_mask_keys[_k47][1] == 0.86
        assert _dummy_47._sage_mask_saved_step[_k47] == 5
        _dummy_47._step_idx = 6
        _mode_47, _ = _dummy_47._sage_mask_plan(_ctx_47, 2, 0, 24, 0.86, 8, 0)
        assert _mode_47 == 1, "[47] loc_rad change must force mask recompute (mode=1, not reuse)"
        assert _dummy_47._sage_mask_keys[_k47][2] == 8
        assert _dummy_47._sage_mask_saved_step[_k47] == 6
    finally:
        for _k_47, _v_47 in _env47_saved.items():
            if _v_47 is None:
                os.environ.pop(_k_47, None)
            else:
                os.environ[_k_47] = _v_47
    print("[47] G2 per-layer _sage_mask_plan (heterogeneous top_p) + layer-schedule toggle OK", flush=True)

    # [48] Track G3 ConditionCache round-trip, corruption recovery, true disk LRU & immutability
    import time as _time_48
    from magi2_4gpu.cond_cache import ConditionCache
    with tempfile.TemporaryDirectory() as _td_48:
        _root_48 = Path(_td_48)
        _model_48 = _root_48 / "dummy_model.safetensors"
        _model_48.write_bytes(b"dummy-model-v0.7")
        _png_48 = _root_48 / "dummy.png"
        _png_48.write_bytes(b"\x89PNG\r\n\x1a\n" + b"v07-condition-cache-payload")
        _cache_dir_48 = str(_root_48 / "cache")
        _cc_48 = ConditionCache(_cache_dir_48, max_disk_gb=1.0)
        _tk_48 = _cc_48.text_key(str(_model_48), "a cinematic test prompt", [])
        _ik_48 = _cc_48.image_key(str(_model_48), str(_png_48), 512, 896)
        assert isinstance(_tk_48, str) and len(_tk_48) == 64
        assert isinstance(_ik_48, str) and len(_ik_48) == 64
        assert _tk_48 != _ik_48
        assert _cc_48.get("text", _tk_48) is None and _cc_48.get("image", _ik_48) is None
        _payload_48 = {
            "text_emb": torch.arange(16, dtype=torch.float32).reshape(2, 8),
            "first_frame": torch.ones((1, 3, 4, 4), dtype=torch.bfloat16),
        }
        _cc_48.put("text", _tk_48, _payload_48)
        _hit_mem_48 = _cc_48.get("text", _tk_48)
        assert _hit_mem_48 is not None and torch.equal(_hit_mem_48["text_emb"], _payload_48["text_emb"])
        assert torch.equal(_hit_mem_48["first_frame"], _payload_48["first_frame"])
        # RAM clone immutability: mutating returned tensor must not mutate cached tensor
        _hit_mem_48["text_emb"].add_(100.0)
        _hit_mem2_48 = _cc_48.get("text", _tk_48)
        assert torch.equal(_hit_mem2_48["text_emb"], _payload_48["text_emb"]), (
            "[48] mutating get() result must not mutate cached RAM tensor"
        )
        _cc_disk_48 = ConditionCache(_cache_dir_48, max_disk_gb=1.0)
        _hit_disk_48 = _cc_disk_48.get("text", _tk_48)
        assert _hit_disk_48 is not None and torch.equal(_hit_disk_48["text_emb"], _payload_48["text_emb"])
        assert torch.equal(_hit_disk_48["first_frame"], _payload_48["first_frame"])
        _hit_disk_48["text_emb"].add_(50.0)
        assert torch.equal(
            ConditionCache(_cache_dir_48, max_disk_gb=1.0).get("text", _tk_48)["text_emb"],
            _payload_48["text_emb"],
        ), "[48] mutating disk get() result must not mutate cached tensor"
        _png_48.write_bytes(b"\x89PNG\r\n\x1a\n" + b"MUTATED-condition-cache-payload")
        assert _cc_48.image_key(str(_model_48), str(_png_48), 512, 896) != _ik_48, (
            "[48] image_key must be content-addressed"
        )
        _stats_a_48 = _root_48 / "audio_stats_a.safetensors"
        _stats_b_48 = _root_48 / "audio_stats_b.safetensors"
        _stats_a_48.write_bytes(b"audio-stats-a")
        _stats_b_48.write_bytes(b"audio-stats-b")
        _ak_a_48 = _cc_48.audio_key(str(_model_48), str(_png_48), "ref_audio", "", str(_stats_a_48))
        _ak_b_48 = _cc_48.audio_key(str(_model_48), str(_png_48), "ref_audio", "", str(_stats_b_48))
        assert _ak_a_48 != _ak_b_48, "[48] audio_key must differentiate audio_stats_path"
        assert _ak_a_48 == _cc_48.audio_key(str(_model_48), str(_png_48), "ref_audio", "", str(_stats_a_48))
        _pt_files_48 = sorted(Path(_cache_dir_48).rglob("*.pt"))
        assert _pt_files_48, "[48] put() must persist a .pt file on disk"
        _pt_files_48[0].write_bytes(b"corrupted-not-a-torch-file")
        _cc_fresh_48 = ConditionCache(_cache_dir_48, max_disk_gb=1.0)
        assert _cc_fresh_48.get("text", _tk_48) is None, "[48] corrupt .pt must return None"
        assert not _pt_files_48[0].exists(), "[48] corrupt .pt must be cleaned up"
        # True disk LRU: budget ~2 entries; touching key 1 makes key 2 the eviction victim
        _lru_probe_dir_48 = _root_48 / "lru_probe"
        _cc_probe_48 = ConditionCache(str(_lru_probe_dir_48), max_disk_gb=1.0)
        _cc_probe_48.put("text", "lru_probe", {"t": torch.full((4096,), 0.0)})
        _entry_bytes_48 = sum(p.stat().st_size for p in _lru_probe_dir_48.rglob("*.pt"))
        assert 0 < _entry_bytes_48 < 200 * 1024, f"[48] unexpected entry size {_entry_bytes_48}"
        _lru_dir_48 = _root_48 / "lru"
        _budget_gb_48 = (_entry_bytes_48 * 2.2) / (1024 ** 3)
        _cc_lru_48 = ConditionCache(str(_lru_dir_48), max_disk_gb=_budget_gb_48)
        for _i_48 in range(3):
            _cc_lru_48.put("text", f"lru_key_{_i_48}", {"t": torch.full((4096,), float(_i_48))})
            _time_48.sleep(0.02)
        _cc_touch_48 = ConditionCache(str(_lru_dir_48), max_disk_gb=_budget_gb_48)
        assert _cc_touch_48.get("text", "lru_key_1") is not None
        _time_48.sleep(0.02)
        _cc_lru_48.put("text", "lru_key_3", {"t": torch.full((4096,), 3.0)})
        _lru_files_48 = {p.stem for p in _lru_dir_48.rglob("*.pt")}
        assert "lru_key_1" in _lru_files_48 and "lru_key_3" in _lru_files_48, (
            f"[48] touched key 1 and new key 3 must survive: {_lru_files_48}"
        )
        assert "lru_key_2" not in _lru_files_48, (
            f"[48] touching key 1 must make key 2 the LRU victim: {_lru_files_48}"
        )
        # max_disk_gb=0 -> RAM-only, zero disk files
        _cc_ram_48 = ConditionCache(str(_root_48 / "ram_only"), max_disk_gb=0)
        _cc_ram_48.put("text", "ram_key", {"t": torch.ones((8,))})
        assert _cc_ram_48.get("text", "ram_key") is not None
        assert _cc_ram_48.stats()["disk_entries"] == 0
        assert not list((_root_48 / "ram_only").rglob("*.pt"))
    print("[48] G3 ConditionCache round-trip, immutability, audio_key, corruption recovery & true disk LRU OK", flush=True)

    # [49] Track G4 --preset resolution & CLI override precedence
    import argparse as _argparse_49
    import copy as _copy_49
    from magi2_4gpu.run_4gpu import PRESETS, apply_preset_to_args, _apply_job_runtime_overrides
    assert set(PRESETS) >= {"quality", "balanced", "fast", "turbo", "draft"}
    assert PRESETS["fast"]["sage_dense_steps"] == 2, "[49] fast must use 2 dense warmup steps"
    _base_49 = _argparse_49.Namespace(
        preset="balanced", resolution="540p", steps=16, fps=12.5, seconds=5.0,
        aspect_ratio="16:9", seed=42, cache_mode="Off", sage_sparse=False,
        sage_top_p=None, a2a_fp8_mixed="0", sage_mask_reuse=False,
        sage_layer_schedule=False, sage_dense_steps=2,
        no_sage_sparse=False, no_sage_mask_reuse=False, no_sage_layer_schedule=False,
    )
    _bal_49 = apply_preset_to_args(_copy_49.deepcopy(_base_49), [])
    assert _bal_49.sage_sparse is True
    assert _bal_49.a2a_fp8_mixed == "h2s"
    assert _bal_49.sage_mask_reuse is True
    assert _bal_49.cache_mode == "Taylor"
    _draft_49 = _copy_49.deepcopy(_base_49)
    _draft_49.preset = "draft"
    apply_preset_to_args(_draft_49, [])
    assert _draft_49.resolution == "540p" and _draft_49.steps == 12
    assert _draft_49.cache_mode == "Taylor"
    for _p_49 in ("quality", "balanced", "fast", "turbo", "draft"):
        _a_49 = _copy_49.deepcopy(_base_49)
        _a_49.preset = _p_49
        apply_preset_to_args(_a_49, [])
        assert _a_49.cache_mode in ("Off", "Fast", "Turbo", "Taylor", "TaylorTurbo")
    _ov_49 = _copy_49.deepcopy(_base_49)
    _ov_49.cache_mode = "Off"
    _ov_49.resolution = "720p"
    apply_preset_to_args(
        _ov_49, ["--preset", "balanced", "--cache-mode", "Off", "--resolution", "720p"]
    )
    assert _ov_49.cache_mode == "Off" and _ov_49.resolution == "720p"
    # --no-sage-* flags must win over preset defaults
    _ns_49 = _copy_49.deepcopy(_base_49)
    _ns_49.no_sage_layer_schedule = True
    apply_preset_to_args(_ns_49, ["--preset", "fast", "--no-sage-layer-schedule"])
    assert _ns_49.sage_layer_schedule is False and _ns_49.no_sage_layer_schedule is True
    _ns2_49 = _copy_49.deepcopy(_base_49)
    _ns2_49.no_sage_sparse = True
    apply_preset_to_args(_ns2_49, ["--preset", "balanced", "--no-sage-sparse"])
    assert _ns2_49.sage_sparse is False
    _ns3_49 = _copy_49.deepcopy(_base_49)
    _ns3_49.no_sage_mask_reuse = True
    apply_preset_to_args(_ns3_49, ["--preset", "balanced", "--no-sage-mask-reuse"])
    assert _ns3_49.sage_mask_reuse is False
    # quality@720p -> Fast cache mode (both CLI and per-job runtime override)
    _q_49 = _copy_49.deepcopy(_base_49)
    _q_49.preset = "quality"
    _q_49.resolution = "720p"
    apply_preset_to_args(_q_49, ["--preset", "quality", "--resolution", "720p"])
    assert _q_49.cache_mode == "Fast"
    with _apply_job_runtime_overrides(None, {"preset": "quality", "resolution": "720p"}, _q_49) as _effq_49:
        assert _effq_49["cache_mode"] == "Fast"
    # Prompt text containing --steps=4 must never be parsed as a CLI override
    _pr_49 = _copy_49.deepcopy(_base_49)
    _pr_49.preset = "draft"
    apply_preset_to_args(_pr_49, ["--preset", "draft", "--prompt", "--steps=4"])
    assert _pr_49.steps == 12 and _pr_49.resolution == "540p", (
        f"[49] --prompt '--steps=4' must not override draft steps: {_pr_49.steps}"
    )
    print("[49] G4 --preset resolution, --no-sage-* flags, quality@720p->Fast & prompt-override guard OK", flush=True)

    # [50] Track G5 serve_http.py loopback API, cancel protocol, CSRF, SSE & Range
    import base64 as _base64_50
    import json as _json_50
    import threading as _threading_50
    import urllib.error as _urllib_error_50
    import urllib.request as _urllib_request_50
    from magi2_4gpu.serve_http import (
        PRESET_DEFAULTS,
        Magi2Handler,
        _mint_download_token,
        _parse_multipart_form_data,
        _to_epoch,
        _validate_remote_url,
        create_server,
    )
    assert _to_epoch("2026-01-01T02:00:00+02:00") == _to_epoch("2026-01-01T00:00:00Z")
    assert PRESET_DEFAULTS["draft"]["steps"] == 12
    assert PRESET_DEFAULTS["draft"]["resolution"] == "540p"
    with tempfile.TemporaryDirectory() as _td_50:
        _key_50 = os.urandom(12).hex()
        _srv_50 = create_server(_td_50, host="127.0.0.1", port=0, api_key=_key_50)
        _base_url_50 = f"http://127.0.0.1:{_srv_50.server_address[1]}"
        _thr_50 = _threading_50.Thread(
            target=_srv_50.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        _thr_50.start()

        def _req_50(path, *, method="GET", data=None, headers=None, expect=None):
            _hdrs_50 = dict(headers or {})
            _hdrs_50.setdefault("X-API-Key", _key_50)
            _r_50 = _urllib_request_50.Request(
                _base_url_50 + path, data=data, headers=_hdrs_50, method=method
            )
            try:
                with _urllib_request_50.urlopen(_r_50, timeout=5) as _resp_50:
                    _code_50, _body_50, _h_50 = _resp_50.status, _resp_50.read(), _resp_50.headers
            except _urllib_error_50.HTTPError as _e_50:
                _code_50, _body_50, _h_50 = _e_50.code, _e_50.read(), _e_50.headers
            if expect is not None:
                assert _code_50 == expect, (
                    f"[50] {method} {path}: HTTP {_code_50} != {expect} ({_body_50[:200]})"
                )
            return _code_50, _body_50, _h_50

        def _new_job_50(extra=None):
            _body = {"prompt": "a cinematic test clip", "preset": "balanced"}
            if extra:
                _body.update(extra)
            _c, _b, _ = _req_50(
                "/api/jobs", method="POST", data=_json_50.dumps(_body).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=202,
            )
            return _json_50.loads(_b)["job_id"]

        try:
            _c_50, _b_50, _h_50 = _req_50("/", headers={"X-API-Key": ""}, expect=200)
            assert b"MAGI-2" in _b_50
            assert _h_50.get("X-Content-Type-Options") == "nosniff"
            assert _h_50.get("X-Frame-Options") == "DENY"
            assert _h_50.get("Referrer-Policy") == "no-referrer"
            _req_50("/api/health", headers={"X-API-Key": ""}, expect=401)
            _c_50, _b_50, _ = _req_50("/api/health", expect=200)
            _health_50 = _json_50.loads(_b_50)
            assert _health_50["ok"] is True
            assert "queue_depth" in _health_50 and "running_jobs" in _health_50
            _req_50("/api/uploads", method="POST", data=b"not-an-image", expect=415)
            _c_50, _b_50, _ = _req_50(
                "/api/uploads", method="POST",
                data=b"\x89PNG\r\n\x1a\n" + b"dummy-png-payload", expect=200,
            )
            _uid_50 = _json_50.loads(_b_50)["upload_id"]
            assert isinstance(_uid_50, str) and _uid_50.endswith(".png")
            _jid_50 = _new_job_50({"upload_id": _uid_50})
            assert (_srv_50.pending_dir / f"{_jid_50}.json").is_file()
            assert (_srv_50.status_dir / f"{_jid_50}.json").is_file()
            _c_50, _b_50, _ = _req_50(f"/api/jobs/{_jid_50}", expect=200)
            assert _json_50.loads(_b_50)["state"] == "queued"
            # GET /api/jobs list endpoint must return created job
            _c_50, _b_50, _ = _req_50("/api/jobs?limit=10", expect=200)
            _jlist_50 = _json_50.loads(_b_50).get("jobs", [])
            assert any(j.get("job_id") == _jid_50 for j in _jlist_50), _jlist_50
            # HEAD /events returns 200 immediately with 0 body bytes
            _c_50, _b_50, _ = _req_50(f"/api/jobs/{_jid_50}/events", method="HEAD", expect=200)
            assert len(_b_50) == 0, f"[50] HEAD /events must have 0 body bytes, got {len(_b_50)}"
            # Queued-job cancel: unlinks pending/<id>.json and marks status cancelled
            _c_50, _b_50, _ = _req_50(f"/api/jobs/{_jid_50}/cancel", method="POST", data=b"", expect=200)
            _cancel_50 = _json_50.loads(_b_50)
            assert _cancel_50["ok"] is True and _cancel_50["cancelled"] == "queued"
            assert not (_srv_50.pending_dir / f"{_jid_50}.json").exists()
            _c_50, _b_50, _ = _req_50(f"/api/jobs/{_jid_50}", expect=200)
            assert _json_50.loads(_b_50)["state"] == "cancelled"
            # Running-job cancel: worker claimed pending -> running; creates cancel/<id>
            _rid_50 = _new_job_50()
            (_srv_50.pending_dir / f"{_rid_50}.json").replace(
                _srv_50.running_dir / f"{_rid_50}.json"
            )
            _c_50, _b_50, _ = _req_50(f"/api/jobs/{_rid_50}/cancel", method="POST", data=b"", expect=200)
            _rcancel_50 = _json_50.loads(_b_50)
            assert _rcancel_50["cancelled"] == "running" and _rcancel_50["cancel_requested"] is True
            assert (_srv_50.cancel_dir / _rid_50).is_file()
            assert _json_50.loads((_srv_50.status_dir / f"{_rid_50}.json").read_text())["state"] != "cancelled"
            # _worker is not a valid job id
            _req_50("/api/jobs/_worker", expect=400)
            _req_50("/api/jobs/_worker/cancel", method="POST", data=b"", expect=400)
            # Transfer-Encoding rejected with 501
            _req_50(
                "/api/jobs", method="POST", data=b"{}",
                headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
                expect=501,
            )
            # CSRF + Content-Type guards
            _req_50(
                "/api/jobs", method="POST", data=b"{}",
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                expect=403,
            )
            _req_50(
                "/api/jobs", method="POST", data=b"{}",
                headers={"Content-Type": "text/plain"}, expect=415,
            )
            # Seed range guard
            _req_50(
                "/api/jobs", method="POST",
                data=_json_50.dumps({"prompt": "x", "seed": 2 ** 40}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=400,
            )
            (_srv_50.output_dir / "sample.mp4").write_bytes(bytes(range(64)))
            _c_50, _b_50, _h_50 = _req_50(
                "/api/outputs/sample.mp4", headers={"Range": "bytes=0-15"}, expect=206
            )
            assert len(_b_50) == 16 and _b_50 == bytes(range(16))
            assert _h_50.get("Content-Range") == "bytes 0-15/64"
            _req_50("/api/outputs/sample.mp4", headers={"Range": "bytes=1_000-2_000"}, expect=416)
            _c_50, _, _ = _req_50("/api/outputs/../secret.mp4")
            assert _c_50 in (400, 404), f"[50] traversal must be rejected, got {_c_50}"

            # ---- Ark v3 (Huobao Drama SandaiVideoAdapter) compat --------------
            def _raw_req_50(url, *, method="GET", data=None, headers=None):
                _r = _urllib_request_50.Request(
                    url, data=data, headers=dict(headers or {}), method=method
                )
                try:
                    with _urllib_request_50.urlopen(_r, timeout=5) as _resp:
                        return _resp.status, _resp.read(), _resp.headers
                except _urllib_error_50.HTTPError as _e:
                    return _e.code, _e.read(), _e.headers

            _png_a_50 = b"\x89PNG\r\n\x1a\n" + b"ark-first-frame-payload"
            _png_b_50 = b"\x89PNG\r\n\x1a\n" + b"ark-reference-image-payload"
            _wav_50 = (
                b"RIFF" + (38).to_bytes(4, "little") + b"WAVE"
                + b"fmt " + (16).to_bytes(4, "little")
                + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
                + (8000).to_bytes(4, "little") + (16000).to_bytes(4, "little")
                + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
                + b"data" + (2).to_bytes(4, "little") + b"\x00\x00"
            )
            _ark_body_50 = {
                "model": "magi-2",
                "resolution": "1080p",
                "duration": 12,
                "ratio": "16:9",
                "content": [
                    {"type": "text", "text": "a robot dancing in the rain"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + _base64_50.b64encode(_png_a_50).decode("ascii")
                        },
                        "role": "first_frame",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + _base64_50.b64encode(_png_b_50).decode("ascii")
                        },
                        "role": "reference_image",
                    },
                    {
                        "type": "audio_url",
                        "audio_url": {
                            "url": "data:audio/wav;base64,"
                            + _base64_50.b64encode(_wav_50).decode("ascii")
                        },
                        "role": "reference_audio",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "http://example.invalid/last.png"},
                        "role": "last_frame",
                    },
                ],
            }
            _c_50, _b_50, _ = _req_50(
                "/api/v3/contents/generations/tasks", method="POST",
                data=_json_50.dumps(_ark_body_50).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=200,
            )
            _ark_50 = _json_50.loads(_b_50)
            assert _ark_50["id"] and _ark_50["status"] == "queued"
            assert _ark_50["model"] == "magi-2" and isinstance(_ark_50["created_at"], int)
            _ark_id_50 = _ark_50["id"]
            _ark_pend_50 = _json_50.loads(
                (_srv_50.pending_dir / f"{_ark_id_50}.json").read_text(encoding="utf-8")
            )
            assert _ark_pend_50["resolution"] == "720p", _ark_pend_50
            assert _ark_pend_50["seconds"] == 8.0, _ark_pend_50
            assert _ark_pend_50["preset"] == "balanced", _ark_pend_50
            assert _ark_pend_50["enhance"] is False, _ark_pend_50
            _ark_img_50 = Path(_ark_pend_50["image"])
            assert _ark_img_50.is_file() and _ark_img_50.parent == _srv_50.uploads_dir, _ark_pend_50
            _ark_rg_50 = _ark_pend_50.get("reference_groups") or []
            assert len(_ark_rg_50) == 2, _ark_rg_50
            assert any(
                "image_path" in g and Path(g["image_path"]).is_file() for g in _ark_rg_50
            ), _ark_rg_50
            assert any(
                "audio_path" in g and Path(g["audio_path"]).is_file() for g in _ark_rg_50
            ), _ark_rg_50
            _ark_st_50 = _json_50.loads(
                (_srv_50.status_dir / f"{_ark_id_50}.json").read_text(encoding="utf-8")
            )
            _ark_st_50.update({"state": "done", "filename": "ark_out.mp4"})
            (_srv_50.status_dir / f"{_ark_id_50}.json").write_text(
                _json_50.dumps(_ark_st_50), encoding="utf-8"
            )
            _mp4_50 = b"\x00\x00\x00\x18ftypmp42" + bytes(range(64))
            (_srv_50.output_dir / "ark_out.mp4").write_bytes(_mp4_50)
            _c_50, _b_50, _ = _req_50(
                f"/api/v3/contents/generations/tasks/{_ark_id_50}", expect=200
            )
            _ark_res_50 = _json_50.loads(_b_50)
            assert _ark_res_50["status"] == "succeeded", _ark_res_50
            assert _ark_res_50["progress"] == 100, _ark_res_50
            _ark_vurl_50 = _ark_res_50["content"]["video_url"]
            assert "?dl=" in _ark_vurl_50 and _key_50 not in _ark_vurl_50, _ark_vurl_50
            assert _ark_vurl_50.startswith(_base_url_50 + "/api/outputs/")
            _c_noauth, _b_noauth, _ = _raw_req_50(_ark_vurl_50)
            assert _c_noauth == 200 and _b_noauth == _mp4_50
            _c_rng, _b_rng, _h_rng = _raw_req_50(
                _ark_vurl_50, headers={"Range": "bytes=0-15"}
            )
            assert _c_rng == 206 and _b_rng == _mp4_50[:16]
            assert _h_rng.get("Content-Range") == f"bytes 0-15/{len(_mp4_50)}"
            _tampered_50 = _ark_vurl_50[:-1] + ("0" if _ark_vurl_50[-1] != "0" else "1")
            _c_tamp, _, _ = _raw_req_50(_tampered_50)
            assert _c_tamp == 401, _c_tamp
            _expired_tok_50 = _mint_download_token(_key_50, "ark_out.mp4", ttl_sec=-10)
            _c_exp, _, _ = _raw_req_50(
                f"{_base_url_50}/api/outputs/ark_out.mp4?dl={_expired_tok_50}"
            )
            assert _c_exp == 401, _c_exp
            _wrong_file_tok_50 = _mint_download_token(_key_50, "sample.mp4")
            _c_wf, _, _ = _raw_req_50(
                f"{_base_url_50}/api/outputs/ark_out.mp4?dl={_wrong_file_tok_50}"
            )
            assert _c_wf == 401, _c_wf
            _c_50, _b_50, _ = _req_50(
                f"/v3/contents/generations/tasks/{_ark_id_50}", expect=200
            )
            assert _json_50.loads(_b_50)["status"] == "succeeded"
            _c_50, _b_50, _ = _req_50(
                "/api/v3/contents/generations/tasks", method="POST",
                data=_json_50.dumps({"model": "magi-2-turbo", "prompt": "cancel me"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=200,
            )
            _ark2_id_50 = _json_50.loads(_b_50)["id"]
            _ark2_pend_50 = _json_50.loads(
                (_srv_50.pending_dir / f"{_ark2_id_50}.json").read_text(encoding="utf-8")
            )
            assert _ark2_pend_50["preset"] == "turbo", _ark2_pend_50
            _c_50, _b_50, _ = _req_50(
                f"/api/v3/contents/generations/tasks/{_ark2_id_50}", method="DELETE", expect=200
            )
            _del_ark_50 = _json_50.loads(_b_50)
            assert _del_ark_50["id"] == _ark2_id_50
            assert _del_ark_50["status"] == "cancelled" and _del_ark_50["cancelled"] == "queued"
            assert not (_srv_50.pending_dir / f"{_ark2_id_50}.json").exists()
            # Remote media URLs are blocked by default (SSRF safety)
            _c_50, _b_50, _ = _req_50(
                "/api/v3/contents/generations/tasks", method="POST",
                data=_json_50.dumps({
                    "model": "magi-2",
                    "content": [
                        {"type": "text", "text": "ssrf probe"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "http://example.invalid/x.png"},
                            "role": "reference_image",
                        },
                    ],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=400,
            )
            assert _json_50.loads(_b_50)["error"] == "remote_media_url_disabled"
            # Bad magic base64 rejected
            _req_50(
                "/api/v3/contents/generations/tasks", method="POST",
                data=_json_50.dumps({
                    "model": "magi-2",
                    "content": [
                        {"type": "text", "text": "bad magic"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + _base64_50.b64encode(b"not-a-png").decode("ascii")
                            },
                            "role": "first_frame",
                        },
                    ],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=415,
            )

            # ---- OpenAI /v1/models & /v1/videos compat -----------------------
            _c_50, _b_50, _ = _req_50("/v1/models", expect=200)
            _models_50 = _json_50.loads(_b_50)
            _mids_50 = {m["id"] for m in _models_50.get("data", [])}
            assert _models_50.get("object") == "list"
            assert "magi-2" in _mids_50 and "magi-2-turbo" in _mids_50
            _bnd_50 = "----Magi2Boundary50"

            def _mp_part_50(name, value=None, filename=None, content_type=None, data=None):
                _disp = f'Content-Disposition: form-data; name="{name}"'
                if filename is not None:
                    _disp += f'; filename="{filename}"'
                _lines = [f"--{_bnd_50}", _disp]
                if content_type:
                    _lines.append(f"Content-Type: {content_type}")
                _lines.append("")
                _head = ("\r\n".join(_lines) + "\r\n").encode("utf-8")
                _payload = data if data is not None else str(value).encode("utf-8")
                return _head + _payload + b"\r\n"

            _mp_body_50 = (
                _mp_part_50("prompt", "a cat surfing a wave")
                + _mp_part_50("model", "magi-2-fast")
                + _mp_part_50("size", "896x512")
                + _mp_part_50("seconds", "5")
                + _mp_part_50(
                    "input_reference",
                    filename="ref.png",
                    content_type="image/png",
                    data=_png_a_50,
                )
                + f"--{_bnd_50}--\r\n".encode("utf-8")
            )
            _c_50, _b_50, _ = _req_50(
                "/v1/videos", method="POST", data=_mp_body_50,
                headers={"Content-Type": f"multipart/form-data; boundary={_bnd_50}"},
                expect=200,
            )
            _ov_50 = _json_50.loads(_b_50)
            assert _ov_50["object"] == "video" and _ov_50["status"] == "queued"
            assert _ov_50["model"] == "magi-2-fast" and _ov_50["seconds"] == "5"
            _ov_id_50 = _ov_50["id"]
            _ov_pend_50 = _json_50.loads(
                (_srv_50.pending_dir / f"{_ov_id_50}.json").read_text(encoding="utf-8")
            )
            assert _ov_pend_50["preset"] == "fast", _ov_pend_50
            assert _ov_pend_50["resolution"] == "540p", _ov_pend_50
            assert _ov_pend_50["aspect_ratio"] == "16:9", _ov_pend_50
            _ov_img_50 = Path(_ov_pend_50["image"])
            assert _ov_img_50.is_file() and _ov_img_50.parent == _srv_50.uploads_dir
            assert _ov_img_50 == _ark_img_50, "content-addressed uploads must dedup"
            _c_50, _b_50, _ = _req_50("/v1/videos?limit=10", expect=200)
            _ov_list_50 = _json_50.loads(_b_50)
            assert _ov_list_50.get("object") == "list"
            assert any(v.get("id") == _ov_id_50 for v in _ov_list_50.get("data", []))
            _c_50, _b_50, _ = _req_50(f"/v1/videos/{_ov_id_50}", expect=200)
            _ov_get_50 = _json_50.loads(_b_50)
            assert _ov_get_50["status"] == "queued" and _ov_get_50["progress"] == 0
            _req_50(f"/v1/videos/{_ov_id_50}/content", expect=409)
            _ov_st_50 = _json_50.loads(
                (_srv_50.status_dir / f"{_ov_id_50}.json").read_text(encoding="utf-8")
            )
            _ov_st_50.update({"state": "done", "filename": "openai_out.mp4"})
            (_srv_50.status_dir / f"{_ov_id_50}.json").write_text(
                _json_50.dumps(_ov_st_50), encoding="utf-8"
            )
            _mp4_ov_50 = b"\x00\x00\x00\x18ftypmp42" + bytes(range(32, 96))
            (_srv_50.output_dir / "openai_out.mp4").write_bytes(_mp4_ov_50)
            _c_50, _b_50, _ = _req_50(f"/v1/videos/{_ov_id_50}", expect=200)
            _ov_done_50 = _json_50.loads(_b_50)
            assert _ov_done_50["status"] == "completed" and _ov_done_50["progress"] == 100
            assert _ov_done_50["completed_at"] is not None and _ov_done_50["error"] is None
            _c_50, _b_50, _h_50 = _req_50(
                f"/v1/videos/{_ov_id_50}/content",
                headers={"Range": "bytes=0-15"}, expect=206,
            )
            assert _b_50 == _mp4_ov_50[:16]
            assert _h_50.get("Content-Range") == f"bytes 0-15/{len(_mp4_ov_50)}"
            _vdl_50 = _mint_download_token(_key_50, "openai_out.mp4")
            _c_vdl, _b_vdl, _ = _raw_req_50(
                f"{_base_url_50}/v1/videos/{_ov_id_50}/content?dl={_vdl_50}"
            )
            assert _c_vdl == 200 and _b_vdl == _mp4_ov_50
            _c_50, _b_50, _ = _req_50(
                "/v1/videos", method="POST",
                data=_json_50.dumps({"prompt": "delete me", "model": "magi-2"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=200,
            )
            _ov3_id_50 = _json_50.loads(_b_50)["id"]
            _c_50, _b_50, _ = _req_50(
                f"/v1/videos/{_ov3_id_50}", method="DELETE", expect=200
            )
            _ov3_del_50 = _json_50.loads(_b_50)
            assert _ov3_del_50["id"] == _ov3_id_50 and _ov3_del_50["deleted"] is True
            assert _ov3_del_50["object"] == "video.deleted"
            assert not (_srv_50.pending_dir / f"{_ov3_id_50}.json").exists()
            # Malformed multipart rejected
            _req_50(
                "/v1/videos", method="POST", data=b"not-multipart",
                headers={"Content-Type": "multipart/form-data; boundary=zzz"}, expect=400,
            )
            # Unsupported model rejected
            _req_50(
                "/v1/videos", method="POST",
                data=_json_50.dumps({"prompt": "x", "model": "sora-2"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, expect=400,
            )
            # ?dl= must not be accepted on POST routes
            _dl_post_50 = _mint_download_token(_key_50, "sample.mp4")
            _req_50(
                f"/api/jobs?dl={_dl_post_50}", method="POST", data=b"{}",
                headers={"Content-Type": "application/json", "X-API-Key": ""}, expect=401,
            )

            # ---- v0.7.1 adversarial audit regression checks -----------------
            # 1) Empty api_key omits ?dl= on Ark v3 video_url
            with tempfile.TemporaryDirectory() as _td_50nk:
                _srv_50nk = create_server(_td_50nk, host="127.0.0.1", port=0, api_key="")
                _thr_50nk = _threading_50.Thread(
                    target=_srv_50nk.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
                )
                _thr_50nk.start()
                try:
                    _base_50nk = f"http://127.0.0.1:{_srv_50nk.server_address[1]}"
                    _c_nk, _b_nk, _ = _raw_req_50(
                        _base_50nk + "/api/v3/contents/generations/tasks",
                        method="POST",
                        data=_json_50.dumps({"prompt": "nokey test", "model": "magi-2"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    assert _c_nk == 200, _c_nk
                    _nk_id = _json_50.loads(_b_nk)["id"]
                    _nk_st = _json_50.loads(
                        (_srv_50nk.status_dir / f"{_nk_id}.json").read_text(encoding="utf-8")
                    )
                    _nk_st.update({"state": "done", "filename": "nokey.mp4"})
                    (_srv_50nk.status_dir / f"{_nk_id}.json").write_text(
                        _json_50.dumps(_nk_st), encoding="utf-8"
                    )
                    (_srv_50nk.output_dir / "nokey.mp4").write_bytes(_mp4_50)
                    _c_nk, _b_nk, _ = _raw_req_50(
                        _base_50nk + f"/api/v3/contents/generations/tasks/{_nk_id}"
                    )
                    _nk_url = _json_50.loads(_b_nk)["content"]["video_url"]
                    assert _nk_url == _base_50nk + "/api/outputs/nokey.mp4", _nk_url
                    assert "?dl=" not in _nk_url
                finally:
                    _srv_50nk.shutdown()
                    _srv_50nk.server_close()
                    _thr_50nk.join(timeout=5)
            # 2) ?dl= rejected on SSE, GET /api/jobs, DELETE /v1/videos/<id>
            _dl_any_50 = _mint_download_token(_key_50, "sample.mp4")
            _req_50(
                f"/api/jobs/{_jid_50}/events?dl={_dl_any_50}",
                headers={"X-API-Key": ""}, expect=401,
            )
            _req_50(f"/api/jobs?dl={_dl_any_50}", headers={"X-API-Key": ""}, expect=401)
            _req_50(
                f"/v1/videos/{_ov3_id_50}?dl={_dl_any_50}", method="DELETE",
                headers={"X-API-Key": ""}, expect=401,
            )
            # 3) HEAD video content ?dl= -> 200 0 bytes, then DELETE resets _head_only
            _c_h50, _b_h50, _h_h50 = _raw_req_50(
                f"{_base_url_50}/v1/videos/{_ov_id_50}/content?dl={_vdl_50}", method="HEAD"
            )
            assert _c_h50 == 200 and _b_h50 == b"", (_c_h50, _b_h50[:80])
            assert _h_h50.get("Content-Length") == str(len(_mp4_ov_50))
            _c_d50, _b_d50, _ = _req_50(f"/v1/videos/{_ov_id_50}", method="DELETE", expect=200)
            assert _json_50.loads(_b_d50)["deleted"] is True
            # 4) DELETE /api/jobs -> 405 with Allow header (no DELETE advertised)
            _c_a50, _b_a50, _h_a50 = _req_50("/api/jobs", method="DELETE", expect=405)
            _allow_50 = _h_a50.get("Allow", "")
            assert "GET" in _allow_50 and "POST" in _allow_50 and "DELETE" not in _allow_50, _allow_50
            _c_o50, _b_o50, _h_o50 = _req_50("/api/jobs", method="OPTIONS", expect=405)
            assert "DELETE" in _h_o50.get("Allow", "")
            # 5) _csrf_ok passes behind --trust-proxy with X-Forwarded-Proto https
            with tempfile.TemporaryDirectory() as _td_50tp:
                _srv_50tp = create_server(
                    _td_50tp, host="127.0.0.1", port=0, api_key=_key_50, trust_proxy=True
                )
                _thr_50tp = _threading_50.Thread(
                    target=_srv_50tp.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
                )
                _thr_50tp.start()
                try:
                    _base_50tp = f"http://127.0.0.1:{_srv_50tp.server_address[1]}"
                    _tp_headers = {
                        "X-API-Key": _key_50,
                        "Content-Type": "application/json",
                        "Host": "example.com",
                        "Origin": "https://example.com",
                        "X-Forwarded-Proto": "https",
                    }
                    _c_tp, _b_tp, _ = _raw_req_50(
                        _base_50tp + "/api/jobs", method="POST",
                        data=_json_50.dumps({"prompt": "csrf proxy test"}).encode("utf-8"),
                        headers=_tp_headers,
                    )
                    assert _c_tp == 202, (_c_tp, _b_tp[:200])
                finally:
                    _srv_50tp.shutdown()
                    _srv_50tp.server_close()
                    _thr_50tp.join(timeout=5)
            _c_tp2, _b_tp2, _ = _raw_req_50(
                _base_url_50 + "/api/jobs", method="POST",
                data=_json_50.dumps({"prompt": "csrf proxy test"}).encode("utf-8"),
                headers={
                    "X-API-Key": _key_50,
                    "Content-Type": "application/json",
                    "Host": "example.com",
                    "Origin": "https://example.com",
                    "X-Forwarded-Proto": "https",
                },
            )
            assert _c_tp2 == 403, (_c_tp2, _b_tp2[:200])
            # 6) _build_public_base_url rejects poisoned Host values
            class _DummyHandler50:
                def __init__(self, _host):
                    self.headers = {"Host": _host}
                    self.server = _srv_50
            for _bad_host in ("evil%2f", "host:abc", "good.example\r\nEvil: 1", "host:0"):
                _pb50 = Magi2Handler._build_public_base_url(_DummyHandler50(_bad_host))
                assert _pb50 == f"http://127.0.0.1:{_srv_50.server_address[1]}", (_bad_host, _pb50)
            assert (
                Magi2Handler._build_public_base_url(_DummyHandler50("good.example:8080"))
                == "http://good.example:8080"
            )
            # 7) iterative multipart parser: quoted boundary, quoted '; name=prompt',
            #    binary CRLF payload, max_parts cap
            _q_bnd50 = "b;nd;q"
            _bin50 = b"\x00bin\r\n--notboundary\r\n\r\nEND\r"
            _mp50 = (
                (
                    f"--{_q_bnd50}\r\n"
                    'Content-Disposition: form-data; name="prompt"\r\n\r\nhello\r\n'
                    f"--{_q_bnd50}\r\n"
                    'Content-Disposition: form-data; name="input_reference"; '
                    'filename="shot;01; name=prompt.png"\r\n'
                    "Content-Type: image/png\r\n\r\n"
                ).encode("utf-8")
                + _bin50
                + f"\r\n--{_q_bnd50}--\r\n".encode("utf-8")
            )
            _parts50 = _parse_multipart_form_data(
                f'multipart/form-data; boundary="{_q_bnd50}"', _mp50
            )
            assert len(_parts50) == 2, _parts50
            assert _parts50[0]["name"] == "prompt" and _parts50[0]["data"] == b"hello"
            assert _parts50[1]["name"] == "input_reference"
            assert _parts50[1]["filename"] == "shot;01; name=prompt.png"
            assert _parts50[1]["data"] == _bin50
            try:
                _parse_multipart_form_data(
                    f'multipart/form-data; boundary="{_q_bnd50}"', _mp50, max_parts=1
                )
                raise AssertionError("[50] max_parts must reject extra parts")
            except ValueError:
                pass
            # 8) startup guard + remote URL validation
            with tempfile.TemporaryDirectory() as _td_50g:
                try:
                    create_server(
                        _td_50g, host="0.0.0.0", port=0, api_key="", allow_remote_media=True
                    )
                    raise AssertionError(
                        "[50] non-loopback + allow_remote_media + empty key must fail"
                    )
                except ValueError:
                    pass
            for _bad_url50 in (
                "ftp://example.com/a.png",
                "file:///etc/passwd",
                "http://169.254.169.254/latest/meta-data/",
                "http://127.0.0.1:1/a.png",
            ):
                try:
                    _validate_remote_url(_bad_url50, allow_private=False)
                    raise AssertionError(f"[50] remote URL must be blocked: {_bad_url50}")
                except ValueError:
                    pass
            _validate_remote_url("http://1.1.1.1/a.png", allow_private=False)
            _validate_remote_url("http://127.0.0.1:1/a.png", allow_private=True)
        finally:
            _srv_50.shutdown()
            _srv_50.server_close()
            _thr_50.join(timeout=5)
    print("[50] G5 serve_http loopback API, cancel protocol, CSRF, SSE HEAD & Range 206 OK", flush=True)

    sm80_ext.shutdown_sm80_ext()
    print("\nALL 50/50 TIER-1 SM80 C++ KERNEL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
