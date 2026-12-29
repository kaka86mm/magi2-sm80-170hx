#!/usr/bin/env python3
"""Tier-1 Bit-Exactness & Microbenchmark Verification for libmagi2_sm80.so on CMP 170HX."""
import sys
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

    sm80_ext.shutdown_sm80_ext()
    print("\nALL TIER-1 SM80 C++ KERNEL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
