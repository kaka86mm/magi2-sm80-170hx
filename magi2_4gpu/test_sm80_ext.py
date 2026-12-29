#!/usr/bin/env python3
"""Tier-1 Bit-Exactness & Microbenchmark Verification for libmagi2_sm80.so on CMP 170HX."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from magi2_4gpu import sm80_ext
from magi2_4gpu.kernels_sm80 import (
    build_tile_table_fast,
    fused_swiglu7_hadamard_triton,
    get_hadamard,
    grouped_mm_sm80,
    unpack_w4a8_indexed_triton,
    weighted_scatter_add_triton,
)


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

    sm80_ext.shutdown_sm80_ext()
    print("\nALL TIER-1 SM80 C++ KERNEL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
