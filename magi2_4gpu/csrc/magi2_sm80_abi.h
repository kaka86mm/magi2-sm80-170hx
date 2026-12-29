// C ABI contract shared across magi2_sm80_ext.cu, magi2_moe_int8.cu, magi2_sage_attn.cu, and sm80_ext.py.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =========================================================================
// LUT initialization (initializes constant E4M3 LUT in every TU)
// =========================================================================
void magi2_sm80_init_lut(int device_id);
void magi2_moe_int8_init_lut(int device_id);

// =========================================================================
// 1. Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA all_to_all
// =========================================================================
void* magi2_a2a_create(int rank, int device_id, const char* session_id);
void magi2_a2a_run(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes, void* stream);
// Async overlap API: enqueues DualIslandA2A on high-priority s_comm stream (slot_id in 0..7)
void magi2_a2a_run_async(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                         void* caller_stream, int slot_id);
void magi2_a2a_wait(void* handle, void* caller_stream, int slot_id);
void magi2_a2a_destroy(void* handle);

// =========================================================================
// 2. Persistent 4-Stream cuBLAS Pool (+ dedicated aux handle for 2-part BF16 linear)
// =========================================================================
void* magi2_cublas_pool_create(int device_id);
void magi2_cublas_pool_destroy(void* handle);
void magi2_moe_gemm_4stream(void* pool_h, const void* X, const void* W, void* Y,
                            const int32_t* h_counts, int num_experts, int N, int K, void* stream);
// 2-part BF16-TC exact FP32 linear (e.g., attn.linear_g: [T, 6144] bf16 -> [T, 64] fp32)
void magi2_linear_2part_bf16(void* pool_h, const void* X_bf16, const void* W_hi, const void* W_lo,
                             const void* Bias_opt, void* Out_fp32, int T, int N, int K, void* stream);

// =========================================================================
// 3. MoE BF16 Unpack / FWHT / Gather / Scatter / Counting-Sort / Head S2H-H2S
// =========================================================================
void magi2_unpack_w4a8_indexed(const void* Q, const void* SR, const void* SC, const void* CB,
                               const void* Ids, void* Out, int B_act, int N, int K_half,
                               int N_groups, void* stream);
void magi2_swiglu7_fwht256(const void* GU, void* Out, int M, int D, void* stream);
void magi2_fwht256_strided(const void* In, void* Out, int M, int D, int64_t in_row_stride, void* stream);
void magi2_gather_rows_u4(const void* Src, const void* Idx_i64, void* Dst, int M, int D, void* stream);
void magi2_gather_rows_i32(const void* Src, const void* Idx_i32, void* Dst, int M, int D, void* stream);
void magi2_weighted_scatter_add_u4(const void* Src, const void* Toks_i64, const void* Wts, void* Dst,
                                   int M, int D, int64_t dst_row_stride, void* stream);
void magi2_weighted_scatter_add_i32(const void* Src, const void* Toks_i32, const void* Wts, void* Dst,
                                    int M, int D, int64_t dst_row_stride, void* stream);
void magi2_f32_to_bf16_u4(const void* In_f32, void* Out_bf16, int64_t n_elems, void* stream);

// 2-pass zero-spill E=256 counting sort: Ids [S, top_k] int64 + Probs [S, top_k] fp32
// -> Counts [256] int32, Offsets [256] int32 (scratch), SortedToks [S*top_k] int32, SortedWts [S*top_k] fp32
void magi2_moe_count_and_perm_e256(const void* Ids_i64, const void* Probs_f32,
                                   void* Counts_i32, void* Offsets_i32,
                                   void* SortedToks_i32, void* SortedWts_f32,
                                   int S, int top_k, void* stream);

// uint4 single-head S2H extract & H2S insert for MoE 4-head compute-comm pipeline
// Extract: X_shd [s, ws*lH, D] -> Send [ws, s, D] for local head_idx in 0..lH-1
void magi2_moe_extract_head_s2h(const void* X_shd, void* Send_head, int s, int ws, int lH,
                                int head_idx, int D, void* stream);
// Insert: Recv [ws, s, D] -> Out_shd [s, ws*lH, D] at local head_idx in 0..lH-1
void magi2_moe_insert_head_h2s(const void* Recv_head, void* Out_shd, int s, int ws, int lH,
                               int head_idx, int D, void* stream);
// Full-tensor uint4 S2H / H2S transpose (for non-pipelined mode)
void magi2_transpose_s2h_u4(const void* X_shd, void* Send_wshd, int s, int ws, int h_loc, int D, void* stream);
void magi2_transpose_h2s_u4(const void* Recv_wshd, void* Out_shd, int s, int ws, int h_loc, int D, void* stream);

// =========================================================================
// 4. All-C++ Zero-Spill mHC (RMSNorm+Proj, Sinkhorn-20, Pre-Mix+RMSNorm, In-Place Post)
// =========================================================================
void magi2_mhc_rmsnorm_proj(const void* S, const void* W_hi, const void* W_lo, const void* Bias,
                            void* H_out, int T, int K, void* stream);
void magi2_mhc_sinkhorn20_n4(const void* H_fp32, void* PreW_bf16, void* PostW_bf16, void* Res_bf16,
                             int T, float eps, void* stream);
void magi2_mhc_pre_mix_n4(const void* S_bf16, const void* PreW_bf16, void* Out_bf16,
                          int T, int C, void* stream);
void magi2_mhc_pre_mix_rmsnorm_n4(const void* S_bf16, const void* PreW_bf16, const void* RmsW_fp32,
                                  void* Out_bf16, int T, int C, int s0, int s1, int num_mod,
                                  float eps, void* stream);
void magi2_mhc_post_n4_inplace(void* S_inout_bf16, const void* BranchOut_bf16,
                               const void* PostW_bf16, const void* Res_bf16,
                               int T, int C, void* stream);

// =========================================================================
// 5. Attention & Modality RMSNorm + Fused Strided QKV Pack + Chunked H2S Gate
// =========================================================================
void magi2_rms_norm_modality(const void* X, const void* W, void* Out,
                             int T, int D, int s0, int s1, int num_mod, float eps, void* stream);
void magi2_qk_norm_invperm_rope_d128(const void* X, const void* W, const void* InvPerm,
                                     const void* Rope, void* Out, int rows, int H, int rope_dim,
                                     int s0, int s1, int num_mod, float eps, void* stream);
void magi2_pack_qkv_s2h(const void* Q, const void* K, const void* V_mod, const void* InvPerm,
                        void* Send, int s, int hq, int hkv, int D, void* stream);
// Fused strided QKV [rows, (4*hq + 8*hkv)*128] -> Send [4, rows, q_cnt + 2*kv_cnt, 128]
// Performs Q/K modality RMSNorm + inv_perm + RoPE and V inv_perm in ONE zero-copy kernel!
void magi2_qkv_norm_rope_pack_s2h_chunk(const void* QKV, const void* Qw, const void* Kw,
                                        const void* InvPerm, const void* Rope, void* Send,
                                        int rows, int hq, int hkv,
                                        int q_lo, int q_cnt, int kv_lo, int kv_cnt,
                                        int rope_dim, int s0, int s1, int num_mod,
                                        float q_eps, float k_eps, void* stream);
void magi2_unpack_qkv_hnd(const void* Recv, void* Q_hnd, void* K_hnd, void* V_hnd,
                          int valid, int hq, int hkv, int D, void* stream);
void magi2_unpack_qkv_shd(const void* Recv, void* Q_shd, void* K_shd, void* V_shd,
                          int S, int hq, int hkv, int D, void* stream);
void magi2_flash_sink_rescale(const void* Y_hnd, const void* LSE, const void* Sinks, void* Out_shd,
                              int valid, int h_cnt, int lo, int H_tot, int D, void* stream);
void magi2_h2s_perm_sigmoid_gate(const void* Recv, const void* Perm, const void* Gate, void* Out,
                                 int s, int ws, int h_loc, int D, void* stream);
// Chunked H2S gate: Recv_chunk [ws, s, h_cnt, D] -> writes heads [rk*h_loc_tot + h_lo .. +h_cnt) in Out [s, ws*h_loc_tot*D]
void magi2_h2s_perm_sigmoid_gate_chunk(const void* Recv_chunk, const void* Perm, const void* Gate,
                                       void* Out, int s, int ws, int h_loc_tot, int h_lo, int h_cnt,
                                       int D, void* stream);

// =========================================================================
// 6. Exact 3-Part BF16-TC MoE Router + 1-Warp Top-8 Epilogue
// =========================================================================
void magi2_moe_route_exact(void* pool_h, const void* X_shd, void* X_hsd_tmp,
                           const void* W_hi, const void* W_mid, const void* W_lo,
                           const void* Bias, void* Logits_tmp, void* Probs, void* Ids,
                           int S, int lH, int E, int D, float route_scale, void* stream);
// Single-head exact router (for MoE 4-head pipeline!): X_sd [S, D] -> Probs [S, 8], Ids [S, 8]
void magi2_moe_route_exact_1head(void* pool_h, const void* X_sd,
                                 const void* W_hi, const void* W_mid, const void* W_lo,
                                 const void* Bias, void* Logits_tmp, void* Probs, void* Ids,
                                 int S, int E, int D, float route_scale, void* stream);

// =========================================================================
// 7. Track B1: Zero-Spill SM80 W4A8 INT8 Block-256 MoE Engine (magi2_moe_int8.cu)
//    Activation quantization uses per-token [M] FP32 scales (one scale per row).
// =========================================================================
void magi2_unpack_w4a8_to_i8(const void* Q, const void* SR, const void* CB,
                             const void* Ids, void* Out_i8,
                             int B_act, int N, int K_half, int N_groups, void* stream);
// Per-token [M] FP32 scales: Scales_f32 [M], one scale per row.
void magi2_fwht256_to_i8_blk256(const void* In_bf16, void* Out_i8, void* Scales_f32,
                                int M, int D, int64_t in_row_stride, void* stream);
// Per-token [M] FP32 scales: Src_scales [src_rows] -> Dst_scales [M].
void magi2_gather_rows_i8_blk256(const void* Src_i8, const void* Src_scales, const void* Idx_i32,
                                 void* Dst_i8, void* Dst_scales, int M, int D, void* stream);
// Fused W_gate_up (INT8 TC m16n8k32, BM=128, BN=128) + SwiGLU7 -> Tmp_h_bf16 -> FWHT-256 + per-token [M] INT8 scales!
// Tile_table: [num_tiles, 3] int32 = (row_start, row_end, local_e) built with BM=128.
// E_ids: [B_act] int32 mapping local_e -> global bank expert index in W_gu_sc [lE, 2*D_exp].
// X_scales [M] and Out_h_scales [M] are per-token FP32 scales.
void magi2_moe_gate_up_swiglu_fwht_i8(const void* X_i8, const void* X_scales,
                                      const void* W_gu_i8, const void* W_gu_sc,
                                      const void* E_ids, const void* Tile_table, int num_tiles,
                                      void* Tmp_h_bf16, void* Out_h_i8, void* Out_h_scales,
                                      int M, int D_in, int D_exp, void* stream);
// Grouped W_down (INT8 TC m16n8k32, BM=64, BN=256) with per-token [M] H_scales + per-channel W_dn_sc -> BF16
void magi2_moe_down_i8_blk256(const void* H_i8, const void* H_scales,
                              const void* W_dn_i8, const void* W_dn_sc,
                              const void* E_ids, const void* Tile_table, int num_tiles,
                              void* Out_bf16, int M, int D_out, int D_exp, void* stream);

// =========================================================================
// 8. Track B2: Zero-Spill SM80 SageAttention-2 (magi2_sage_attn.cu)
//    SageAttention-2 SM80: INT8 QK^T + u8*s8 PV (both m16n8k32) + K-smooth + Algebraically Exact Sink
// =========================================================================
size_t magi2_sage_attn_ws_bytes(int valid, int hq, int hkv);
void magi2_sage_attn_d128(const void* Q_hnd, const void* K_hnd, const void* V_hnd,
                          const void* Sinks_f32, void* Out_shd,
                          void* Workspace, size_t ws_bytes,
                          int valid, int hq, int hkv,
                          int out_h_lo, int out_h_tot, float sm_scale, void* stream);

#ifdef __cplusplus
}  // extern "C"
#endif
