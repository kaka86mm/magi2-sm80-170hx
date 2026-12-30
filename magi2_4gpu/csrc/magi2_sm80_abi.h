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
// v0.3 Track C3a: Cross-island FP8 E4M3 compressed DualIslandA2A (intra-island NV12 stays BF16;
// cross-island 2 quarters packed per-128-elem group to FP8 E4M3 + fp16 scale -> ~1.97x less PCIe bytes).
// q_bytes MUST be a multiple of 256 (128 BF16 elements).
void magi2_a2a_run_fp8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes, void* stream);
void magi2_a2a_run_async_fp8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                             void* caller_stream, int slot_id);
void magi2_bf16_to_fp8_grp128(const void* In_bf16, void* Out_fp8, void* Scales_f16,
                              int64_t n_groups, void* stream);
void magi2_fp8_to_bf16_grp128(const void* In_fp8, const void* Scales_f16, void* Out_bf16,
                              int64_t n_groups, void* stream);
// v0.5 Track E1: Cross-island INT8 grp128 compressed DualIslandA2A (intra-island NV12 stays exact BF16;
// cross-island 2 quarters packed per-128-elem group to INT8 + fp16 scale -> ~1.97x less PCIe bytes,
// 7-bit mantissa = 16x finer quantization than FP8 E4M3). q_bytes MUST be a multiple of 256.
// Cross-island INT8 maps NaN->0 and saturates +/-Inf (matching FP8 E4M3 A2A semantics; intra-island NVLink stays exact BF16).
void magi2_a2a_run_i8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes, void* stream);
void magi2_a2a_run_async_i8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                            void* caller_stream, int slot_id);
void magi2_bf16_to_i8_grp128(const void* In_bf16, void* Out_i8, void* Scales_f16,
                             int64_t n_groups, void* stream);
void magi2_i8_to_bf16_grp128(const void* In_i8, const void* Scales_f16, void* Out_bf16,
                             int64_t n_groups, void* stream);
// v0.6 Track F1: Modality-aware mixed-precision cross-island DualIslandA2A!
// Intra-island NV12 P2P stays 100% exact BF16. Cross-island quarters compress ONLY the
// guaranteed-video contiguous byte span [off[r], off[r] + len[r]) to FP8 E4M3 grp128,
// keeping prefix [0, off[r]) and suffix [off[r]+len[r], q_bytes) 100% exact BF16
// (preserving 44.1 kHz audio phase and text precision).
// q_bytes, off0..off3, send_ptr, and recv_ptr MUST be 16-byte aligned; each len0..len3 MUST be
// a multiple of 256 bytes; off0..off3 and len0..len3 MUST be identical across all 4 ranks
// (in bytes; off + len <= q_bytes).
// is_h2s == 0 (S2H): rank r sends using (off[r], len[r]) and receives from rem_k using (off[rem_k], len[rem_k]).
// is_h2s == 1 (H2S): rank r sends to rem_k using (off[rem_k], len[rem_k]) and receives using (off[r], len[r]).
// All 4 ranks iterate over global_max_wire so k_a2a_barrier4 never deadlocks.
void magi2_a2a_run_fp8_mixed(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                             size_t off0, size_t off1, size_t off2, size_t off3,
                             size_t len0, size_t len1, size_t len2, size_t len3,
                             int is_h2s, void* stream);
void magi2_a2a_run_async_fp8_mixed(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                                   size_t off0, size_t off1, size_t off2, size_t off3,
                                   size_t len0, size_t len1, size_t len2, size_t len3,
                                   int is_h2s, void* caller_stream, int slot_id);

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
// v0.3 Track C3b: Zero-copy SM80 C++ W4A16 rotated BF16 linear (optional FWHT-256 + unpack + cuBLAS BF16->Out_bf16)
// Q [N, K/2] u8, SR [N, K/16] e4m3, SC [N] fp32, CB [16] fp32, X_rot_ws [M, K] bf16 (may be NULL if rot_size==0),
// W_bf16_ws [N, K] bf16, Out_bf16 [M, N] bf16.
void magi2_w4a16_linear_bf16(void* pool_h, const void* X_bf16, const void* Q, const void* SR,
                             const void* SC, const void* CB, void* X_rot_ws, void* W_bf16_ws,
                             void* Out_bf16, int M, int N, int K, int rot_size, void* stream);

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
// v0.5 Track E1: Strided chunked H2S gate separating Gate head stride (gate_h_loc_tot=16) from
// Out head stride (out_h_loc_tot=12 for chunks 0..2 or 4 for chunk 3) for zero-copy tail-split linear_proj!
void magi2_h2s_perm_sigmoid_gate_chunk_strided(const void* Recv_chunk, const void* Perm, const void* Gate,
                                               void* Out, int s, int ws,
                                               int gate_h_loc_tot, int gate_h_lo,
                                               int out_h_loc_tot, int out_h_lo,
                                               int h_cnt, int D, void* stream);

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

// v0.3 Track C2: Single-pass fused W_gate_up + SwiGLU7 + FWHT-256 -> per-256-block INT8 (0 Tmp_h_bf16 HBM traffic!)
// + GPU-side batch tile-table builder + per-256-block W_down (BM=64, BN=256 (3-stage, D_out%256==0) / BM=64, BN=128 fallback, 2 CTAs/SM, 0 spill).
// Counts_gpu [256] int32 -> E_ids_out [hi-lo] int32 (= base + lo + local_e),
// Tile_table_out [max_tiles, 3] int32 = (row_start, row_end, local_e) built for slice [s_off, s_end) with BM=bm,
// Num_tiles_out [1] int32.
void magi2_moe_build_batch_plan_gpu(const void* Counts_gpu, int base, int lo, int hi, int bm,
                                    int s_off, int s_end, void* E_ids_out,
                                    void* Tile_table_out, void* Num_tiles_out, void* stream);
// Fused Gate+Up+SwiGLU7+FWHT256 -> Out_h_i8 [M, D_exp] int8 + Out_h_scales_grp256 [M, D_exp/256] fp32.
// Tile_table built with BM=128; if Num_tiles_gpu_opt != NULL, reads actual tile count from GPU (upper bound max_tiles).
void magi2_moe_gate_up_swiglu_fwht_i8_v2(const void* X_i8, const void* X_scales,
                                         const void* W_gu_i8, const void* W_gu_sc,
                                         const void* E_ids, const void* Tile_table,
                                         int max_tiles, const void* Num_tiles_gpu_opt,
                                         void* Out_h_i8, void* Out_h_scales_grp256,
                                         int M, int D_in, int D_exp, void* stream);
// Grouped W_down (BM=64, BN=256, 3-stage; splits BM=128 tiles via sub_m=0..1) consuming per-256-block H_scales_grp256 -> BF16.
void magi2_moe_down_i8_grp256(const void* H_i8, const void* H_scales_grp256,
                              const void* W_dn_i8, const void* W_dn_sc,
                              const void* E_ids, const void* Tile_table,
                              int max_tiles, const void* Num_tiles_gpu_opt,
                              void* Out_bf16, int M, int D_out, int D_exp, void* stream);

// v0.4 Track D1: Zero-Host-Sync GPU Batch Plan + 2-CTA/SM (<=128 regs, 0 spill) Fused MoE v3 Engine:
// - magi2_moe_build_batch_plan_gpu_v2: computes abs_batch_start = sum_{e<lo} Counts_gpu[e] in 1 warp,
//   emits E_ids_out [hi-lo] (= base + lo + local_e), Tile_table_out [max_tiles, 3] (0-based slice rows, BM=bm),
//   Num_tiles_out [1], and Slice_meta_out [2] = {abs_tok_off, slice_rows} for zero-host-sync slicing.
void magi2_moe_build_batch_plan_gpu_v2(const void* Counts_gpu,
                                       int base, int lo, int hi, int bm,
                                       int slice_off, int slice_cap, int max_tiles,
                                       void* E_ids_out, void* Tile_table_out,
                                       void* Num_tiles_out, void* Slice_meta_out, void* stream);
// - magi2_moe_gate_up_swiglu_fwht_i8_v3: 2-CTA/SM BM=64, BN=256, BK=64 (72.5 KiB SMEM, <=128 regs, 0 spill)
//   Fused inline indirect gather (via Tok_idx_i32_opt + Tok_off_gpu_opt[0]) + W_gate_up + in-SMEM SwiGLU7
//   + warp-butterfly FWHT-256 -> Out_h_i8 [M, D_exp] int8 + Out_h_scales_grp256 [M, D_exp/256] fp32.
//   Tile_table built with BM=64; Tok_idx_i32_opt may be NULL (contiguous rows); Tok_off_gpu_opt may be NULL (offset 0).
void magi2_moe_gate_up_swiglu_fwht_i8_v3(const void* Head_x_i8, const void* Head_x_scales,
                                         const void* Tok_idx_i32_opt, const void* Tok_off_gpu_opt,
                                         const void* W_gu_i8, const void* W_gu_sc,
                                         const void* E_ids, const void* Tile_table,
                                         int max_tiles, const void* Num_tiles_gpu_opt,
                                         void* Out_h_i8, void* Out_h_scales_grp256,
                                         int M, int D_in, int D_exp, void* stream);
// - magi2_moe_down_scatter_i8_v3: 2-CTA/SM (<=128 regs, 0 spill) Grouped W_down (grp256) + Fused FP32 Weighted Scatter-Add!
//   mode_tile: 0 = auto (32x256 when D_out%256==0, else 64x128), 1 = force 32x256, 2 = force 64x128.
//   Tile_table built with BM=64 (32x256 splits via sub_m=0..1; 64x128 runs 1 CTA/tile).
//   When Tok_idx_i32_opt != NULL && Wts_f32_opt != NULL: atomicAdd directly into Out_ptr (fp32, row stride dst_row_stride).
//   When Tok_idx_i32_opt == NULL: writes BF16 directly into Out_ptr [M, D_out] (row stride D_out).
void magi2_moe_down_scatter_i8_v3(const void* H_i8, const void* H_scales_grp256,
                                  const void* W_dn_i8, const void* W_dn_sc,
                                  const void* E_ids, const void* Tile_table,
                                  int max_tiles, const void* Num_tiles_gpu_opt,
                                  const void* Tok_idx_i32_opt, const void* Wts_f32_opt,
                                  const void* Tok_off_gpu_opt,
                                  void* Out_ptr, int64_t dst_row_stride,
                                  int M, int D_out, int D_exp, int mode_tile, void* stream);

// v0.4.1 Track D1-v3.1: Zero-Regression Champion-Tile 2-CTA/SM (<=128 regs, 0 spill, 3-stage cp_wait<1>)
// Per-Token INT8 MoE Engine:
// - magi2_moe_gate_up_swiglu_fwht_i8_v31: BM=128, BN=128, BK=64 (80 KiB SMEM, 2 CTAs/SM, 3-stage),
//   fuses inline indirect gather (via Tok_idx_i32_opt; NULL -> contiguous rows) + W_gate_up + SwiGLU7
//   + in-SMEM sGate overwrite -> 100%-coalesced uint4 (256-byte) writeback to Tmp_h_bf16
//   + single-pass FWHT-256 -> per-token [M] Out_h_i8 + Out_h_scales. Tile_table built with BM=128.
void magi2_moe_gate_up_swiglu_fwht_i8_v31(const void* Head_x_i8, const void* Head_x_scales,
                                          const void* Tok_idx_i32_opt,
                                          const void* W_gu_i8, const void* W_gu_sc,
                                          const void* E_ids, const void* Tile_table, int num_tiles,
                                          void* Tmp_h_bf16, void* Out_h_i8, void* Out_h_scales,
                                          int M, int D_in, int D_exp, void* stream);
// - magi2_moe_down_scatter_i8_64x256_pertok: BM=64, BN=256, BK=64 (60 KiB SMEM, 2 CTAs/SM, 3-stage),
//   per-token [M] H_scales + per-channel W_dn_sc (zero grp256 facc overhead). Splits BM=128 tiles via sub_m=0..1.
//   When Tok_idx_i32_opt != NULL && Wts_f32_opt != NULL: SMEM-staged warp-per-row 128-byte coalesced
//     FP32 weighted atomicAdd directly into Out_ptr (fp32, row stride dst_row_stride).
//   When Tok_idx_i32_opt == NULL && Wts_f32_opt == NULL: coalesced BF16 [M, D_out] write into Out_ptr.
void magi2_moe_down_scatter_i8_64x256_pertok(const void* H_i8, const void* H_scales,
                                             const void* W_dn_i8, const void* W_dn_sc,
                                             const void* E_ids, const void* Tile_table, int num_tiles,
                                             const void* Tok_idx_i32_opt, const void* Wts_f32_opt,
                                             void* Out_ptr, int64_t dst_row_stride,
                                             int M, int D_out, int D_exp, void* stream);

// v0.5 Track E2: Champion 3-stage 2-CTA/SM (<=128 regs, 0 spill) MoE Gate/Up+SwiGLU7 -> INT8 staging -> FWHT-256!
// Halves Tmp_h HBM traffic (~152.6 GB saved/step at 540p) and halves _moe_hrot_scratch VRAM (192 -> 96 MiB).
// mode == 0: 2-pass BM=128, BN=128 (80 KiB SMEM, per-128-col fp16 scales Tmp_h_sc_f16 [M, D_exp/128]).
// mode == 1: 1-pass simultaneous Gate+Up BM=128, BN=64+64 (48 KiB SMEM, zero sGate BF16 truncation,
//            per-64-col fp16 scales Tmp_h_sc_f16 [M, D_exp/64]).
// mode == 2: 1-pass simultaneous Gate+Up sim64 BF16 epilogue + 2D G=8 L2-swizzle (48 KiB SMEM),
//            Tmp_h_i8 is bf16[M, D_exp], Tmp_h_sc_f16 unused (NULL allowed), FWHT-256 quantizes to i8.
// All modes emit per-token [M] Out_h_i8 [M, D_exp] + Out_h_scales [M] fp32 for champion 64x256 W_down+scatter.
void magi2_moe_gate_up_swiglu_fwht_i8_v32(const void* Head_x_i8, const void* Head_x_scales,
                                          const void* Tok_idx_i32_opt,
                                          const void* W_gu_i8, const void* W_gu_sc,
                                          const void* E_ids, const void* Tile_table, int num_tiles,
                                          void* Tmp_h_i8, void* Tmp_h_sc_f16,
                                          void* Out_h_i8, void* Out_h_scales,
                                          int M, int D_in, int D_exp, int mode, void* stream);

// v0.6 Track F3: Fused On-The-Fly W4A8->INT8 (zero-XU IEEE-754 magic +12582912.0f FADD) MoE Engine!
// Eliminates magi2_unpack_w4a8_to_i8 completely (0 W_i8 scratch, 1.78x less HBM weight read, bit-exact).
// - magi2_moe_gate_up_swiglu_fwht_w4_sim64: 1-pass simultaneous Gate+Up sim64 BF16 epilogue + 2D G=8 L2-swizzle
//   + FWHT-256 -> per-token [M] Out_h_i8 + Out_h_scales. Indexes directly into W_gu_q/sr/sc via E_ids[local_e].
//   W_gu_q: [lE, 2*D_exp, D_in/2] u8, W_gu_sr: [lE, 2*D_exp, D_in/16] e4m3, W_gu_sc: [lE, 2*D_exp] f32, W_gu_cb: [16] f32.
void magi2_moe_gate_up_swiglu_fwht_w4_sim64(const void* Head_x_i8, const void* Head_x_scales,
                                            const void* Tok_idx_i32_opt,
                                            const void* W_gu_q, const void* W_gu_sr,
                                            const void* W_gu_sc, const void* W_gu_cb,
                                            const void* E_ids, const void* Tile_table, int num_tiles,
                                            void* Tmp_h_bf16, void* Out_h_i8, void* Out_h_scales,
                                            int M, int D_in, int D_exp, void* stream);
// - magi2_moe_down_scatter_w4_64x256_pertok: BM=64, BN=256, BK=64 (60 KiB SMEM, 2 CTAs/SM, 0 spill)
//   fused on-the-fly W4A8->INT8 W_down + SMEM-staged coalesced FP32 weighted atomicAdd (or BF16 store when Tok_idx==NULL).
//   W_dn_q: [lE, D_out, D_exp/2] u8, W_dn_sr: [lE, D_out, D_exp/16] e4m3, W_dn_sc: [lE, D_out] f32, W_dn_cb: [16] f32.
void magi2_moe_down_scatter_w4_64x256_pertok(const void* H_i8, const void* H_scales,
                                             const void* W_dn_q, const void* W_dn_sr,
                                             const void* W_dn_sc, const void* W_dn_cb,
                                             const void* E_ids, const void* Tile_table, int num_tiles,
                                             const void* Tok_idx_i32_opt, const void* Wts_f32_opt,
                                             void* Out_ptr, int64_t dst_row_stride,
                                             int M, int D_out, int D_exp, void* stream);

// v0.6 Track F4: Native Zero-Spill SM80 W4A8 INT8 Dense Linear (2-CTA/SM BM=128, BN=128, BK=64, 0 spill)!
// Fuses FWHT-256 activation quantization + on-the-fly magic-FADD W4A8->INT8 weight decode (0 weight HBM round-trip)
// + 2D G=8 L2-swizzle + fused beta*Out_bf16 accumulation epilogue (eliminates Split-Out temp buffer & y.add_()).
// X_bf16: [M, K] bf16 (may be NULL when reuse_x_i8 != 0), W_q: [N, K/2] u8, W_sr: [N, K/16] e4m3,
// W_sc: [N] f32, W_cb: [16] f32, X_i8_ws: [M, K] i8, X_sc_ws: [M] f32, Out_bf16: [M, N] bf16.
// rot_size: 256 (FWHT-256 + rowwise INT8) or 0 (raw rowwise INT8); reuse_x_i8: 0=quantize X_bf16, 1=reuse X_i8_ws/X_sc_ws.
// beta: 0.0f writes Out_bf16 = X @ W.T; non-zero accumulates Out_bf16 = X @ W.T + beta * Out_bf16.
void magi2_w4a8_linear_i8_bf16(const void* X_bf16, const void* W_q, const void* W_sr,
                               const void* W_sc, const void* W_cb,
                               void* X_i8_ws, void* X_sc_ws, void* Out_bf16,
                               int M, int N, int K, int rot_size, int reuse_x_i8,
                               float beta, void* stream);

// =========================================================================
// 8. Track B2 & v0.3 Track C1/C4a: Zero-Spill SM80 SageAttention-2 (magi2_sage_attn.cu)
//    v0.2: BM=128, BN=128 (HND); v0.3 v4 dense: 2-CTA BM=64, BN=128 (Q-in-regs + magic-FADD);
//    v0.3 v4 sparse: 3-CTA BM=64, BN=64 + Fused Packed-QKV + Native Block-Sparse!
// =========================================================================
size_t magi2_sage_attn_ws_bytes(int valid, int hq, int hkv);
void magi2_sage_attn_d128(const void* Q_hnd, const void* K_hnd, const void* V_hnd,
                          const void* Sinks_f32, void* Out_shd,
                          void* Workspace, size_t ws_bytes,
                          int valid, int hq, int hkv,
                          int out_h_lo, int out_h_tot, float sm_scale, void* stream);
// v0.3 v4 workspace size (dense 2-CTA BM=64, BN=128 / sparse 3-CTA BM=64, BN=64 kernels + optional SpargeAttn block-mask tables when enable_sparse != 0).
size_t magi2_sage_attn_v4_ws_bytes(int valid, int hq, int hkv, int enable_sparse);
// v0.3 v4 HND entry: dense when sparse_top_p >= 1.0f, native block-sparse when 0 < sparse_top_p < 1.0f.
void magi2_sage_attn_v4_d128(const void* Q_hnd, const void* K_hnd, const void* V_hnd,
                             const void* Sinks_f32, void* Out_shd,
                             void* Workspace, size_t ws_bytes,
                             int valid, int hq, int hkv,
                             int out_h_lo, int out_h_tot, float sm_scale,
                             float sparse_top_p, int sparse_local_radius, int sparse_protected_tail,
                             void* stream);
// v0.3 v4 zero-copy packed-QKV entry: reads Recv_qkv [valid, q_cnt + 2*kv_cnt, 128] bf16 directly!
// When kv_shared_reuse != 0 (and kv_cnt == 0), reuses already-quantized K/V & stats in Workspace from prior chunk!
// kv_shared_reuse contract: prior chunk must have been run with kv_cnt == 1 and the same `sparse` flag.
void magi2_sage_attn_from_packed_qkv_d128(const void* Recv_qkv, const void* Sinks_f32, void* Out_shd,
                                          void* Workspace, size_t ws_bytes,
                                          int valid, int q_cnt, int kv_cnt, int kv_shared_reuse,
                                          int out_h_lo, int out_h_tot, float sm_scale,
                                          float sparse_top_p, int sparse_local_radius,
                                          int sparse_protected_tail, void* stream);
// v0.6 Track F5b: Compact packed-bitmask size in bytes for cross-step sparse block-mask reuse.
// Layout: [hq, n_qblk, n_kwords] uint32_t where n_qblk = (valid + 127) / 128, n_kwords = ((valid + 63) / 64 + 31) / 32.
size_t magi2_sage_attn_v4_mask_bytes(int valid, int hq);
// v0.6 Track F5b: Packed-QKV SageAttention v4 with optional cross-step sparse block-mask save/reuse!
// mask_mode == 0: normal compute (identical to magi2_sage_attn_from_packed_qkv_d128, ExtMaskBits ignored).
// mask_mode == 1: compute sparse block mask AND pack into ExtMaskBits (mask_bytes >= magi2_sage_attn_v4_mask_bytes(valid, q_cnt)).
// mask_mode == 2: skip Q_blk_mean & build_block_mask dot-product/top-p; unpack ExtMaskBits -> Workspace ActiveKIdx/Count.
// When sparse is false (sparse_top_p <= 0.0f or >= 1.0f), mask_mode is ignored (runs dense).
void magi2_sage_attn_from_packed_qkv_d128_v2(const void* Recv_qkv, const void* Sinks_f32, void* Out_shd,
                                             void* Workspace, size_t ws_bytes,
                                             void* ExtMaskBits, size_t mask_bytes, int mask_mode,
                                             int valid, int q_cnt, int kv_cnt, int kv_shared_reuse,
                                             int out_h_lo, int out_h_tot, float sm_scale,
                                             float sparse_top_p, int sparse_local_radius,
                                             int sparse_protected_tail, void* stream);

// =========================================================================
// 9. v0.3 Track C4b: INT8 VRAM First-Block Cache & TaylorSeer 2nd-Order Residual Kernels
// =========================================================================
void magi2_cache_quant_bf16_to_i8(const void* In_bf16, void* Out_i8, void* Scales_f32,
                                  int rows, int D, void* stream);
// Computes (sum(|Cur - dequant(Prev_i8)|), sum(|dequant(Prev_i8)|)) over rows [r0, r1) into Out_num_den_f64 [2] fp64.
void magi2_cache_rel_l1_i8(const void* Cur_bf16, const void* Prev_i8, const void* Prev_scales,
                           void* Out_num_den_f64, int r0, int r1, int D, void* stream);
// Quantizes (Res_bf16 - dequant(H2_i8)) row-wise into Out_r_i8 [rows, D] int8 + Out_r_scales [rows] fp32.
void magi2_cache_sub_to_i8(const void* Res_bf16, const void* H2_i8, const void* H2_scales,
                           void* Out_r_i8, void* Out_r_scales, int rows, int D, void* stream);
// In-place X_bf16 += w0 * R0 + w1 * R1 + w2 * R2 (R1/R2 optional when NULL).
void magi2_cache_taylor_add_i8_inplace(void* X_inout_bf16,
                                       const void* R0_i8, const void* R0_sc, float w0,
                                       const void* R1_i8_opt, const void* R1_sc_opt, float w1,
                                       const void* R2_i8_opt, const void* R2_sc_opt, float w2,
                                       int rows, int D, void* stream);

#ifdef __cplusplus
}  // extern "C"
#endif
