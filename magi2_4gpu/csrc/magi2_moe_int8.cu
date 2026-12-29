// Track B1: Zero-spill SM80 W4A8 INT8 Block-256 MoE Engine (GA100 / CMP 170HX).
// Exact PTX ISA 8.x mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 fragment geometry.
#include "sm80_common.cuh"
#include "magi2_sm80_abi.h"

using namespace magi2_sm80;

__constant__ float c_e4m3_lut_i8[256];

namespace {

// =========================================================================
// 1. W4A8 -> INT8 unpack (no sc multiply; sc is applied in GEMM epilogue)
//    Q [lE, N, K_half], SR [lE, N, N_groups], CB [16], Ids [B_act]
//    -> Out_i8 [B_act, N, K] (K = 2 * K_half)
// =========================================================================
__global__ void __launch_bounds__(256, 4) k_sm80_unpack_w4a8_to_i8(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SR,
    const float* __restrict__ CB,
    const int32_t* __restrict__ Ids,
    int8_t* __restrict__ Out_i8,
    int N, int K_half, int N_groups) {
  __shared__ float s_cb[16];
  if (threadIdx.x < 16) s_cb[threadIdx.x] = CB[threadIdx.x];
  __syncthreads();

  const int e_idx = blockIdx.y;
  const int64_t src_e = __ldg(Ids + e_idx);
  const int packs_per_row = K_half >> 2;  // 4 packed bytes -> 8 int8 values
  const int total_packs = N * packs_per_row;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total_packs) return;

  const int row = tid / packs_per_row;
  const int pk = tid - row * packs_per_row;
  const int64_t src_row = src_e * N + row;
  const int64_t dst_row = static_cast<int64_t>(e_idx) * N + row;

  const uint32_t b4 = reinterpret_cast<const uint32_t*>(Q + src_row * K_half)[pk];
  const int g_idx = pk >> 1;  // group_size = 16 -> 2 packs of 8 elems per group
  const float sr = c_e4m3_lut_i8[__ldg(SR + src_row * N_groups + g_idx)];

  uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t byte = (b4 >> (i * 8)) & 0xFFu;
    const int8_t v0 = float_to_s8_rn(s_cb[byte & 15u] * sr);
    const int8_t v1 = float_to_s8_rn(s_cb[byte >> 4] * sr);
    const uint32_t p = pack_s8x4(v0, v1, 0, 0);
    if (i < 2) w0 |= (p & 0xFFFFu) << (i * 16);
    else w1 |= (p & 0xFFFFu) << ((i - 2) * 16);
  }
  *reinterpret_cast<uint2*>(Out_i8 + dst_row * (K_half * 2) + pk * 8) = make_uint2(w0, w1);
}

// =========================================================================
// 2. FWHT-256 + exact block-256 INT8 quantization (1 warp = 1 group)
// =========================================================================
__global__ void __launch_bounds__(256, 4) k_sm80_fwht256_to_i8_blk256(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int D, int64_t in_row_stride) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int num_groups = D >> 8;
  const int total_warps = M * num_groups;
  if (warp_global >= total_warps) return;

  const int row = warp_global / num_groups;
  const int g = warp_global - row * num_groups;
  const int lane = threadIdx.x & 31;
  const int col0 = (g << 8) + (lane << 3);

  const uint4 v = *reinterpret_cast<const uint4*>(
      In_bf16 + static_cast<int64_t>(row) * in_row_stride + col0);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  float x[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[2 * j + 0] = __uint_as_float(w[j] << 16);
    x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }

  fwht256_warp_inplace(x, lane);

  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(x[k]));
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float denom = fmaxf(amax, 1e-12f);
  const float sc = denom * (1.0f / 127.0f);
  const float inv_sc = 127.0f / denom;

  const uint32_t o0 = pack_s8x4(float_to_s8_rn(x[0] * inv_sc), float_to_s8_rn(x[1] * inv_sc),
                                float_to_s8_rn(x[2] * inv_sc), float_to_s8_rn(x[3] * inv_sc));
  const uint32_t o1 = pack_s8x4(float_to_s8_rn(x[4] * inv_sc), float_to_s8_rn(x[5] * inv_sc),
                                float_to_s8_rn(x[6] * inv_sc), float_to_s8_rn(x[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * D + col0) = make_uint2(o0, o1);
  if (lane == 0) Scales_f32[static_cast<int64_t>(row) * (D >> 8) + g] = sc;
}

// =========================================================================
// 3. Gather INT8 rows + block-256 scales (uint4 vectorized)
// =========================================================================
__global__ void __launch_bounds__(256, 4) k_sm80_gather_rows_i8_blk256(
    const int8_t* __restrict__ Src_i8,
    const float* __restrict__ Src_scales,
    const int32_t* __restrict__ Idx_i32,
    int8_t* __restrict__ Dst_i8,
    float* __restrict__ Dst_scales,
    int M, int D) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (warp_global >= M) return;
  const int lane = threadIdx.x & 31;
  const int64_t src_row = static_cast<int64_t>(__ldg(Idx_i32 + warp_global));
  const int64_t dst_row = warp_global;
  const int n_sc = D >> 8;

  if (D == 512) {
    // 32 uint4 chunks/row -> 1 warp per row; lanes 0,1 copy the 2 scales.
    const uint4 v = reinterpret_cast<const uint4*>(Src_i8 + src_row * 512)[lane];
    reinterpret_cast<uint4*>(Dst_i8 + dst_row * 512)[lane] = v;
    if (lane < 2) {
      Dst_scales[dst_row * 2 + lane] = __ldg(Src_scales + src_row * 2 + lane);
    }
  } else {
    const int n_u4 = D >> 4;
    const uint4* sp = reinterpret_cast<const uint4*>(Src_i8 + src_row * D);
    uint4* dp = reinterpret_cast<uint4*>(Dst_i8 + dst_row * D);
    for (int c = lane; c < n_u4; c += 32) dp[c] = sp[c];
    for (int s = lane; s < n_sc; s += 32) {
      Dst_scales[dst_row * n_sc + s] = __ldg(Src_scales + src_row * n_sc + s);
    }
  }
}

// =========================================================================
// 4. Fused W_gate_up (INT8 TC) + SwiGLU7 + FWHT-256 + block-256 INT8 quant
//    BM=64, BN_group=256, BK=64, 80 KiB dynamic SMEM, 0 spill.
// =========================================================================
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_fwht_i8(
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scales,
    const int8_t* __restrict__ W_gu_i8,
    const float* __restrict__ W_gu_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    int8_t* __restrict__ Out_h_i8,
    float* __restrict__ Out_h_scales,
    int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sX = reinterpret_cast<int8_t*>(smem);                 // 64 * 512 = 32768 B
  int8_t* sW0 = reinterpret_cast<int8_t*>(smem + 32768);        // 128 * 64 = 8192 B
  int8_t* sW1 = reinterpret_cast<int8_t*>(smem + 40960);        // 128 * 64 = 8192 B
  uint16_t* sGate = reinterpret_cast<uint16_t*>(smem + 49152);  // 64 * 256 * 2 = 32768 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (16 rows each)
  const int warp_n = warp & 1;   // 0..1 (64 cols each in a 128-col sub-pass)

  const int num_groups = D_exp >> 8;  // 8
  const int g = blockIdx.x / num_tiles;
  const int t_lin = blockIdx.x - g * num_tiles;
  // L2 swizzle: GROUP_M = 4 consecutive tiles share the same expert's W in L2.
  const int gm = t_lin >> 2;
  const int gm_start = gm << 2;
  const int gm_len = (num_tiles - gm_start < 4) ? (num_tiles - gm_start) : 4;
  const int tile_id = gm_start + ((t_lin - gm_start + g) % gm_len);

  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int64_t src_e = __ldg(E_ids + local_e);

  // Step 0: load entire [64, 512] X_i8 tile into sX (8 cp_async16 per thread).
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int chunk = c * 256 + tid;
    const int kt_g = chunk >> 8;      // 0..7 (K-tile of 64 bytes)
    const int rem = chunk & 255;
    const int row = rem >> 2;         // 0..63
    const int c16 = rem & 3;          // 0..3
    const int swz = swizzle_c16_4(row, c16);
    const bool ok = (m0 + row) < row_end;
    cp_async16(sX + kt_g * 4096 + row * 64 + swz * 16,
               ok ? (X_i8 + static_cast<int64_t>(m0 + row) * 512 + kt_g * 64 + c16 * 16) : X_i8,
               ok);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  float facc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) facc[nt][j] = 0.0f;
  }

  // Steps 1 & 2: pass 0 = Gate [g*256..+255], pass 1 = Up [D_exp + g*256..+255]
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
    for (int n_half = 0; n_half < 2; ++n_half) {
      const int n_sub_base = n_half * 128;
      const int w_row_base = pass * D_exp + g * 256 + n_sub_base;

#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) facc[nt][j] = 0.0f;
      }

#pragma unroll
      for (int k_blk = 0; k_blk < 2; ++k_blk) {
        int32_t iacc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int j = 0; j < 4; ++j) iacc[nt][j] = 0;
        }

        // Prefetch kt=0 into sW0 before the 4-step double-buffered K loop.
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int chunk = c * 256 + tid;
          const int n_row = chunk >> 2;
          const int c16 = chunk & 3;
          const int swz = swizzle_c16_4(n_row, c16);
          cp_async16(sW0 + n_row * 64 + swz * 16,
                     W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row_base + n_row) * 512 +
                         k_blk * 256 + c16 * 16,
                     true);
        }
        cp_commit();

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const int k_off = k_blk * 256 + kt * 64;
          const int st = kt & 1;
          int8_t* sW = (st == 0) ? sW0 : sW1;
          int8_t* sW_next = (st == 0) ? sW1 : sW0;

          // Prefetch kt+1 into the other buffer (2 chunks/thread), then wait for kt.
          if (kt < 3) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int chunk = c * 256 + tid;
              const int n_row = chunk >> 2;  // 0..127
              const int c16 = chunk & 3;
              const int swz = swizzle_c16_4(n_row, c16);
              cp_async16(sW_next + n_row * 64 + swz * 16,
                         W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row_base + n_row) * 512 +
                             (k_off + 64) + c16 * 16,
                         true);
            }
            cp_commit();
            cp_wait<1>();
          } else {
            cp_wait<0>();
          }
          __syncthreads();

#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int kt_g = k_blk * 4 + kt;
            const int a_row = warp_m * 16 + (lane & 15);
            const int a_c16 = (lane >> 4) + 2 * kk;
            const int a_swz = swizzle_c16_4(a_row, a_c16);
            uint32_t a[4];
            ldsm_x4(a, sX + kt_g * 4096 + a_row * 64 + a_swz * 16);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              const int b_row = warp_n * 64 + nt * 16 + ((lane >> 4) * 8) + (lane & 7);
              const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
              const int b_swz = swizzle_c16_4(b_row, b_c16);
              uint32_t b[4];
              ldsm_x4(b, sW + b_row * 64 + b_swz * 16);
              mma_s8(iacc[2 * nt], a, b[0], b[1]);
              mma_s8(iacc[2 * nt + 1], a, b[2], b[3]);
            }
          }
          __syncthreads();
        }

        const int r0 = warp_m * 16 + groupID;
        const int r1 = r0 + 8;
        const float xs0 = (m0 + r0 < row_end) ? __ldg(X_scales + (m0 + r0) * 2 + k_blk) : 0.0f;
        const float xs1 = (m0 + r1 < row_end) ? __ldg(X_scales + (m0 + r1) * 2 + k_blk) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          facc[nt][0] = fmaf(static_cast<float>(iacc[nt][0]), xs0, facc[nt][0]);
          facc[nt][1] = fmaf(static_cast<float>(iacc[nt][1]), xs0, facc[nt][1]);
          facc[nt][2] = fmaf(static_cast<float>(iacc[nt][2]), xs1, facc[nt][2]);
          facc[nt][3] = fmaf(static_cast<float>(iacc[nt][3]), xs1, facc[nt][3]);
        }
      }

      // Epilogue: W_gu_sc scaling + Gate store / SwiGLU7 + sGate overwrite.
      const int r0 = warp_m * 16 + groupID;
      const int r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int idx = 2 * nt + t;
          const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
          const float w0 = __ldg(W_gu_sc + src_e * (2 * D_exp) + w_row_base + col_w);
          const float w1 = __ldg(W_gu_sc + src_e * (2 * D_exp) + w_row_base + col_w + 1);
          const float v0 = facc[idx][0] * w0;
          const float v1 = facc[idx][1] * w1;
          const float v2 = facc[idx][2] * w0;
          const float v3 = facc[idx][3] * w1;
          const int g_col = n_sub_base + col_w;
          const int g_off0 = r0 * 256 + g_col;
          const int g_off1 = r1 * 256 + g_col;
          if (pass == 0) {
            *reinterpret_cast<uint32_t*>(sGate + g_off0) = pack_bf16x2_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(sGate + g_off1) = pack_bf16x2_rn(v2, v3);
          } else {
            const uint32_t gb0 = *reinterpret_cast<const uint32_t*>(sGate + g_off0);
            const uint32_t gb1 = *reinterpret_cast<const uint32_t*>(sGate + g_off1);
            const float gv0 = __uint_as_float(gb0 << 16);
            const float gv1 = __uint_as_float(gb0 & 0xFFFF0000u);
            const float gv2 = __uint_as_float(gb1 << 16);
            const float gv3 = __uint_as_float(gb1 & 0xFFFF0000u);
            *reinterpret_cast<uint32_t*>(sGate + g_off0) =
                pack_bf16x2_rn(swiglu7_f32(gv0, v0), swiglu7_f32(gv1, v1));
            *reinterpret_cast<uint32_t*>(sGate + g_off1) =
                pack_bf16x2_rn(swiglu7_f32(gv2, v2), swiglu7_f32(gv3, v3));
          }
        }
      }
      __syncthreads();
    }
  }

  // Step 3: in-CTA FWHT-256 + block-256 INT8 quant (8 warps x 8 rows each).
#pragma unroll
  for (int ri = 0; ri < 8; ++ri) {
    const int r = warp + ri * 8;
    if (m0 + r < row_end) {
      const uint4 v = *reinterpret_cast<const uint4*>(sGate + r * 256 + lane * 8);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[2 * j + 0] = __uint_as_float(w[j] << 16);
        x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
      }
      fwht256_warp_inplace(x, lane);

      float amax = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(x[k]));
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const float denom = fmaxf(amax, 1e-12f);
      const float scale = denom / 127.0f;
      const float inv_sc = 127.0f / denom;

      const uint32_t o0 = pack_s8x4(float_to_s8_rn(x[0] * inv_sc), float_to_s8_rn(x[1] * inv_sc),
                                    float_to_s8_rn(x[2] * inv_sc), float_to_s8_rn(x[3] * inv_sc));
      const uint32_t o1 = pack_s8x4(float_to_s8_rn(x[4] * inv_sc), float_to_s8_rn(x[5] * inv_sc),
                                    float_to_s8_rn(x[6] * inv_sc), float_to_s8_rn(x[7] * inv_sc));
      *reinterpret_cast<uint2*>(Out_h_i8 + static_cast<int64_t>(m0 + r) * D_exp +
                                g * 256 + lane * 8) = make_uint2(o0, o1);
      if (lane == 0) {
        Out_h_scales[static_cast<int64_t>(m0 + r) * num_groups + g] = scale;
      }
    }
  }
}

// =========================================================================
// 5. Grouped W_down (INT8 TC) with block-256 H_scales + per-channel W_dn_sc
//    BM=64, BN=128, BK=64, 3-stage cp.async, 36 KiB static SMEM, 0 spill.
// =========================================================================
__global__ void __launch_bounds__(256, 2) k_sm80_moe_down_i8_blk256(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales,
    const int8_t* __restrict__ W_dn_i8,
    const float* __restrict__ W_dn_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    uint16_t* __restrict__ Out_bf16,
    int D_out, int D_exp) {
  __shared__ int8_t sA[3][64 * 64];    // 12 KiB
  __shared__ int8_t sB[3][128 * 64];   // 24 KiB

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3
  const int warp_n = warp & 1;   // 0..1

  const int t_lin = blockIdx.x % num_tiles;
  const int n_blk = blockIdx.x / num_tiles;
  const int gm = t_lin >> 2;
  const int gm_start = gm << 2;
  const int gm_len = (num_tiles - gm_start < 4) ? (num_tiles - gm_start) : 4;
  const int tile_id = gm_start + ((t_lin - gm_start + n_blk) % gm_len);

  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int64_t src_e = __ldg(E_ids + local_e);
  const int n_warp_base = n_blk * 128 + warp_n * 64;
  const int total_k_tiles = D_exp >> 6;  // 32

  // Prefetch stages 0 and 1.
#pragma unroll
  for (int kt0 = 0; kt0 < 2; ++kt0) {
    const int st = kt0;
    {
      const int row = tid >> 2;
      const int c16 = tid & 3;
      const int swz = swizzle_c16_4(row, c16);
      const bool ok = (m0 + row) < row_end;
      cp_async16(sA[st] + row * 64 + swz * 16,
                 ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + kt0 * 64 + c16 * 16) : H_i8,
                 ok);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int chunk = c * 256 + tid;
      const int n_row = chunk >> 2;
      const int c16 = chunk & 3;
      const int swz = swizzle_c16_4(n_row, c16);
      cp_async16(sB[st] + n_row * 64 + swz * 16,
                 W_dn_i8 + (static_cast<int64_t>(local_e) * D_out + n_blk * 128 + n_row) * D_exp +
                     kt0 * 64 + c16 * 16,
                 true);
    }
    cp_commit();
  }

  float facc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) facc[nt][j] = 0.0f;
  }

  const int r0 = warp_m * 16 + groupID;
  const int r1 = r0 + 8;

#pragma unroll
  for (int g = 0; g < 8; ++g) {
    int32_t iacc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) iacc[nt][j] = 0;
    }

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int k_tile = g * 4 + kt;
      const int st = k_tile % 3;
      const int pf = k_tile + 2;
      if (pf < total_k_tiles) {
        const int pst = pf % 3;
        {
          const int row = tid >> 2;
          const int c16 = tid & 3;
          const int swz = swizzle_c16_4(row, c16);
          const bool ok = (m0 + row) < row_end;
          cp_async16(sA[pst] + row * 64 + swz * 16,
                     ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + pf * 64 + c16 * 16) : H_i8,
                     ok);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int chunk = c * 256 + tid;
          const int n_row = chunk >> 2;
          const int c16 = chunk & 3;
          const int swz = swizzle_c16_4(n_row, c16);
          cp_async16(sB[pst] + n_row * 64 + swz * 16,
                     W_dn_i8 + (static_cast<int64_t>(local_e) * D_out + n_blk * 128 + n_row) * D_exp +
                         pf * 64 + c16 * 16,
                     true);
        }
        cp_commit();
        cp_wait<2>();
      } else if (k_tile + 1 < total_k_tiles) {
        cp_wait<1>();
      } else {
        cp_wait<0>();
      }
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int a_row = warp_m * 16 + (lane & 15);
        const int a_c16 = (lane >> 4) + 2 * kk;
        const int a_swz = swizzle_c16_4(a_row, a_c16);
        uint32_t a[4];
        ldsm_x4(a, sA[st] + a_row * 64 + a_swz * 16);

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int b_row = warp_n * 64 + nt * 16 + ((lane >> 4) * 8) + (lane & 7);
          const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
          const int b_swz = swizzle_c16_4(b_row, b_c16);
          uint32_t b[4];
          ldsm_x4(b, sB[st] + b_row * 64 + b_swz * 16);
          mma_s8(iacc[2 * nt], a, b[0], b[1]);
          mma_s8(iacc[2 * nt + 1], a, b[2], b[3]);
        }
      }
      __syncthreads();
    }

    const float hs0 = (m0 + r0 < row_end) ? __ldg(H_scales + (m0 + r0) * 8 + g) : 0.0f;
    const float hs1 = (m0 + r1 < row_end) ? __ldg(H_scales + (m0 + r1) * 8 + g) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      facc[nt][0] = fmaf(static_cast<float>(iacc[nt][0]), hs0, facc[nt][0]);
      facc[nt][1] = fmaf(static_cast<float>(iacc[nt][1]), hs0, facc[nt][1]);
      facc[nt][2] = fmaf(static_cast<float>(iacc[nt][2]), hs1, facc[nt][2]);
      facc[nt][3] = fmaf(static_cast<float>(iacc[nt][3]), hs1, facc[nt][3]);
    }
  }

  // Epilogue: per-channel W_dn_sc -> BF16 store.
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int idx = 2 * nt + t;
      const int col = n_warp_base + nt * 16 + t * 8 + 2 * tid_in_group;
      const float w0 = __ldg(W_dn_sc + src_e * D_out + col);
      const float w1 = __ldg(W_dn_sc + src_e * D_out + col + 1);
      const uint32_t p0 = pack_bf16x2_rn(facc[idx][0] * w0, facc[idx][1] * w1);
      const uint32_t p1 = pack_bf16x2_rn(facc[idx][2] * w0, facc[idx][3] * w1);
      if (m0 + r0 < row_end) {
        *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r0) * D_out + col) = p0;
      }
      if (m0 + r1 < row_end) {
        *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r1) * D_out + col) = p1;
      }
    }
  }
}

}  // namespace

extern "C" {

void magi2_moe_int8_init_lut(int device_id) {
  CK_CUDA(cudaSetDevice(device_id));
  float h_lut[256];
  fill_e4m3_lut_host(h_lut);
  CK_CUDA(cudaMemcpyToSymbol(c_e4m3_lut_i8, h_lut, sizeof(h_lut)));
}

void magi2_unpack_w4a8_to_i8(const void* Q, const void* SR, const void* CB,
                             const void* Ids, void* Out_i8,
                             int B_act, int N, int K_half, int N_groups, void* stream) {
  if (B_act <= 0) return;
  const int packs = N * (K_half >> 2);
  dim3 grid((packs + 255) / 256, B_act);
  k_sm80_unpack_w4a8_to_i8<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(Q), static_cast<const uint8_t*>(SR),
      static_cast<const float*>(CB), static_cast<const int32_t*>(Ids),
      static_cast<int8_t*>(Out_i8), N, K_half, N_groups);
}

void magi2_fwht256_to_i8_blk256(const void* In_bf16, void* Out_i8, void* Scales_f32,
                                int M, int D, int64_t in_row_stride, void* stream) {
  if (M <= 0) return;
  const int total_warps = M * (D >> 8);
  const int grid = (total_warps + 7) / 8;
  k_sm80_fwht256_to_i8_blk256<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(In_bf16), static_cast<int8_t*>(Out_i8),
      static_cast<float*>(Scales_f32), M, D, in_row_stride);
}

void magi2_gather_rows_i8_blk256(const void* Src_i8, const void* Src_scales, const void* Idx_i32,
                                 void* Dst_i8, void* Dst_scales, int M, int D, void* stream) {
  if (M <= 0) return;
  const int grid = (M + 7) / 8;
  k_sm80_gather_rows_i8_blk256<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(Src_i8), static_cast<const float*>(Src_scales),
      static_cast<const int32_t*>(Idx_i32), static_cast<int8_t*>(Dst_i8),
      static_cast<float*>(Dst_scales), M, D);
}

void magi2_moe_gate_up_swiglu_fwht_i8(const void* X_i8, const void* X_scales,
                                      const void* W_gu_i8, const void* W_gu_sc,
                                      const void* E_ids, const void* Tile_table, int num_tiles,
                                      void* Out_h_i8, void* Out_h_scales,
                                      int M, int D_in, int D_exp, void* stream) {
  (void)M;
  (void)D_in;
  if (num_tiles <= 0) return;
  static uint32_t attr_set_mask = 0u;
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 32 && !(attr_set_mask & (1u << dev))) {
    CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_fwht_i8,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 81920));
    attr_set_mask |= (1u << dev);
  }
  const int num_groups = D_exp >> 8;
  const dim3 grid(num_tiles * num_groups);
  k_sm80_moe_gate_up_swiglu_fwht_i8<<<grid, 256, 81920, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(X_i8), static_cast<const float*>(X_scales),
      static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
      static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
      static_cast<int8_t*>(Out_h_i8), static_cast<float*>(Out_h_scales), D_exp);
}

void magi2_moe_down_i8_blk256(const void* H_i8, const void* H_scales,
                              const void* W_dn_i8, const void* W_dn_sc,
                              const void* E_ids, const void* Tile_table, int num_tiles,
                              void* Out_bf16, int M, int D_out, int D_exp, void* stream) {
  (void)M;
  if (num_tiles <= 0) return;
  const int num_nblk = D_out >> 7;
  const dim3 grid(num_tiles * num_nblk);
  k_sm80_moe_down_i8_blk256<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales),
      static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
      static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
      static_cast<uint16_t*>(Out_bf16), D_out, D_exp);
}

}  // extern "C"
