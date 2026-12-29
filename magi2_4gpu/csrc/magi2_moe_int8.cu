// Track B1 v2: Zero-Spill SM80 High-Throughput W4A8 INT8 MoE Engine
//
// Architecture (GA100 / CMP 170HX, sm_80, 164 KiB SMEM, 65536 regs/SM):
//   - Per-token INT8 activation quantization after FWHT-256 eliminates FP32 facc
//     registers (-32 regs/thread), unlocking BM=128, BN=128, BK=64 with 4x2 warps
//     (32x64 per warp = 16 mma_s8 per 6 ldsm_x4 = 2.67x MMA/ldsm density!).
//   - True 3-stage cp.async ring buffer with ONLY ONE __syncthreads() per K-tile
//     and 2 full K-tiles always in flight.
//   - k_sm80_moe_gate_up_swiglu_i8: 80 KiB dynamic SMEM (sA[3] + sB[3] + sGate)
//     -> 2 CTAs/SM = 16 warps/SM, <=128 regs, 0 bytes spill; fuses Gate + Up +
//     clamped SwiGLU7 -> Tmp_h_bf16, followed by single-pass FWHT-256 + per-token
//     INT8 quant (k_sm80_fwht256_to_i8_pertok).
//   - k_sm80_moe_down_i8_64x256: 60 KiB dynamic SMEM (sA[3] + sB[3]) -> 2 CTAs/SM,
//     <=128 regs, 0 bytes spill; halves H_i8 HBM reads; continuous 32-step K-loop (K=2048).

#include "sm80_common.cuh"
#include "magi2_sm80_abi.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

using namespace magi2_sm80;

namespace {

__constant__ float c_e4m3_lut_i8[256];

// =========================================================================
// 1. W4A8 -> INT8 weight unpack (1 thread = 1 full 16-elem group: uint2 -> uint4!)
// =========================================================================
__global__ void __launch_bounds__(256) k_sm80_unpack_w4a8_to_i8(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SR,
    const float* __restrict__ CB,
    const int32_t* __restrict__ Ids,
    int8_t* __restrict__ Out_i8,
    int N, int K_half, int N_groups) {
  __shared__ float s_cb[16];
  if (threadIdx.x < 16) s_cb[threadIdx.x] = CB[threadIdx.x];
  __syncthreads();

  const int b = blockIdx.y;
  const int g_idx = blockIdx.x * 256 + threadIdx.x;
  const int total_groups = N * N_groups;  // 16 elements = 8 packed bytes = 1 group!
  if (g_idx >= total_groups) return;

  const int row = g_idx / N_groups;
  const int grp = g_idx - row * N_groups;
  const int64_t src_e = __ldg(Ids + b);

  const uint2 q8 = *reinterpret_cast<const uint2*>(
      Q + ((src_e * N + row) * K_half) + (grp << 3));
  const float sr = c_e4m3_lut_i8[__ldg(SR + (src_e * N + row) * N_groups + grp)];

  auto unpack4 = [&](uint32_t word) -> uint2 {
    const uint32_t b0 = word & 0xFFu;
    const uint32_t b1 = (word >> 8) & 0xFFu;
    const uint32_t b2 = (word >> 16) & 0xFFu;
    const uint32_t b3 = (word >> 24) & 0xFFu;
    const uint32_t lo = pack_s8x4(
        float_to_s8_rn(s_cb[b0 & 0xFu] * sr), float_to_s8_rn(s_cb[(b0 >> 4) & 0xFu] * sr),
        float_to_s8_rn(s_cb[b1 & 0xFu] * sr), float_to_s8_rn(s_cb[(b1 >> 4) & 0xFu] * sr));
    const uint32_t hi = pack_s8x4(
        float_to_s8_rn(s_cb[b2 & 0xFu] * sr), float_to_s8_rn(s_cb[(b2 >> 4) & 0xFu] * sr),
        float_to_s8_rn(s_cb[b3 & 0xFu] * sr), float_to_s8_rn(s_cb[(b3 >> 4) & 0xFu] * sr));
    return make_uint2(lo, hi);
  };
  const uint2 p0 = unpack4(q8.x);
  const uint2 p1 = unpack4(q8.y);
  *reinterpret_cast<uint4*>(Out_i8 + ((static_cast<int64_t>(b) * N + row) * (K_half << 1)) +
                            (grp << 4)) = make_uint4(p0.x, p0.y, p1.x, p1.y);
}

// =========================================================================
// 2. Fused FWHT-256 + Per-Token INT8 Quantization
//    - D=512:  4 rows/CTA (2 warps/row, 256 threads)
//    - D=2048: 1 row/CTA  (8 warps/row, 256 threads)
//    - Any other D%256==0: 1 row/CTA looping over groups of 2048
// =========================================================================
__global__ void __launch_bounds__(256) k_sm80_fwht256_to_i8_d512(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int64_t in_row_stride) {
  __shared__ float s_max[8];
  const int warp = threadIdx.x >> 5;   // 0..7 (4 rows x 2 warps)
  const int lane = threadIdx.x & 31;
  const int row_local = warp >> 1;     // 0..3
  const int half_id = warp & 1;        // 0..1
  const int row = blockIdx.x * 4 + row_local;

  float x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float wmax = 0.0f;
  if (row < M) {
    const uint4 v = *reinterpret_cast<const uint4*>(
        In_bf16 + static_cast<int64_t>(row) * in_row_stride + half_id * 256 + lane * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[2 * j + 0] = __uint_as_float(w[j] << 16);
      x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
    }
    fwht256_warp_inplace(x, lane);
#pragma unroll
    for (int k = 0; k < 8; ++k) wmax = fmaxf(wmax, fabsf(x[k]));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
  }
  if (lane == 0) s_max[warp] = wmax;
  __syncthreads();

  if (row >= M) return;
  const float rmax = fmaxf(s_max[row_local * 2], s_max[row_local * 2 + 1]);
  const float denom = fmaxf(rmax, 1e-12f);
  const float inv_sc = 127.0f / denom;

  const uint32_t o0 = pack_s8x4(float_to_s8_rn(x[0] * inv_sc), float_to_s8_rn(x[1] * inv_sc),
                                float_to_s8_rn(x[2] * inv_sc), float_to_s8_rn(x[3] * inv_sc));
  const uint32_t o1 = pack_s8x4(float_to_s8_rn(x[4] * inv_sc), float_to_s8_rn(x[5] * inv_sc),
                                float_to_s8_rn(x[6] * inv_sc), float_to_s8_rn(x[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 512 + half_id * 256 + lane * 8) =
      make_uint2(o0, o1);
  if (half_id == 0 && lane == 0) {
    Scales_f32[row] = denom / 127.0f;
  }
}

__global__ void __launch_bounds__(256) k_sm80_fwht256_to_i8_d2048(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int64_t in_row_stride) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int warp = threadIdx.x >> 5;   // 0..7 (8 blocks of 256 = 2048)
  const int lane = threadIdx.x & 31;

  const uint4 v = *reinterpret_cast<const uint4*>(
      In_bf16 + static_cast<int64_t>(row) * in_row_stride + warp * 256 + lane * 8);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  float x[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[2 * j + 0] = __uint_as_float(w[j] << 16);
    x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
  fwht256_warp_inplace(x, lane);

  float wmax = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) wmax = fmaxf(wmax, fabsf(x[k]));
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
  }
  if (lane == 0) s_max[warp] = wmax;
  __syncthreads();

  float rmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) rmax = fmaxf(rmax, s_max[i]);
  const float denom = fmaxf(rmax, 1e-12f);
  const float inv_sc = 127.0f / denom;

  const uint32_t o0 = pack_s8x4(float_to_s8_rn(x[0] * inv_sc), float_to_s8_rn(x[1] * inv_sc),
                                float_to_s8_rn(x[2] * inv_sc), float_to_s8_rn(x[3] * inv_sc));
  const uint32_t o1 = pack_s8x4(float_to_s8_rn(x[4] * inv_sc), float_to_s8_rn(x[5] * inv_sc),
                                float_to_s8_rn(x[6] * inv_sc), float_to_s8_rn(x[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 2048 + warp * 256 + lane * 8) =
      make_uint2(o0, o1);
  if (threadIdx.x == 0) {
    Scales_f32[row] = denom / 127.0f;
  }
}

__global__ void __launch_bounds__(256) k_sm80_fwht256_to_i8_generic(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int D, int64_t in_row_stride) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_grp = D >> 8;

  // Pass 1: find row max after FWHT-256
  float wmax = 0.0f;
  for (int g = warp; g < n_grp; g += 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(
        In_bf16 + static_cast<int64_t>(row) * in_row_stride + g * 256 + lane * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[2 * j + 0] = __uint_as_float(w[j] << 16);
      x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
    }
    fwht256_warp_inplace(x, lane);
#pragma unroll
    for (int k = 0; k < 8; ++k) wmax = fmaxf(wmax, fabsf(x[k]));
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
  }
  if (lane == 0) s_max[warp] = wmax;
  __syncthreads();
  float rmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) rmax = fmaxf(rmax, s_max[i]);
  const float denom = fmaxf(rmax, 1e-12f);
  const float inv_sc = 127.0f / denom;

  // Pass 2: quantize and store
  for (int g = warp; g < n_grp; g += 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(
        In_bf16 + static_cast<int64_t>(row) * in_row_stride + g * 256 + lane * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[2 * j + 0] = __uint_as_float(w[j] << 16);
      x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
    }
    fwht256_warp_inplace(x, lane);
    const uint32_t o0 = pack_s8x4(float_to_s8_rn(x[0] * inv_sc), float_to_s8_rn(x[1] * inv_sc),
                                  float_to_s8_rn(x[2] * inv_sc), float_to_s8_rn(x[3] * inv_sc));
    const uint32_t o1 = pack_s8x4(float_to_s8_rn(x[4] * inv_sc), float_to_s8_rn(x[5] * inv_sc),
                                  float_to_s8_rn(x[6] * inv_sc), float_to_s8_rn(x[7] * inv_sc));
    *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * D + g * 256 + lane * 8) =
        make_uint2(o0, o1);
  }
  if (threadIdx.x == 0) Scales_f32[row] = denom / 127.0f;
}

// =========================================================================
// 3. Coalesced INT8 + per-token scale row gather (int32 indices, uint4 vectorized)
// =========================================================================
__global__ void __launch_bounds__(256) k_sm80_gather_rows_i8_pertok(
    const int8_t* __restrict__ Src_i8,
    const float* __restrict__ Src_scales,
    const int32_t* __restrict__ Idx_i32,
    int8_t* __restrict__ Dst_i8,
    float* __restrict__ Dst_scales,
    int M, int D) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= M) return;

  const int64_t src_r = __ldg(Idx_i32 + row);
  const int d_u4 = D >> 4;  // 16 bytes per uint4
  const uint4* s = reinterpret_cast<const uint4*>(Src_i8 + src_r * D);
  uint4* d = reinterpret_cast<uint4*>(Dst_i8 + static_cast<int64_t>(row) * D);
  for (int i = lane; i < d_u4; i += 32) {
    d[i] = __ldg(s + i);
  }
  if (lane == 0) {
    Dst_scales[row] = __ldg(Src_scales + src_r);
  }
}

// =========================================================================
// 4. Fused W_gate_up (INT8 TC m16n8k32) + SwiGLU7 -> Tmp_h_bf16
//    BM=128, BN=128, BK=64, 4x2 warps (32x64/warp), 3-stage 1-sync cp.async
//    80 KiB dynamic SMEM (2 CTAs/SM = 16 warps/SM), <=128 regs, 0 spill.
// =========================================================================
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_i8(
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scales,
    const int8_t* __restrict__ W_gu_i8,
    const float* __restrict__ W_gu_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    uint16_t* __restrict__ Out_h_bf16,
    int D_in, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);                   // 3 * 8192 = 24576 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 24576);           // 3 * 8192 = 24576 B
  uint16_t* sGate = reinterpret_cast<uint16_t*>(smem + 49152);    // 128 * 128 * 2 = 32768 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (32 rows = 2 M-tiles each)
  const int warp_n = warp & 1;   // 0..1 (64 cols = 8 N-tiles each)

  const int n_blk = blockIdx.x / num_tiles;
  const int t_lin = blockIdx.x - n_blk * num_tiles;
  // L2 swizzle: group 4 consecutive M-tiles so expert W stays hot in L2.
  const int gm = t_lin >> 2;
  const int gm_start = gm << 2;
  const int gm_len = (num_tiles - gm_start < 4) ? (num_tiles - gm_start) : 4;
  const int tile_id = gm_start + ((t_lin - gm_start + n_blk) % gm_len);

  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard (8 for D_in=512)

  // pass=0: Gate [n_blk*128..+127] -> sGate; pass=1: Up [D_exp + n_blk*128..+127] -> SwiGLU7 -> Out_h_bf16
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int w_row_base = pass * D_exp + n_blk * 128;

    int32_t acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
      }
    }

    // Preload K-tiles 0 and 1 into stages 0 and 1 (host enforces D_in >= 128 -> total_k_tiles >= 2)
#pragma unroll
    for (int kt0 = 0; kt0 < 2; ++kt0) {
      int8_t* sa = sA + kt0 * 8192;
      int8_t* sb = sB + kt0 * 8192;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = (c * 256 + tid) >> 2;
        const int c16 = tid & 3;
        const int swz = swizzle_c16_4(row, c16);
        const bool ok = (m0 + row) < row_end;
        cp_async16(sa + row * 64 + swz * 16,
                   ok ? (X_i8 + static_cast<int64_t>(m0 + row) * D_in + kt0 * 64 + c16 * 16) : X_i8,
                   ok);
        cp_async16(sb + row * 64 + swz * 16,
                   W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row_base + row) * D_in +
                       kt0 * 64 + c16 * 16,
                   true);
      }
      cp_commit();
    }

    int st = 0;
    int pst = 2;
#pragma unroll 1
    for (int kt = 0; kt < total_k_tiles; ++kt) {
      if (kt + 1 < total_k_tiles) {
        cp_wait<1>();
      } else {
        cp_wait<0>();
      }
      __syncthreads();  // SINGLE sync per K-tile!

      const int pf = kt + 2;
      if (pf < total_k_tiles) {
        int8_t* sa_p = sA + pst * 8192;
        int8_t* sb_p = sB + pst * 8192;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int row = (c * 256 + tid) >> 2;
          const int c16 = tid & 3;
          const int swz = swizzle_c16_4(row, c16);
          const bool ok = (m0 + row) < row_end;
          cp_async16(sa_p + row * 64 + swz * 16,
                     ok ? (X_i8 + static_cast<int64_t>(m0 + row) * D_in + pf * 64 + c16 * 16) : X_i8,
                     ok);
          cp_async16(sb_p + row * 64 + swz * 16,
                     W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row_base + row) * D_in +
                         pf * 64 + c16 * 16,
                     true);
        }
        cp_commit();
      }

      const int8_t* sa_cur = sA + st * 8192;
      const int8_t* sb_cur = sB + st * 8192;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t a0[4], a1[4], b_cur[4], b_nxt[4];
        const int a_row0 = warp_m * 32 + (lane & 15);
        const int a_row1 = a_row0 + 16;
        const int a_c16 = (lane >> 4) + 2 * kk;
        const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
        const int b_row_base = warp_n * 64 + ((lane >> 4) * 8) + (lane & 7);
        ldsm_x4(a0, sa_cur + a_row0 * 64 + swizzle_c16_4(a_row0, a_c16) * 16);
        ldsm_x4(a1, sa_cur + a_row1 * 64 + swizzle_c16_4(a_row1, a_c16) * 16);
        ldsm_x4(b_cur, sb_cur + b_row_base * 64 + swizzle_c16_4(b_row_base, b_c16) * 16);

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if (nt < 3) {
            const int brn = b_row_base + (nt + 1) * 16;
            ldsm_x4(b_nxt, sb_cur + brn * 64 + swizzle_c16_4(brn, b_c16) * 16);
          }
          mma_s8(acc[0][2 * nt], a0, b_cur[0], b_cur[1]);
          mma_s8(acc[0][2 * nt + 1], a0, b_cur[2], b_cur[3]);
          mma_s8(acc[1][2 * nt], a1, b_cur[0], b_cur[1]);
          mma_s8(acc[1][2 * nt + 1], a1, b_cur[2], b_cur[3]);
          if (nt < 3) {
            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
          }
        }
      }

      st = (st == 2) ? 0 : (st + 1);
      pst = (pst == 2) ? 0 : (pst + 1);
    }

    // Epilogue for this pass (mt MUST be unrolled so acc[2][8][4] stays in registers, 0 stack!)
    const int64_t src_e = __ldg(E_ids + local_e);
    const float* wsc_ptr = W_gu_sc + src_e * (2 * D_exp) + w_row_base;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = warp_m * 32 + mt * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0_ok = (m0 + r0) < row_end;
      const bool v1_ok = (m0 + r1) < row_end;
      const float xs0 = v0_ok ? __ldg(X_scales + m0 + r0) : 0.0f;
      const float xs1 = v1_ok ? __ldg(X_scales + m0 + r1) : 0.0f;

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int idx = 2 * nt + t;
          const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
          const float w0 = __ldg(wsc_ptr + col_w);
          const float w1 = __ldg(wsc_ptr + col_w + 1);
          const float f0 = static_cast<float>(acc[mt][idx][0]) * xs0 * w0;
          const float f1 = static_cast<float>(acc[mt][idx][1]) * xs0 * w1;
          const float f2 = static_cast<float>(acc[mt][idx][2]) * xs1 * w0;
          const float f3 = static_cast<float>(acc[mt][idx][3]) * xs1 * w1;
          const int g_off0 = r0 * 128 + col_w;
          const int g_off1 = r1 * 128 + col_w;
          if (pass == 0) {
            *reinterpret_cast<uint32_t*>(sGate + g_off0) = pack_bf16x2_rn(f0, f1);
            *reinterpret_cast<uint32_t*>(sGate + g_off1) = pack_bf16x2_rn(f2, f3);
          } else {
            const uint32_t gb0 = *reinterpret_cast<const uint32_t*>(sGate + g_off0);
            const uint32_t gb1 = *reinterpret_cast<const uint32_t*>(sGate + g_off1);
            const float gv0 = __uint_as_float(gb0 << 16);
            const float gv1 = __uint_as_float(gb0 & 0xFFFF0000u);
            const float gv2 = __uint_as_float(gb1 << 16);
            const float gv3 = __uint_as_float(gb1 & 0xFFFF0000u);
            const uint32_t out0 = pack_bf16x2_rn(swiglu7_f32(gv0, f0), swiglu7_f32(gv1, f1));
            const uint32_t out1 = pack_bf16x2_rn(swiglu7_f32(gv2, f2), swiglu7_f32(gv3, f3));
            const int g_col = n_blk * 128 + col_w;
            if (v0_ok) {
              *reinterpret_cast<uint32_t*>(Out_h_bf16 + static_cast<int64_t>(m0 + r0) * D_exp + g_col) = out0;
            }
            if (v1_ok) {
              *reinterpret_cast<uint32_t*>(Out_h_bf16 + static_cast<int64_t>(m0 + r1) * D_exp + g_col) = out1;
            }
          }
        }
      }
    }
    if (pass == 0) __syncthreads();  // Ensure all warps finish sA/sB + sGate before pass 1 overwrites sA/sB
  }
}

// =========================================================================
// 5. Grouped W_down (INT8 TC m16n8k32) -> BF16
//    BM=64, BN=256, BK=64, 2x4 warps (32x64/warp), 3-stage 1-sync cp.async
//    60 KiB dynamic SMEM (2 CTAs/SM = 16 warps/SM), <=128 regs, 0 spill.
//    Cuts H_i8 HBM traffic by 2x (only 2 N-blocks for D_out=512 while W_dn
//    33.5 MB fits 100% in GA100's 40 MB L2 cache!). Splits BM=128 tiles
//    on the fly via sub_m = 0..1 (zero tile-table changes!).
// =========================================================================
__global__ void __launch_bounds__(256, 2) k_sm80_moe_down_i8_64x256(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales,
    const int8_t* __restrict__ W_dn_i8,
    const float* __restrict__ W_dn_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    uint16_t* __restrict__ Out_bf16,
    int D_out, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);            // 3 * 64 * 64 = 12288 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 12288);    // 3 * 256 * 64 = 49152 B
  // Total dynamic SMEM = 61440 B (60 KiB -> 2 CTAs/SM = 120 KiB <= 164 KiB!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 2;  // 0..1 (32 rows = 2 M-tiles each -> BM=64)
  const int warp_n = warp & 3;   // 0..3 (64 cols = 8 N-tiles each -> BN=256)

  const int num_sub = num_tiles << 1;
  const int n_blk = blockIdx.x / num_sub;
  const int sub_lin = blockIdx.x - n_blk * num_sub;
  const int tile_id = sub_lin >> 1;
  const int sub_m = sub_lin & 1;

  const int m0_tile = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int m0 = m0_tile + sub_m * 64;
  if (m0 >= row_end) return;

  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int n_blk_base = n_blk * 256;
  const int total_k_tiles = D_exp >> 6;  // >= 2 guaranteed by host guard (32 for D_exp=2048)

  int32_t acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
    }
  }

  // Preload K-tiles 0 and 1 (sA: 1 chunk/thread; sB: 4 chunks/thread; host enforces D_exp >= 128)
#pragma unroll
  for (int kt0 = 0; kt0 < 2; ++kt0) {
    int8_t* sa = sA + kt0 * 4096;
    int8_t* sb = sB + kt0 * 16384;
    {
      const int row = tid >> 2;  // 0..63
      const int c16 = tid & 3;
      const bool ok = (m0 + row) < row_end;
      cp_async16(sa + row * 64 + swizzle_c16_4(row, c16) * 16,
                 ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + kt0 * 64 + c16 * 16) : H_i8,
                 ok);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int row = (c * 256 + tid) >> 2;  // 0..255
      const int c16 = tid & 3;
      cp_async16(sb + row * 64 + swizzle_c16_4(row, c16) * 16,
                 W_dn_i8 + (static_cast<int64_t>(local_e) * D_out + n_blk_base + row) * D_exp +
                     kt0 * 64 + c16 * 16,
                 true);
    }
    cp_commit();
  }

  int st = 0;
  int pst = 2;
#pragma unroll 1
  for (int kt = 0; kt < total_k_tiles; ++kt) {
    if (kt + 1 < total_k_tiles) {
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();  // SINGLE sync per K-tile!

    const int pf = kt + 2;
    if (pf < total_k_tiles) {
      int8_t* sa_p = sA + pst * 4096;
      int8_t* sb_p = sB + pst * 16384;
      {
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const bool ok = (m0 + row) < row_end;
        cp_async16(sa_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                   ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + pf * 64 + c16 * 16) : H_i8,
                   ok);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int row = (c * 256 + tid) >> 2;
        const int c16 = tid & 3;
        cp_async16(sb_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                   W_dn_i8 + (static_cast<int64_t>(local_e) * D_out + n_blk_base + row) * D_exp +
                       pf * 64 + c16 * 16,
                   true);
      }
      cp_commit();
    }

    const int8_t* sa_cur = sA + st * 4096;
    const int8_t* sb_cur = sB + st * 16384;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t a0[4], a1[4], b_cur[4], b_nxt[4];
      const int a_row0 = warp_m * 32 + (lane & 15);
      const int a_row1 = a_row0 + 16;
      const int a_c16 = (lane >> 4) + 2 * kk;
      const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
      const int b_row_base = warp_n * 64 + ((lane >> 4) * 8) + (lane & 7);
      ldsm_x4(a0, sa_cur + a_row0 * 64 + swizzle_c16_4(a_row0, a_c16) * 16);
      ldsm_x4(a1, sa_cur + a_row1 * 64 + swizzle_c16_4(a_row1, a_c16) * 16);
      ldsm_x4(b_cur, sb_cur + b_row_base * 64 + swizzle_c16_4(b_row_base, b_c16) * 16);

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (nt < 3) {
          const int brn = b_row_base + (nt + 1) * 16;
          ldsm_x4(b_nxt, sb_cur + brn * 64 + swizzle_c16_4(brn, b_c16) * 16);
        }
        mma_s8(acc[0][2 * nt], a0, b_cur[0], b_cur[1]);
        mma_s8(acc[0][2 * nt + 1], a0, b_cur[2], b_cur[3]);
        mma_s8(acc[1][2 * nt], a1, b_cur[0], b_cur[1]);
        mma_s8(acc[1][2 * nt + 1], a1, b_cur[2], b_cur[3]);
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue: single per-token H_scale * per-channel W_dn_sc -> BF16 store (mt MUST be unrolled!).
  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_ptr = W_dn_sc + src_e * D_out + n_blk_base;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = warp_m * 32 + mt * 16 + groupID;
    const int r1 = r0 + 8;
    const bool v0_ok = (m0 + r0) < row_end;
    const bool v1_ok = (m0 + r1) < row_end;
    const float hs0 = v0_ok ? __ldg(H_scales + m0 + r0) : 0.0f;
    const float hs1 = v1_ok ? __ldg(H_scales + m0 + r1) : 0.0f;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int idx = 2 * nt + t;
        const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
        const float w0 = __ldg(wsc_ptr + col_w);
        const float w1 = __ldg(wsc_ptr + col_w + 1);
        const int col = n_blk_base + col_w;
        if (v0_ok) {
          *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r0) * D_out + col) =
              pack_bf16x2_rn(static_cast<float>(acc[mt][idx][0]) * hs0 * w0,
                             static_cast<float>(acc[mt][idx][1]) * hs0 * w1);
        }
        if (v1_ok) {
          *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r1) * D_out + col) =
              pack_bf16x2_rn(static_cast<float>(acc[mt][idx][2]) * hs1 * w0,
                             static_cast<float>(acc[mt][idx][3]) * hs1 * w1);
        }
      }
    }
  }
}

static inline void launch_fwht256_to_i8_pertok(
    const uint16_t* in_bf16, int8_t* out_i8, float* scales_f32,
    int M, int D, int64_t in_row_stride, cudaStream_t st) {
  if (M <= 0) return;
  if (D == 512) {
    k_sm80_fwht256_to_i8_d512<<<(M + 3) / 4, 256, 0, st>>>(in_bf16, out_i8, scales_f32, M, in_row_stride);
  } else if (D == 2048) {
    k_sm80_fwht256_to_i8_d2048<<<M, 256, 0, st>>>(in_bf16, out_i8, scales_f32, M, in_row_stride);
  } else {
    k_sm80_fwht256_to_i8_generic<<<M, 256, 0, st>>>(in_bf16, out_i8, scales_f32, M, D, in_row_stride);
  }
}

}  // namespace

extern "C" {

void magi2_moe_int8_init_lut(int device_id) {
  int prev_dev = -1;
  CK_CUDA(cudaGetDevice(&prev_dev));
  CK_CUDA(cudaSetDevice(device_id));
  float h_lut[256];
  fill_e4m3_lut_host(h_lut);
  CK_CUDA(cudaMemcpyToSymbol(c_e4m3_lut_i8, h_lut, sizeof(h_lut)));
  if (prev_dev >= 0 && prev_dev != device_id) CK_CUDA(cudaSetDevice(prev_dev));
}

void magi2_unpack_w4a8_to_i8(const void* Q, const void* SR, const void* CB,
                             const void* Ids, void* Out_i8,
                             int B_act, int N, int K_half, int N_groups, void* stream) {
  if (B_act <= 0 || N <= 0 || N_groups <= 0) return;
  if (K_half != N_groups * 8) {
    fprintf(stderr, "[magi2_moe_int8] bad unpack dims: K_half=%d != N_groups*8=%d\n",
            K_half, N_groups * 8);
    std::abort();
  }
  const int total_groups = N * N_groups;
  dim3 grid((total_groups + 255) / 256, B_act);
  k_sm80_unpack_w4a8_to_i8<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(Q), static_cast<const uint8_t*>(SR),
      static_cast<const float*>(CB), static_cast<const int32_t*>(Ids),
      static_cast<int8_t*>(Out_i8), N, K_half, N_groups);
  CK_CUDA(cudaGetLastError());
}

void magi2_fwht256_to_i8_blk256(const void* In_bf16, void* Out_i8, void* Scales_f32,
                                int M, int D, int64_t in_row_stride, void* stream) {
  launch_fwht256_to_i8_pertok(
      static_cast<const uint16_t*>(In_bf16), static_cast<int8_t*>(Out_i8),
      static_cast<float*>(Scales_f32), M, D, in_row_stride, static_cast<cudaStream_t>(stream));
  CK_CUDA(cudaGetLastError());
}

void magi2_gather_rows_i8_blk256(const void* Src_i8, const void* Src_scales, const void* Idx_i32,
                                 void* Dst_i8, void* Dst_scales, int M, int D, void* stream) {
  if (M <= 0) return;
  if (D <= 0 || (D & 15) != 0) {
    fprintf(stderr, "[magi2_moe_int8] bad gather D=%d (must be positive multiple of 16)\n", D);
    std::abort();
  }
  const int grid = (M + 7) / 8;
  k_sm80_gather_rows_i8_pertok<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(Src_i8), static_cast<const float*>(Src_scales),
      static_cast<const int32_t*>(Idx_i32), static_cast<int8_t*>(Dst_i8),
      static_cast<float*>(Dst_scales), M, D);
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_gate_up_swiglu_fwht_i8(const void* X_i8, const void* X_scales,
                                      const void* W_gu_i8, const void* W_gu_sc,
                                      const void* E_ids, const void* Tile_table, int num_tiles,
                                      void* Tmp_h_bf16, void* Out_h_i8, void* Out_h_scales,
                                      int M, int D_in, int D_exp, void* stream) {
  if (num_tiles <= 0 || M <= 0) return;
  if (D_in < 128 || (D_in & 63) != 0 || D_exp < 256 || (D_exp & 255) != 0) {
    fprintf(stderr, "[magi2_moe_int8] bad gate_up dims: D_in=%d (>=128, 64-aligned), D_exp=%d (>=256, 256-aligned)\n",
            D_in, D_exp);
    std::abort();
  }
  static std::atomic<uint32_t> attr_set_mask{0u};
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  if (!track || !(attr_set_mask.load(std::memory_order_acquire) & (1u << dev))) {
    CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 81920));
    if (track) attr_set_mask.fetch_or(1u << dev, std::memory_order_release);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int num_nblk = D_exp >> 7;
  const dim3 grid(num_tiles * num_nblk);
  k_sm80_moe_gate_up_swiglu_i8<<<grid, 256, 81920, st>>>(
      static_cast<const int8_t*>(X_i8), static_cast<const float*>(X_scales),
      static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
      static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
      static_cast<uint16_t*>(Tmp_h_bf16), D_in, D_exp);
  CK_CUDA(cudaGetLastError());
  launch_fwht256_to_i8_pertok(
      static_cast<const uint16_t*>(Tmp_h_bf16), static_cast<int8_t*>(Out_h_i8),
      static_cast<float*>(Out_h_scales), M, D_exp, D_exp, st);
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_down_i8_blk256(const void* H_i8, const void* H_scales,
                              const void* W_dn_i8, const void* W_dn_sc,
                              const void* E_ids, const void* Tile_table, int num_tiles,
                              void* Out_bf16, int M, int D_out, int D_exp, void* stream) {
  (void)M;
  if (num_tiles <= 0) return;
  if (D_exp < 128 || (D_exp & 63) != 0 || D_out < 256 || (D_out & 255) != 0) {
    fprintf(stderr, "[magi2_moe_int8] bad down dims: D_exp=%d (>=128, 64-aligned), D_out=%d (>=256, 256-aligned)\n",
            D_exp, D_out);
    std::abort();
  }
  static std::atomic<uint32_t> attr_set_mask_dn{0u};
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  if (!track || !(attr_set_mask_dn.load(std::memory_order_acquire) & (1u << dev))) {
    CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_i8_64x256,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 61440));
    if (track) attr_set_mask_dn.fetch_or(1u << dev, std::memory_order_release);
  }
  const int num_nblk = D_out >> 8;
  const dim3 grid((num_tiles << 1) * num_nblk);
  k_sm80_moe_down_i8_64x256<<<grid, 256, 61440, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales),
      static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
      static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
      static_cast<uint16_t*>(Out_bf16), D_out, D_exp);
  CK_CUDA(cudaGetLastError());
}

}  // extern "C"
