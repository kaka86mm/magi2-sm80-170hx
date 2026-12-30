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
#include <cuda_fp16.h>
#include "magi2_sm80_abi.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace magi2_sm80;

namespace {

__constant__ float c_e4m3_lut_i8[256];

static std::atomic<uint32_t> g_moe_i8_lut_init_mask{0u};

static inline void ensure_moe_i8_lut_on_dev(int dev) {
  if (dev >= 0 && dev < 32 &&
      (g_moe_i8_lut_init_mask.load(std::memory_order_acquire) & (1u << dev))) {
    return;
  }
  DeviceGuard dg(dev);
  float h_lut[256];
  fill_e4m3_lut_host(h_lut);
  CK_CUDA(cudaMemcpyToSymbol(c_e4m3_lut_i8, h_lut, sizeof(h_lut)));
  if (dev >= 0 && dev < 32) {
    g_moe_i8_lut_init_mask.fetch_or(1u << dev, std::memory_order_release);
  }
}

// =========================================================================
// 1. W4A8 -> INT8 weight unpack (1 thread = 1 full 16-elem group: uint2 -> uint4!)
// =========================================================================
__device__ __forceinline__ uint4 unpack_w4a8_grp16_fadd(uint2 q8, float sr, float cb_val);

__global__ void __launch_bounds__(256) k_sm80_unpack_w4a8_to_i8(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SR,
    const float* __restrict__ CB,
    const int32_t* __restrict__ Ids,
    int8_t* __restrict__ Out_i8,
    int N, int K_half, int N_groups) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const float cb_val = __ldg(CB + (lane & 15));

  const int b = blockIdx.y;
  const int g_idx = blockIdx.x * 256 + tid;
  const int total_groups = N * N_groups;  // 16 elements = 8 packed bytes = 1 group!
  const bool ok = g_idx < total_groups;

  const int row = ok ? (g_idx / N_groups) : 0;
  const int grp = ok ? (g_idx - row * N_groups) : 0;
  const int64_t src_e = __ldg(Ids + b);

  uint2 q8 = make_uint2(0u, 0u);
  float sr = 0.0f;
  if (ok) {
    q8 = *reinterpret_cast<const uint2*>(
        Q + ((src_e * N + row) * K_half) + (grp << 3));
    sr = e4m3_to_f32_alu(__ldg(SR + (src_e * N + row) * N_groups + grp));
  }
  const uint4 p = unpack_w4a8_grp16_fadd(q8, sr, cb_val);
  if (ok) {
    *reinterpret_cast<uint4*>(Out_i8 + ((static_cast<int64_t>(b) * N + row) * (K_half << 1)) +
                              (grp << 4)) = p;
  }
}

// v0.6 Track F3/F4: Zero-XU magic-FADD W4A8->INT8 unpack of one 16-element group.
// Bit-exact with k_sm80_unpack_w4a8_to_i8 (same nibble order), 100% on GA100 FP32 pipe.
// Callers MUST invoke this warp-uniformly (all 32 lanes active) because cb_val is
// broadcast from lanes 0..15 via __shfl_sync(..., 16).
__device__ __forceinline__ uint4 unpack_w4a8_grp16_fadd(uint2 q8, float sr, float cb_val) {
  auto u4 = [&](uint32_t word) -> uint2 {
    const uint32_t b0 = word & 0xFFu;
    const uint32_t b1 = (word >> 8) & 0xFFu;
    const uint32_t b2 = (word >> 16) & 0xFFu;
    const uint32_t b3 = (word >> 24) & 0xFFu;
    const uint32_t lo = pack_s8x4_fadd(
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>(b0 & 0xFu), 16) * sr,
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>((b0 >> 4) & 0xFu), 16) * sr,
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>(b1 & 0xFu), 16) * sr,
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>((b1 >> 4) & 0xFu), 16) * sr);
    const uint32_t hi = pack_s8x4_fadd(
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>(b2 & 0xFu), 16) * sr,
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>((b2 >> 4) & 0xFu), 16) * sr,
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>(b3 & 0xFu), 16) * sr,
        __shfl_sync(0xffffffffu, cb_val, static_cast<int>((b3 >> 4) & 0xFu), 16) * sr);
    return make_uint2(lo, hi);
  };
  const uint2 p0 = u4(q8.x);
  const uint2 p1 = u4(q8.y);
  return make_uint4(p0.x, p0.y, p1.x, p1.y);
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

// v0.6 Track F3/F4: 1-pass FWHT-256 + per-token INT8 quant for D=6144 (24 groups = 8 warps x 3).
// Keeps all 24 post-FWHT floats in registers (no 2nd HBM read, no 2nd FWHT, no local array).
__global__ void __launch_bounds__(256) k_sm80_fwht256_to_i8_d6144(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int64_t in_row_stride) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t base = static_cast<int64_t>(row) * in_row_stride + lane * 8;

  const uint4 v0 = *reinterpret_cast<const uint4*>(In_bf16 + base + (warp + 0) * 256);
  const uint4 v1 = *reinterpret_cast<const uint4*>(In_bf16 + base + (warp + 8) * 256);
  const uint4 v2 = *reinterpret_cast<const uint4*>(In_bf16 + base + (warp + 16) * 256);
  const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
  const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
  const uint32_t w2[4] = {v2.x, v2.y, v2.z, v2.w};
  float x0[8], x1[8], x2[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x0[2 * j + 0] = __uint_as_float(w0[j] << 16);
    x0[2 * j + 1] = __uint_as_float(w0[j] & 0xFFFF0000u);
    x1[2 * j + 0] = __uint_as_float(w1[j] << 16);
    x1[2 * j + 1] = __uint_as_float(w1[j] & 0xFFFF0000u);
    x2[2 * j + 0] = __uint_as_float(w2[j] << 16);
    x2[2 * j + 1] = __uint_as_float(w2[j] & 0xFFFF0000u);
  }
  fwht256_warp_inplace(x0, lane);
  fwht256_warp_inplace(x1, lane);
  fwht256_warp_inplace(x2, lane);

  float wmax = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    wmax = fmaxf(wmax, fabsf(x0[k]));
    wmax = fmaxf(wmax, fabsf(x1[k]));
    wmax = fmaxf(wmax, fabsf(x2[k]));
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

  const uint32_t a0 = pack_s8x4(float_to_s8_rn(x0[0] * inv_sc), float_to_s8_rn(x0[1] * inv_sc),
                                float_to_s8_rn(x0[2] * inv_sc), float_to_s8_rn(x0[3] * inv_sc));
  const uint32_t a1 = pack_s8x4(float_to_s8_rn(x0[4] * inv_sc), float_to_s8_rn(x0[5] * inv_sc),
                                float_to_s8_rn(x0[6] * inv_sc), float_to_s8_rn(x0[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 6144 + (warp + 0) * 256 +
                            lane * 8) = make_uint2(a0, a1);

  const uint32_t b0 = pack_s8x4(float_to_s8_rn(x1[0] * inv_sc), float_to_s8_rn(x1[1] * inv_sc),
                                float_to_s8_rn(x1[2] * inv_sc), float_to_s8_rn(x1[3] * inv_sc));
  const uint32_t b1 = pack_s8x4(float_to_s8_rn(x1[4] * inv_sc), float_to_s8_rn(x1[5] * inv_sc),
                                float_to_s8_rn(x1[6] * inv_sc), float_to_s8_rn(x1[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 6144 + (warp + 8) * 256 +
                            lane * 8) = make_uint2(b0, b1);

  const uint32_t c0 = pack_s8x4(float_to_s8_rn(x2[0] * inv_sc), float_to_s8_rn(x2[1] * inv_sc),
                                float_to_s8_rn(x2[2] * inv_sc), float_to_s8_rn(x2[3] * inv_sc));
  const uint32_t c1 = pack_s8x4(float_to_s8_rn(x2[4] * inv_sc), float_to_s8_rn(x2[5] * inv_sc),
                                float_to_s8_rn(x2[6] * inv_sc), float_to_s8_rn(x2[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 6144 + (warp + 16) * 256 +
                            lane * 8) = make_uint2(c0, c1);

  if (threadIdx.x == 0) Scales_f32[row] = denom / 127.0f;
}

// v0.6 Track F3/F4: 1-pass FWHT-256 + per-token INT8 quant for D=8192 (32 groups = 8 warps x 4).
__global__ void __launch_bounds__(256) k_sm80_fwht256_to_i8_d8192(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int64_t in_row_stride) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t base = static_cast<int64_t>(row) * in_row_stride + lane * 8;

  const uint4 v0 = *reinterpret_cast<const uint4*>(In_bf16 + base + (warp + 0) * 256);
  const uint4 v1 = *reinterpret_cast<const uint4*>(In_bf16 + base + (warp + 8) * 256);
  const uint4 v2 = *reinterpret_cast<const uint4*>(In_bf16 + base + (warp + 16) * 256);
  const uint4 v3 = *reinterpret_cast<const uint4*>(In_bf16 + base + (warp + 24) * 256);
  const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
  const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
  const uint32_t w2[4] = {v2.x, v2.y, v2.z, v2.w};
  const uint32_t w3[4] = {v3.x, v3.y, v3.z, v3.w};
  float x0[8], x1[8], x2[8], x3[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x0[2 * j + 0] = __uint_as_float(w0[j] << 16);
    x0[2 * j + 1] = __uint_as_float(w0[j] & 0xFFFF0000u);
    x1[2 * j + 0] = __uint_as_float(w1[j] << 16);
    x1[2 * j + 1] = __uint_as_float(w1[j] & 0xFFFF0000u);
    x2[2 * j + 0] = __uint_as_float(w2[j] << 16);
    x2[2 * j + 1] = __uint_as_float(w2[j] & 0xFFFF0000u);
    x3[2 * j + 0] = __uint_as_float(w3[j] << 16);
    x3[2 * j + 1] = __uint_as_float(w3[j] & 0xFFFF0000u);
  }
  fwht256_warp_inplace(x0, lane);
  fwht256_warp_inplace(x1, lane);
  fwht256_warp_inplace(x2, lane);
  fwht256_warp_inplace(x3, lane);

  float wmax = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    wmax = fmaxf(wmax, fabsf(x0[k]));
    wmax = fmaxf(wmax, fabsf(x1[k]));
    wmax = fmaxf(wmax, fabsf(x2[k]));
    wmax = fmaxf(wmax, fabsf(x3[k]));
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

  const uint32_t a0 = pack_s8x4(float_to_s8_rn(x0[0] * inv_sc), float_to_s8_rn(x0[1] * inv_sc),
                                float_to_s8_rn(x0[2] * inv_sc), float_to_s8_rn(x0[3] * inv_sc));
  const uint32_t a1 = pack_s8x4(float_to_s8_rn(x0[4] * inv_sc), float_to_s8_rn(x0[5] * inv_sc),
                                float_to_s8_rn(x0[6] * inv_sc), float_to_s8_rn(x0[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 8192 + (warp + 0) * 256 +
                            lane * 8) = make_uint2(a0, a1);

  const uint32_t b0 = pack_s8x4(float_to_s8_rn(x1[0] * inv_sc), float_to_s8_rn(x1[1] * inv_sc),
                                float_to_s8_rn(x1[2] * inv_sc), float_to_s8_rn(x1[3] * inv_sc));
  const uint32_t b1 = pack_s8x4(float_to_s8_rn(x1[4] * inv_sc), float_to_s8_rn(x1[5] * inv_sc),
                                float_to_s8_rn(x1[6] * inv_sc), float_to_s8_rn(x1[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 8192 + (warp + 8) * 256 +
                            lane * 8) = make_uint2(b0, b1);

  const uint32_t c0 = pack_s8x4(float_to_s8_rn(x2[0] * inv_sc), float_to_s8_rn(x2[1] * inv_sc),
                                float_to_s8_rn(x2[2] * inv_sc), float_to_s8_rn(x2[3] * inv_sc));
  const uint32_t c1 = pack_s8x4(float_to_s8_rn(x2[4] * inv_sc), float_to_s8_rn(x2[5] * inv_sc),
                                float_to_s8_rn(x2[6] * inv_sc), float_to_s8_rn(x2[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 8192 + (warp + 16) * 256 +
                            lane * 8) = make_uint2(c0, c1);

  const uint32_t d0 = pack_s8x4(float_to_s8_rn(x3[0] * inv_sc), float_to_s8_rn(x3[1] * inv_sc),
                                float_to_s8_rn(x3[2] * inv_sc), float_to_s8_rn(x3[3] * inv_sc));
  const uint32_t d1 = pack_s8x4(float_to_s8_rn(x3[4] * inv_sc), float_to_s8_rn(x3[5] * inv_sc),
                                float_to_s8_rn(x3[6] * inv_sc), float_to_s8_rn(x3[7] * inv_sc));
  *reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * 8192 + (warp + 24) * 256 +
                            lane * 8) = make_uint2(d0, d1);

  if (threadIdx.x == 0) Scales_f32[row] = denom / 127.0f;
}

// v0.6 Track F4: raw BF16 -> rowwise INT8 (rot_size == 0), 1 CTA/row, uint4 strided reads.
__global__ void __launch_bounds__(256) k_sm80_raw_bf16_to_i8(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int D, int64_t in_row_stride) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_u4 = D >> 3;  // 8 bf16 per uint4; D % 64 == 0 -> n_u4 % 8 == 0
  const uint16_t* src = In_bf16 + static_cast<int64_t>(row) * in_row_stride;
  int8_t* dst = Out_i8 + static_cast<int64_t>(row) * D;

  float amax = 0.0f;
  for (int i = tid; i < n_u4; i += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(src + i * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float f0 = __uint_as_float(w[j] << 16);
      const float f1 = __uint_as_float(w[j] & 0xFFFF0000u);
      amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  if (lane == 0) s_max[warp] = amax;
  __syncthreads();
  float rmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) rmax = fmaxf(rmax, s_max[i]);
  const float denom = fmaxf(rmax, 1e-12f);
  const float inv_sc = 127.0f / denom;
  if (tid == 0) Scales_f32[row] = denom / 127.0f;

  for (int i = tid; i < n_u4; i += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(src + i * 8);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    const float f0 = __uint_as_float(w[0] << 16);
    const float f1 = __uint_as_float(w[0] & 0xFFFF0000u);
    const float f2 = __uint_as_float(w[1] << 16);
    const float f3 = __uint_as_float(w[1] & 0xFFFF0000u);
    const float f4 = __uint_as_float(w[2] << 16);
    const float f5 = __uint_as_float(w[2] & 0xFFFF0000u);
    const float f6 = __uint_as_float(w[3] << 16);
    const float f7 = __uint_as_float(w[3] & 0xFFFF0000u);
    const uint32_t o0 = pack_s8x4(float_to_s8_rn(f0 * inv_sc), float_to_s8_rn(f1 * inv_sc),
                                  float_to_s8_rn(f2 * inv_sc), float_to_s8_rn(f3 * inv_sc));
    const uint32_t o1 = pack_s8x4(float_to_s8_rn(f4 * inv_sc), float_to_s8_rn(f5 * inv_sc),
                                  float_to_s8_rn(f6 * inv_sc), float_to_s8_rn(f7 * inv_sc));
    *reinterpret_cast<uint2*>(dst + i * 8) = make_uint2(o0, o1);
  }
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

// =========================================================================
// 6. v0.3 Track C2: GPU-side batch tile-table plan builder (1 CTA, 32 threads)
// =========================================================================
__global__ void __launch_bounds__(32) k_sm80_moe_build_batch_plan_gpu(
    const int32_t* __restrict__ Counts_gpu,
    int base, int lo, int hi, int bm,
    int s_off, int s_end,
    int32_t* __restrict__ E_ids_out,
    int32_t* __restrict__ Tile_table_out,
    int32_t* __restrict__ Num_tiles_out) {
  const int lane = threadIdx.x;
  const int span = hi - lo;
  for (int local_e = lane; local_e < span; local_e += 32) {
    E_ids_out[local_e] = base + lo + local_e;
  }
  if (lane == 0) {
    int cursor = 0;
    int slice_cursor = 0;
    int t = 0;
    for (int local_e = 0; local_e < span; ++local_e) {
      const int c = Counts_gpu[lo + local_e];
      const int e_lo = cursor;
      const int e_hi = cursor + c;
      cursor = e_hi;
      const int ov_lo = (e_lo > s_off) ? e_lo : s_off;
      const int ov_hi = (e_hi < s_end) ? e_hi : s_end;
      const int sc = (ov_hi > ov_lo) ? (ov_hi - ov_lo) : 0;
      if (sc > 0) {
        const int r_start = slice_cursor;
        const int r_end = slice_cursor + sc;
        slice_cursor = r_end;
        for (int m0 = r_start; m0 < r_end; m0 += bm) {
          Tile_table_out[t * 3 + 0] = m0;
          Tile_table_out[t * 3 + 1] = r_end;
          Tile_table_out[t * 3 + 2] = local_e;
          ++t;
        }
      }
    }
    Num_tiles_out[0] = t;
  }
}

// =========================================================================
// 7. v0.3 Track C2: Single-Pass Fused W_gate_up + SwiGLU7 + FWHT-256 ->
//    per-256-block INT8 (ZERO Tmp_h_bf16 HBM round-trip!)
//    BM=128, BN=256, BK=64, 4x2 warps (32x128/warp), 3-stage 1-sync cp.async.
//    136 KiB dynamic SMEM (sA[3] + sB[3] + sGate[128x256]), 1 CTA/SM, <=255 regs, 0 spill.
//    Cuts W_gu HBM reads 2x vs BM=64 & hides cp.async latency over 512 TC cycles/K-tile!
// =========================================================================
__global__ void __launch_bounds__(256, 1) k_sm80_moe_gate_up_swiglu_fwht_i8_v2(
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ X_scales,
    const int8_t* __restrict__ W_gu_i8,
    const float* __restrict__ W_gu_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int max_tiles,
    const int32_t* __restrict__ Num_tiles_gpu_opt,
    int8_t* __restrict__ Out_h_i8,
    float* __restrict__ Out_h_scales_grp256,
    int D_in, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);                 // 3 * 8192 = 24576 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 24576);         // 3 * 16384 = 49152 B
  uint16_t* sGate = reinterpret_cast<uint16_t*>(smem + 73728);  // 128 * 256 * 2 = 65536 B
  // Total dynamic SMEM = 139264 B (136 KiB <= 164 KiB); sWork aliases smem[0..65535] (<= 73728 B)!

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (32 rows = 2 M-tiles each -> BM=128)
  const int warp_n = warp & 1;   // 0..1 (128 cols = 16 N-tiles each -> BN=256)

  const int n_blk = blockIdx.x / max_tiles;
  const int t_lin = blockIdx.x - n_blk * max_tiles;
  int tile_id = t_lin;
  if (Num_tiles_gpu_opt != nullptr) {
    const int actual_tiles = __ldg(Num_tiles_gpu_opt);
    if (tile_id >= actual_tiles) return;
  } else {
    // L2 swizzle: group 4 consecutive M-tiles so expert W_gu stays hot in L2.
    const int gm = t_lin >> 2;
    const int gm_start = gm << 2;
    const int gm_len = (max_tiles - gm_start < 4) ? (max_tiles - gm_start) : 4;
    tile_id = gm_start + ((t_lin - gm_start + n_blk) % gm_len);
  }
  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  if (m0 >= row_end) return;

  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard

#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int w_row_base = pass * D_exp + n_blk * 256;

    int32_t acc[2][16][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
      }
    }

    // Preload K-tiles 0 and 1 into stages 0 and 1 (D_in >= 128 -> total_k_tiles >= 2)
#pragma unroll
    for (int kt0 = 0; kt0 < 2; ++kt0) {
      int8_t* sa = sA + kt0 * 8192;
      int8_t* sb = sB + kt0 * 16384;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row_a = (c * 256 + tid) >> 2;  // 0..127
        const int c16_a = tid & 3;
        const bool ok_a = (m0 + row_a) < row_end;
        cp_async16(sa + row_a * 64 + swizzle_c16_4(row_a, c16_a) * 16,
                   ok_a ? (X_i8 + static_cast<int64_t>(m0 + row_a) * D_in + kt0 * 64 + c16_a * 16) : X_i8,
                   ok_a);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int row = (c * 256 + tid) >> 2;  // 0..255
        const int c16 = tid & 3;
        cp_async16(sb + row * 64 + swizzle_c16_4(row, c16) * 16,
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
        int8_t* sb_p = sB + pst * 16384;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int row_a = (c * 256 + tid) >> 2;
          const int c16_a = tid & 3;
          const bool ok_a = (m0 + row_a) < row_end;
          cp_async16(sa_p + row_a * 64 + swizzle_c16_4(row_a, c16_a) * 16,
                     ok_a ? (X_i8 + static_cast<int64_t>(m0 + row_a) * D_in + pf * 64 + c16_a * 16) : X_i8,
                     ok_a);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int row = (c * 256 + tid) >> 2;
          const int c16 = tid & 3;
          cp_async16(sb_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                     W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row_base + row) * D_in +
                         pf * 64 + c16 * 16,
                     true);
        }
        cp_commit();
      }

      const int8_t* sa_cur = sA + st * 8192;
      const int8_t* sb_cur = sB + st * 16384;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t a0[4], a1[4], b_cur[4], b_nxt[4];
        const int a_row0 = warp_m * 32 + (lane & 15);
        const int a_row1 = a_row0 + 16;
        const int a_c16 = (lane >> 4) + 2 * kk;
        const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
        const int b_row_base = warp_n * 128 + ((lane >> 4) * 8) + (lane & 7);
        ldsm_x4(a0, sa_cur + a_row0 * 64 + swizzle_c16_4(a_row0, a_c16) * 16);
        ldsm_x4(a1, sa_cur + a_row1 * 64 + swizzle_c16_4(a_row1, a_c16) * 16);
        ldsm_x4(b_cur, sb_cur + b_row_base * 64 + swizzle_c16_4(b_row_base, b_c16) * 16);

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          if (nt < 7) {
            const int brn = b_row_base + (nt + 1) * 16;
            ldsm_x4(b_nxt, sb_cur + brn * 64 + swizzle_c16_4(brn, b_c16) * 16);
          }
          mma_s8(acc[0][2 * nt], a0, b_cur[0], b_cur[1]);
          mma_s8(acc[0][2 * nt + 1], a0, b_cur[2], b_cur[3]);
          mma_s8(acc[1][2 * nt], a1, b_cur[0], b_cur[1]);
          mma_s8(acc[1][2 * nt + 1], a1, b_cur[2], b_cur[3]);
          if (nt < 7) {
            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
          }
        }
      }

      st = (st == 2) ? 0 : (st + 1);
      pst = (pst == 2) ? 0 : (pst + 1);
    }

    if (pass == 1) __syncthreads();  // sA+sB dead across all warps before sWork alias

    const int64_t src_e = __ldg(E_ids + local_e);
    const float* wsc_ptr = W_gu_sc + src_e * (2 * D_exp) + w_row_base;
    uint16_t* sOut = (pass == 0) ? sGate : reinterpret_cast<uint16_t*>(smem);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = warp_m * 32 + mt * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0_ok = (m0 + r0) < row_end;
      const bool v1_ok = (m0 + r1) < row_end;
      const float xs0 = v0_ok ? __ldg(X_scales + m0 + r0) : 0.0f;
      const float xs1 = v1_ok ? __ldg(X_scales + m0 + r1) : 0.0f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int idx = 2 * nt + t;
          const int col_w = warp_n * 128 + nt * 16 + t * 8 + 2 * tid_in_group;
          const float w0 = __ldg(wsc_ptr + col_w);
          const float w1 = __ldg(wsc_ptr + col_w + 1);
          const float f0 = static_cast<float>(acc[mt][idx][0]) * xs0 * w0;
          const float f1 = static_cast<float>(acc[mt][idx][1]) * xs0 * w1;
          const float f2 = static_cast<float>(acc[mt][idx][2]) * xs1 * w0;
          const float f3 = static_cast<float>(acc[mt][idx][3]) * xs1 * w1;
          const int g_off0 = r0 * 256 + col_w;
          const int g_off1 = r1 * 256 + col_w;
          if (pass == 0) {
            *reinterpret_cast<uint32_t*>(sOut + g_off0) = pack_bf16x2_rn(f0, f1);
            *reinterpret_cast<uint32_t*>(sOut + g_off1) = pack_bf16x2_rn(f2, f3);
          } else {
            const uint32_t gb0 = *reinterpret_cast<const uint32_t*>(sGate + g_off0);
            const uint32_t gb1 = *reinterpret_cast<const uint32_t*>(sGate + g_off1);
            const float gv0 = __uint_as_float(gb0 << 16);
            const float gv1 = __uint_as_float(gb0 & 0xFFFF0000u);
            const float gv2 = __uint_as_float(gb1 << 16);
            const float gv3 = __uint_as_float(gb1 & 0xFFFF0000u);
            *reinterpret_cast<uint32_t*>(sOut + g_off0) =
                pack_bf16x2_rn(swiglu7_f32(gv0, f0), swiglu7_f32(gv1, f1));
            *reinterpret_cast<uint32_t*>(sOut + g_off1) =
                pack_bf16x2_rn(swiglu7_f32(gv2, f2), swiglu7_f32(gv3, f3));
          }
        }
      }
    }
    if (pass == 0) __syncthreads();  // sGate visible to pass 1 + sA/sB safe to overwrite
  }

  __syncthreads();  // sWork (SwiGLU7 BF16, 128x256) fully written before FWHT read

  const int n_grp = D_exp >> 8;
  uint16_t* sWork = reinterpret_cast<uint16_t*>(smem);
#pragma unroll 1
  for (int rw = 0; rw < 16; ++rw) {
    const int r_loc = warp * 16 + rw;
    const int g_row = m0 + r_loc;
    if (g_row < row_end) {
      const uint4 v = *reinterpret_cast<const uint4*>(sWork + r_loc * 256 + lane * 8);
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
      const float denom = fmaxf(wmax, 1e-12f);
      const float inv_sc = 127.0f / denom;
      const uint32_t o0 = pack_s8x4(float_to_s8_rn(x[0] * inv_sc), float_to_s8_rn(x[1] * inv_sc),
                                    float_to_s8_rn(x[2] * inv_sc), float_to_s8_rn(x[3] * inv_sc));
      const uint32_t o1 = pack_s8x4(float_to_s8_rn(x[4] * inv_sc), float_to_s8_rn(x[5] * inv_sc),
                                    float_to_s8_rn(x[6] * inv_sc), float_to_s8_rn(x[7] * inv_sc));
      *reinterpret_cast<uint2*>(Out_h_i8 + static_cast<int64_t>(g_row) * D_exp + n_blk * 256 +
                                lane * 8) = make_uint2(o0, o1);
      if (lane == 0) {
        Out_h_scales_grp256[static_cast<int64_t>(g_row) * n_grp + n_blk] = denom / 127.0f;
      }
    }
  }
}

// =========================================================================
// 8a. v0.3 Track C2: High-Throughput Grouped W_down (BM=64, BN=256, BK=64)
//     consuming per-256-block H_scales_grp256 -> BF16 (splits BM=128 tiles via sub_m=0..1).
//     2x4 warps (32x64/warp), 3-stage 1-sync cp.async, 60 KiB SMEM, 1 CTA/SM, <=255 regs, 0 spill.
//     Matches v0.2's 2x lower H_i8 HBM traffic (only 2 N-blocks for D_out=512)!
// =========================================================================
__global__ void __launch_bounds__(256, 1) k_sm80_moe_down_i8_64x256_grp256(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales_grp256,
    const int8_t* __restrict__ W_dn_i8,
    const float* __restrict__ W_dn_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int max_tiles,
    const int32_t* __restrict__ Num_tiles_gpu_opt,
    uint16_t* __restrict__ Out_bf16,
    int D_out, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);            // 3 * 4096 = 12288 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 12288);    // 3 * 16384 = 49152 B
  // Total dynamic SMEM = 61440 B (60 KiB)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 2;  // 0..1 (32 rows = 2 M-tiles each -> BM=64)
  const int warp_n = warp & 3;   // 0..3 (64 cols = 8 N-tiles each -> BN=256)

  const int tiles2 = max_tiles << 1;
  const int n_blk = blockIdx.x / tiles2;
  const int t_lin = blockIdx.x - n_blk * tiles2;
  const int tile_id = t_lin >> 1;
  const int sub_m = t_lin & 1;
  if (Num_tiles_gpu_opt != nullptr) {
    const int actual_tiles = __ldg(Num_tiles_gpu_opt);
    if (tile_id >= actual_tiles) return;
  }
  const int m0 = __ldg(Tile_table + tile_id * 3 + 0) + sub_m * 64;
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  if (m0 >= row_end) return;

  const int n_blk_base = n_blk * 256;
  const int n_grp = D_exp >> 8;
  const int total_k_tiles = D_exp >> 6;  // >= 4 guaranteed by host guard

  float facc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) facc[mt][nt][j] = 0.0f;
    }
  }
  int32_t acc_blk[2][8][4];

  // Preload K-tiles 0 and 1 into stages 0 and 1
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
    if ((kt & 3) == 0) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int j = 0; j < 4; ++j) acc_blk[mt][nt][j] = 0;
        }
      }
    }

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
        mma_s8(acc_blk[0][2 * nt], a0, b_cur[0], b_cur[1]);
        mma_s8(acc_blk[0][2 * nt + 1], a0, b_cur[2], b_cur[3]);
        mma_s8(acc_blk[1][2 * nt], a1, b_cur[0], b_cur[1]);
        mma_s8(acc_blk[1][2 * nt + 1], a1, b_cur[2], b_cur[3]);
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if ((kt & 3) == 3) {
      const int grp = kt >> 2;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = warp_m * 32 + mt * 16 + groupID;
        const int r1 = r0 + 8;
        const float hs0 = ((m0 + r0) < row_end)
                              ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r0) * n_grp + grp)
                              : 0.0f;
        const float hs1 = ((m0 + r1) < row_end)
                              ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r1) * n_grp + grp)
                              : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          facc[mt][nt][0] = fmaf(static_cast<float>(acc_blk[mt][nt][0]), hs0, facc[mt][nt][0]);
          facc[mt][nt][1] = fmaf(static_cast<float>(acc_blk[mt][nt][1]), hs0, facc[mt][nt][1]);
          facc[mt][nt][2] = fmaf(static_cast<float>(acc_blk[mt][nt][2]), hs1, facc[mt][nt][2]);
          facc[mt][nt][3] = fmaf(static_cast<float>(acc_blk[mt][nt][3]), hs1, facc[mt][nt][3]);
        }
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue: multiply facc by per-channel W_dn_sc -> BF16 store.
  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_ptr = W_dn_sc + src_e * D_out + n_blk_base;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = warp_m * 32 + mt * 16 + groupID;
    const int r1 = r0 + 8;
    const bool v0_ok = (m0 + r0) < row_end;
    const bool v1_ok = (m0 + r1) < row_end;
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
              pack_bf16x2_rn(facc[mt][idx][0] * w0, facc[mt][idx][1] * w1);
        }
        if (v1_ok) {
          *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r1) * D_out + col) =
              pack_bf16x2_rn(facc[mt][idx][2] * w0, facc[mt][idx][3] * w1);
        }
      }
    }
  }
}

// =========================================================================
// 8b. Fallback Grouped W_down (BM=64, BN=128, BK=64) for D_out % 256 != 0
//     Splits BM=128 tiles via sub_m=0..1; 36 KiB SMEM, 2 CTAs/SM, <=128 regs, 0 spill.
// =========================================================================
__global__ void __launch_bounds__(256, 2) k_sm80_moe_down_i8_grp256(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales_grp256,
    const int8_t* __restrict__ W_dn_i8,
    const float* __restrict__ W_dn_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int max_tiles,
    const int32_t* __restrict__ Num_tiles_gpu_opt,
    uint16_t* __restrict__ Out_bf16,
    int D_out, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);            // 3 * 64 * 64 = 12288 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 12288);    // 3 * 128 * 64 = 24576 B
  // Total dynamic SMEM = 36864 B (36 KiB -> 2 CTAs/SM = 72 KiB <= 164 KiB!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (16 rows = 1 M-tile each -> BM=64)
  const int warp_n = warp & 1;   // 0..1 (64 cols = 8 N-tiles each -> BN=128)

  const int tiles2 = max_tiles << 1;
  const int n_blk = blockIdx.x / tiles2;
  const int t_lin = blockIdx.x - n_blk * tiles2;
  const int tile_id = t_lin >> 1;
  const int sub_m = t_lin & 1;
  if (Num_tiles_gpu_opt != nullptr) {
    const int actual_tiles = __ldg(Num_tiles_gpu_opt);
    if (tile_id >= actual_tiles) return;
  }
  const int m0 = __ldg(Tile_table + tile_id * 3 + 0) + sub_m * 64;
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  if (m0 >= row_end) return;

  const int n_blk_base = n_blk * 128;
  const int n_grp = D_exp >> 8;
  const int total_k_tiles = D_exp >> 6;  // >= 4 guaranteed by host guard

  const int r0 = warp_m * 16 + groupID;
  const int r1 = r0 + 8;
  const bool v0_ok = (m0 + r0) < row_end;
  const bool v1_ok = (m0 + r1) < row_end;

  float facc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) facc[nt][j] = 0.0f;
  }
  int32_t acc_blk[8][4];

  // Preload K-tiles 0 and 1 into stages 0 and 1 (D_exp >= 256 -> total_k_tiles >= 4).
#pragma unroll
  for (int kt0 = 0; kt0 < 2; ++kt0) {
    int8_t* sa = sA + kt0 * 4096;
    int8_t* sb = sB + kt0 * 8192;
    {
      const int row = tid >> 2;  // 0..63
      const int c16 = tid & 3;
      const bool ok = (m0 + row) < row_end;
      cp_async16(sa + row * 64 + swizzle_c16_4(row, c16) * 16,
                 ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + kt0 * 64 + c16 * 16) : H_i8,
                 ok);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = (c * 256 + tid) >> 2;  // 0..127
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
    if ((kt & 3) == 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc_blk[nt][j] = 0;
      }
    }

    if (kt + 1 < total_k_tiles) {
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();  // SINGLE sync per K-tile!

    const int pf = kt + 2;
    if (pf < total_k_tiles) {
      int8_t* sa_p = sA + pst * 4096;
      int8_t* sb_p = sB + pst * 8192;
      {
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const bool ok = (m0 + row) < row_end;
        cp_async16(sa_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                   ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + pf * 64 + c16 * 16) : H_i8,
                   ok);
      }
#pragma unroll
      for (int c = 0; c < 2; ++c) {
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
    const int8_t* sb_cur = sB + st * 8192;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t a[4], b_cur[4], b_nxt[4];
      const int a_row = warp_m * 16 + (lane & 15);
      const int a_c16 = (lane >> 4) + 2 * kk;
      const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
      const int b_row_base = warp_n * 64 + ((lane >> 4) * 8) + (lane & 7);
      ldsm_x4(a, sa_cur + a_row * 64 + swizzle_c16_4(a_row, a_c16) * 16);
      ldsm_x4(b_cur, sb_cur + b_row_base * 64 + swizzle_c16_4(b_row_base, b_c16) * 16);

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (nt < 3) {
          const int brn = b_row_base + (nt + 1) * 16;
          ldsm_x4(b_nxt, sb_cur + brn * 64 + swizzle_c16_4(brn, b_c16) * 16);
        }
        mma_s8(acc_blk[2 * nt], a, b_cur[0], b_cur[1]);
        mma_s8(acc_blk[2 * nt + 1], a, b_cur[2], b_cur[3]);
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if ((kt & 3) == 3) {
      const int grp = kt >> 2;
      const float hs0 =
          v0_ok ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r0) * n_grp + grp) : 0.0f;
      const float hs1 =
          v1_ok ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r1) * n_grp + grp) : 0.0f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        facc[nt][0] = fmaf(static_cast<float>(acc_blk[nt][0]), hs0, facc[nt][0]);
        facc[nt][1] = fmaf(static_cast<float>(acc_blk[nt][1]), hs0, facc[nt][1]);
        facc[nt][2] = fmaf(static_cast<float>(acc_blk[nt][2]), hs1, facc[nt][2]);
        facc[nt][3] = fmaf(static_cast<float>(acc_blk[nt][3]), hs1, facc[nt][3]);
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue: multiply facc by per-channel W_dn_sc -> BF16 store.
  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_ptr = W_dn_sc + src_e * D_out + n_blk_base;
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
            pack_bf16x2_rn(facc[idx][0] * w0, facc[idx][1] * w1);
      }
      if (v1_ok) {
        *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r1) * D_out + col) =
            pack_bf16x2_rn(facc[idx][2] * w0, facc[idx][3] * w1);
      }
    }
  }
}

// =========================================================================
// 9. v0.4 Track D1: GPU-side batch plan builder v2 (1 CTA, 32 threads)
//    Computes abs_batch_start = sum_{e<lo} Counts_gpu[e] in 1 warp (never
//    relies on mutated Offsets_gpu!), emits E_ids [hi-lo], BM=bm tile table
//    clamped to max_tiles, Num_tiles[1], Slice_meta[2]={abs_tok_off, slice_rows}.
// =========================================================================
__global__ void __launch_bounds__(32) k_sm80_moe_build_batch_plan_gpu_v2(
    const int32_t* __restrict__ Counts_gpu,
    int base, int lo, int hi, int bm,
    int slice_off, int slice_cap, int max_tiles,
    int32_t* __restrict__ E_ids_out,
    int32_t* __restrict__ Tile_table_out,
    int32_t* __restrict__ Num_tiles_out,
    int32_t* __restrict__ Slice_meta_out) {
  const int lane = threadIdx.x;
  int partial = 0;
  for (int e = lane; e < lo; e += 32) {
    partial += __ldg(Counts_gpu + e);
  }
  partial += __shfl_xor_sync(0xffffffffu, partial, 16);
  partial += __shfl_xor_sync(0xffffffffu, partial, 8);
  partial += __shfl_xor_sync(0xffffffffu, partial, 4);
  partial += __shfl_xor_sync(0xffffffffu, partial, 2);
  partial += __shfl_xor_sync(0xffffffffu, partial, 1);
  const int abs_batch_start = partial;

  if (lane == 0) {
    const int span = hi - lo;
    for (int le = 0; le < span; ++le) {
      E_ids_out[le] = base + lo + le;
    }
    const int64_t slice_end = static_cast<int64_t>(slice_off) + static_cast<int64_t>(slice_cap);
    int64_t cursor = 0;
    int emitted = 0;
    for (int local_e = 0; local_e < span; ++local_e) {
      const int c = __ldg(Counts_gpu + lo + local_e);
      const int64_t e_lo = cursor;
      const int64_t e_hi = cursor + c;
      const int64_t s0 = (e_lo > static_cast<int64_t>(slice_off)) ? e_lo
                                                                  : static_cast<int64_t>(slice_off);
      const int64_t s1 = (e_hi < slice_end) ? e_hi : slice_end;
      if (s1 > s0) {
        const int64_t rel_lo = s0 - static_cast<int64_t>(slice_off);
        const int64_t rel_hi = s1 - static_cast<int64_t>(slice_off);
        for (int64_t rs = rel_lo; rs < rel_hi && emitted < max_tiles; rs += bm) {
          const int64_t re = (rs + bm < rel_hi) ? (rs + bm) : rel_hi;
          Tile_table_out[emitted * 3 + 0] = static_cast<int32_t>(rs);
          Tile_table_out[emitted * 3 + 1] = static_cast<int32_t>(re);
          Tile_table_out[emitted * 3 + 2] = local_e;
          ++emitted;
        }
      }
      cursor = e_hi;
    }
    Num_tiles_out[0] = emitted;
    Slice_meta_out[0] = abs_batch_start + slice_off;
    const int64_t clamped_end = (cursor < slice_end) ? cursor : slice_end;
    int64_t slice_rows = clamped_end - static_cast<int64_t>(slice_off);
    if (slice_rows < 0) slice_rows = 0;
    Slice_meta_out[1] = static_cast<int32_t>(slice_rows);
  }
}

// =========================================================================
// 10. v0.4 Track D1: 2-CTA/SM Zero-Spill Fused Gate+Up+SwiGLU7+FWHT256 v3
//     BM=64, BN=256, BK=64, 2x4 warps (32x64/warp), 2-stage cp.async,
//     72.5 KiB SMEM (sA 8K + sB 32K + sGate 32K + sTok 256 + sXsc 256)
//     -> 2 CTAs/SM, <=128 regs, 0 spill. Inline indirect gather via Tok_idx.
// =========================================================================
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_fwht_64x256_2cta(
    const int8_t* __restrict__ Head_x_i8,
    const float* __restrict__ Head_x_scales,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const int32_t* __restrict__ Tok_off_gpu_opt,
    const int8_t* __restrict__ W_gu_i8,
    const float* __restrict__ W_gu_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int max_tiles,
    const int32_t* __restrict__ Num_tiles_gpu_opt,
    int8_t* __restrict__ Out_h_i8,
    float* __restrict__ Out_h_scales_grp256,
    int D_in, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);                   // 2 * 4096 = 8192 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 8192);            // 2 * 16384 = 32768 B
  uint16_t* sGate = reinterpret_cast<uint16_t*>(smem + 40960);    // 64 * 256 * 2 = 32768 B
  int32_t* sTok = reinterpret_cast<int32_t*>(smem + 73728);       // 64 * 4 = 256 B
  float* sXsc = reinterpret_cast<float*>(smem + 73984);           // 64 * 4 = 256 B
  // Total dynamic SMEM = 74240 B (72.5 KiB -> 2 CTAs/SM = 145 KiB <= 164 KiB!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 2;  // 0..1 (32 rows = 2 M-tiles each -> BM=64)
  const int warp_n = warp & 3;   // 0..3 (64 cols = 8 N-tiles each -> BN=256)

  const int n_grp = D_exp >> 8;
  const int n_blk = blockIdx.x / max_tiles;
  const int t_lin = blockIdx.x - n_blk * max_tiles;
  int actual_tiles = (Num_tiles_gpu_opt != nullptr) ? __ldg(Num_tiles_gpu_opt) : max_tiles;
  if (actual_tiles > max_tiles) actual_tiles = max_tiles;
  if (t_lin >= actual_tiles) return;

  // L2 swizzle over actual_tiles in groups of 4
  const int gm = t_lin >> 2;
  const int gm_start = gm << 2;
  const int gm_len = (actual_tiles - gm_start < 4) ? (actual_tiles - gm_start) : 4;
  const int tile_id = gm_start + ((t_lin - gm_start + n_blk) % gm_len);

  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  if (m0 >= row_end) return;
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int tok_off = (Tok_off_gpu_opt != nullptr) ? __ldg(Tok_off_gpu_opt) : 0;

  if (tid < 64) {
    const bool ok = (m0 + tid) < row_end;
    const int32_t src_tok =
        ok ? ((Tok_idx_i32_opt != nullptr)
                  ? __ldg(Tok_idx_i32_opt + static_cast<int64_t>(tok_off) + m0 + tid)
                  : (m0 + tid))
           : 0;
    sTok[tid] = src_tok;
    sXsc[tid] = ok ? __ldg(Head_x_scales + src_tok) : 0.0f;
  }
  __syncthreads();

  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard

#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int w_row_base = pass * D_exp + n_blk * 256;

    int32_t acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
      }
    }

    // Preload K-tile 0 into stage 0 (host enforces D_in >= 128 -> total_k_tiles >= 2)
    {
      const int row = tid >> 2;  // 0..63
      const int c16 = tid & 3;
      const bool ok = (m0 + row) < row_end;
      const int32_t src_r = sTok[row];
      cp_async16(sA + row * 64 + swizzle_c16_4(row, c16) * 16,
                 ok ? (Head_x_i8 + static_cast<int64_t>(src_r) * D_in + c16 * 16) : Head_x_i8,
                 ok);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int row = (c * 256 + tid) >> 2;  // 0..255
      const int c16 = tid & 3;
      cp_async16(sB + row * 64 + swizzle_c16_4(row, c16) * 16,
                 W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row_base + row) * D_in +
                     c16 * 16,
                 true);
    }
    cp_commit();

    int st = 0;
#pragma unroll 1
    for (int kt = 0; kt < total_k_tiles; ++kt) {
      cp_wait<0>();
      __syncthreads();

      if (kt + 1 < total_k_tiles) {
        const int nxt = kt + 1;
        const int st_nxt = st ^ 1;
        int8_t* sa_p = sA + st_nxt * 4096;
        int8_t* sb_p = sB + st_nxt * 16384;
        {
          const int row = tid >> 2;
          const int c16 = tid & 3;
          const bool ok = (m0 + row) < row_end;
          const int32_t src_r = sTok[row];
          cp_async16(sa_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                     ok ? (Head_x_i8 + static_cast<int64_t>(src_r) * D_in + nxt * 64 + c16 * 16)
                        : Head_x_i8,
                     ok);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int row = (c * 256 + tid) >> 2;
          const int c16 = tid & 3;
          cp_async16(sb_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                     W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row_base + row) * D_in +
                         nxt * 64 + c16 * 16,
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
      st ^= 1;
    }

    // Epilogue for this pass (mt/nt/t MUST be unrolled so acc[2][8][4] stays in registers!)
    const int64_t src_e = __ldg(E_ids + local_e);
    const float* wsc_ptr = W_gu_sc + src_e * (2 * D_exp) + w_row_base;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = warp_m * 32 + mt * 16 + groupID;
      const int r1 = r0 + 8;
      const float xs0 = sXsc[r0];
      const float xs1 = sXsc[r1];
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
          const int g_off0 = r0 * 256 + col_w;
          const int g_off1 = r1 * 256 + col_w;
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
            *reinterpret_cast<uint32_t*>(sGate + g_off0) =
                pack_bf16x2_rn(swiglu7_f32(gv0, f0), swiglu7_f32(gv1, f1));
            *reinterpret_cast<uint32_t*>(sGate + g_off1) =
                pack_bf16x2_rn(swiglu7_f32(gv2, f2), swiglu7_f32(gv3, f3));
          }
        }
      }
    }
    __syncthreads();  // pass 0: protect sA/sB + publish sGate; pass 1: publish SwiGLU7
  }

  // Post-pass in-register warp-butterfly FWHT-256 -> INT8 grp256 (acc is DEAD here!)
#pragma unroll 1
  for (int rr = 0; rr < 8; ++rr) {
    const int row = warp * 8 + rr;
    if (m0 + row >= row_end) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(sGate + row * 256 + lane * 8);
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
    const float denom = fmaxf(wmax, 1e-12f);
    const float inv_sc = 127.0f / denom;
    const uint32_t o0 = pack_s8x4(float_to_s8_rn(x[0] * inv_sc), float_to_s8_rn(x[1] * inv_sc),
                                  float_to_s8_rn(x[2] * inv_sc), float_to_s8_rn(x[3] * inv_sc));
    const uint32_t o1 = pack_s8x4(float_to_s8_rn(x[4] * inv_sc), float_to_s8_rn(x[5] * inv_sc),
                                  float_to_s8_rn(x[6] * inv_sc), float_to_s8_rn(x[7] * inv_sc));
    const int g_row = m0 + row;
    *reinterpret_cast<uint2*>(Out_h_i8 + static_cast<int64_t>(g_row) * D_exp + n_blk * 256 +
                              lane * 8) = make_uint2(o0, o1);
    if (lane == 0) {
      Out_h_scales_grp256[static_cast<int64_t>(g_row) * n_grp + n_blk] = denom / 127.0f;
    }
  }
}

// =========================================================================
// 11a. v0.4 Track D1: 2-CTA/SM Zero-Spill Grouped W_down + Fused FP32 Scatter
//      BM=32, BN=256, BK=64, 2x4 warps (16x64/warp), 3-stage 1-sync cp.async,
//      54 KiB SMEM, 64 accumulator regs -> <=128 regs, 0 spill, 2 CTAs/SM.
//      Splits BM=64 tile-table rows via sub_m = 0..1.
// =========================================================================
template <bool kScatter>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_down_scatter_i8_32x256_grp256(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales_grp256,
    const int8_t* __restrict__ W_dn_i8,
    const float* __restrict__ W_dn_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int max_tiles,
    const int32_t* __restrict__ Num_tiles_gpu_opt,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const float* __restrict__ Wts_f32_opt,
    const int32_t* __restrict__ Tok_off_gpu_opt,
    void* __restrict__ Out_ptr,
    int64_t dst_row_stride,
    int D_out, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);            // 3 * 2048 = 6144 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 6144);     // 3 * 16384 = 49152 B
  // Total dynamic SMEM = 55296 B (54 KiB -> 2 CTAs/SM = 108 KiB <= 164 KiB!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 2;  // 0..1 (16 rows = 1 M-tile each -> BM=32)
  const int warp_n = warp & 3;   // 0..3 (64 cols = 8 N-tiles each -> BN=256)

  const int num_sub = max_tiles << 1;
  const int n_blk = blockIdx.x / num_sub;
  const int sub_lin = blockIdx.x - n_blk * num_sub;
  const int tile_id = sub_lin >> 1;
  const int sub_m = sub_lin & 1;
  if (Num_tiles_gpu_opt != nullptr && tile_id >= __ldg(Num_tiles_gpu_opt)) return;

  const int m0_tile = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int m0 = m0_tile + sub_m * 32;
  if (m0 >= row_end) return;

  const int n_blk_base = n_blk * 256;
  const int n_grp = D_exp >> 8;
  const int total_k_tiles = D_exp >> 6;  // >= 4 guaranteed by host guard

  const int r0 = warp_m * 16 + groupID;
  const int r1 = r0 + 8;
  const bool v0_ok = (m0 + r0) < row_end;
  const bool v1_ok = (m0 + r1) < row_end;

  float facc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) facc[nt][j] = 0.0f;
  }
  int32_t acc_blk[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_blk[nt][j] = 0;
  }

  // Preload K-tiles 0 and 1 into stages 0 and 1 (D_exp >= 256 -> total_k_tiles >= 4)
#pragma unroll
  for (int kt0 = 0; kt0 < 2; ++kt0) {
    int8_t* sa = sA + kt0 * 2048;
    int8_t* sb = sB + kt0 * 16384;
    if (tid < 128) {
      const int row = tid >> 2;  // 0..31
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
      int8_t* sa_p = sA + pst * 2048;
      int8_t* sb_p = sB + pst * 16384;
      if (tid < 128) {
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

    const int8_t* sa_cur = sA + st * 2048;
    const int8_t* sb_cur = sB + st * 16384;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t a[4], b_cur[4], b_nxt[4];
      const int a_row = warp_m * 16 + (lane & 15);
      const int a_c16 = (lane >> 4) + 2 * kk;
      const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
      const int b_row_base = warp_n * 64 + ((lane >> 4) * 8) + (lane & 7);
      ldsm_x4(a, sa_cur + a_row * 64 + swizzle_c16_4(a_row, a_c16) * 16);
      ldsm_x4(b_cur, sb_cur + b_row_base * 64 + swizzle_c16_4(b_row_base, b_c16) * 16);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (nt < 3) {
          const int brn = b_row_base + (nt + 1) * 16;
          ldsm_x4(b_nxt, sb_cur + brn * 64 + swizzle_c16_4(brn, b_c16) * 16);
        }
        mma_s8(acc_blk[2 * nt], a, b_cur[0], b_cur[1]);
        mma_s8(acc_blk[2 * nt + 1], a, b_cur[2], b_cur[3]);
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if ((kt & 3) == 3) {
      const int grp = kt >> 2;
      const float hs0 = v0_ok
                            ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r0) * n_grp + grp)
                            : 0.0f;
      const float hs1 = v1_ok
                            ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r1) * n_grp + grp)
                            : 0.0f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        facc[nt][0] = fmaf(static_cast<float>(acc_blk[nt][0]), hs0, facc[nt][0]);
        facc[nt][1] = fmaf(static_cast<float>(acc_blk[nt][1]), hs0, facc[nt][1]);
        facc[nt][2] = fmaf(static_cast<float>(acc_blk[nt][2]), hs1, facc[nt][2]);
        facc[nt][3] = fmaf(static_cast<float>(acc_blk[nt][3]), hs1, facc[nt][3]);
        acc_blk[nt][0] = 0;
        acc_blk[nt][1] = 0;
        acc_blk[nt][2] = 0;
        acc_blk[nt][3] = 0;
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue: multiply facc by per-channel W_dn_sc (+ optional weighted FP32 scatter-add).
  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_ptr = W_dn_sc + src_e * D_out + n_blk_base;
  if constexpr (kScatter) {
    float* Out_f32 = reinterpret_cast<float*>(Out_ptr);
    const int tok_off = (Tok_off_gpu_opt != nullptr) ? __ldg(Tok_off_gpu_opt) : 0;
    const int32_t tok0 =
        v0_ok ? __ldg(Tok_idx_i32_opt + static_cast<int64_t>(tok_off) + m0 + r0) : 0;
    const int32_t tok1 =
        v1_ok ? __ldg(Tok_idx_i32_opt + static_cast<int64_t>(tok_off) + m0 + r1) : 0;
    const float wt0 =
        v0_ok ? __ldg(Wts_f32_opt + static_cast<int64_t>(tok_off) + m0 + r0) : 0.0f;
    const float wt1 =
        v1_ok ? __ldg(Wts_f32_opt + static_cast<int64_t>(tok_off) + m0 + r1) : 0.0f;
    const int64_t row0_off = static_cast<int64_t>(tok0) * dst_row_stride;
    const int64_t row1_off = static_cast<int64_t>(tok1) * dst_row_stride;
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
          atomicAdd(Out_f32 + row0_off + col, facc[idx][0] * w0 * wt0);
          atomicAdd(Out_f32 + row0_off + col + 1, facc[idx][1] * w1 * wt0);
        }
        if (v1_ok) {
          atomicAdd(Out_f32 + row1_off + col, facc[idx][2] * w0 * wt1);
          atomicAdd(Out_f32 + row1_off + col + 1, facc[idx][3] * w1 * wt1);
        }
      }
    }
  } else {
    uint16_t* Out_bf16 = reinterpret_cast<uint16_t*>(Out_ptr);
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
              pack_bf16x2_rn(facc[idx][0] * w0, facc[idx][1] * w1);
        }
        if (v1_ok) {
          *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r1) * D_out + col) =
              pack_bf16x2_rn(facc[idx][2] * w0, facc[idx][3] * w1);
        }
      }
    }
  }
}

// =========================================================================
// 11b. v0.4 Track D1: 2-CTA/SM Zero-Spill Grouped W_down (BM=64, BN=128, BK=64)
//      + Fused FP32 Scatter; 4x2 warps (16x64/warp), 3-stage 1-sync cp.async,
//      36 KiB SMEM, 64 accumulator regs -> <=128 regs, 0 spill, 2 CTAs/SM.
//      Tile_table already built with BM=64 (no sub_m split).
// =========================================================================
template <bool kScatter>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_down_scatter_i8_64x128_grp256(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales_grp256,
    const int8_t* __restrict__ W_dn_i8,
    const float* __restrict__ W_dn_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int max_tiles,
    const int32_t* __restrict__ Num_tiles_gpu_opt,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const float* __restrict__ Wts_f32_opt,
    const int32_t* __restrict__ Tok_off_gpu_opt,
    void* __restrict__ Out_ptr,
    int64_t dst_row_stride,
    int D_out, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);            // 3 * 4096 = 12288 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 12288);    // 3 * 8192 = 24576 B
  // Total dynamic SMEM = 36864 B (36 KiB -> 2 CTAs/SM = 72 KiB <= 164 KiB!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (16 rows = 1 M-tile each -> BM=64)
  const int warp_n = warp & 1;   // 0..1 (64 cols = 8 N-tiles each -> BN=128)

  const int n_blk = blockIdx.x / max_tiles;
  const int t_lin = blockIdx.x - n_blk * max_tiles;
  const int tile_id = t_lin;
  if (Num_tiles_gpu_opt != nullptr && tile_id >= __ldg(Num_tiles_gpu_opt)) return;
  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  if (m0 >= row_end) return;

  const int n_blk_base = n_blk * 128;
  const int n_grp = D_exp >> 8;
  const int total_k_tiles = D_exp >> 6;  // >= 4 guaranteed by host guard

  const int r0 = warp_m * 16 + groupID;
  const int r1 = r0 + 8;
  const bool v0_ok = (m0 + r0) < row_end;
  const bool v1_ok = (m0 + r1) < row_end;

  float facc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) facc[nt][j] = 0.0f;
  }
  int32_t acc_blk[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_blk[nt][j] = 0;
  }

  // Preload K-tiles 0 and 1 into stages 0 and 1 (D_exp >= 256 -> total_k_tiles >= 4)
#pragma unroll
  for (int kt0 = 0; kt0 < 2; ++kt0) {
    int8_t* sa = sA + kt0 * 4096;
    int8_t* sb = sB + kt0 * 8192;
    {
      const int row = tid >> 2;  // 0..63
      const int c16 = tid & 3;
      const bool ok = (m0 + row) < row_end;
      cp_async16(sa + row * 64 + swizzle_c16_4(row, c16) * 16,
                 ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + kt0 * 64 + c16 * 16) : H_i8,
                 ok);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = (c * 256 + tid) >> 2;  // 0..127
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
      int8_t* sb_p = sB + pst * 8192;
      {
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const bool ok = (m0 + row) < row_end;
        cp_async16(sa_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                   ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + pf * 64 + c16 * 16) : H_i8,
                   ok);
      }
#pragma unroll
      for (int c = 0; c < 2; ++c) {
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
    const int8_t* sb_cur = sB + st * 8192;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t a[4], b_cur[4], b_nxt[4];
      const int a_row = warp_m * 16 + (lane & 15);
      const int a_c16 = (lane >> 4) + 2 * kk;
      const int b_c16 = ((lane >> 3) & 1) + 2 * kk;
      const int b_row_base = warp_n * 64 + ((lane >> 4) * 8) + (lane & 7);
      ldsm_x4(a, sa_cur + a_row * 64 + swizzle_c16_4(a_row, a_c16) * 16);
      ldsm_x4(b_cur, sb_cur + b_row_base * 64 + swizzle_c16_4(b_row_base, b_c16) * 16);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        if (nt < 3) {
          const int brn = b_row_base + (nt + 1) * 16;
          ldsm_x4(b_nxt, sb_cur + brn * 64 + swizzle_c16_4(brn, b_c16) * 16);
        }
        mma_s8(acc_blk[2 * nt], a, b_cur[0], b_cur[1]);
        mma_s8(acc_blk[2 * nt + 1], a, b_cur[2], b_cur[3]);
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if ((kt & 3) == 3) {
      const int grp = kt >> 2;
      const float hs0 = v0_ok
                            ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r0) * n_grp + grp)
                            : 0.0f;
      const float hs1 = v1_ok
                            ? __ldg(H_scales_grp256 + static_cast<int64_t>(m0 + r1) * n_grp + grp)
                            : 0.0f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        facc[nt][0] = fmaf(static_cast<float>(acc_blk[nt][0]), hs0, facc[nt][0]);
        facc[nt][1] = fmaf(static_cast<float>(acc_blk[nt][1]), hs0, facc[nt][1]);
        facc[nt][2] = fmaf(static_cast<float>(acc_blk[nt][2]), hs1, facc[nt][2]);
        facc[nt][3] = fmaf(static_cast<float>(acc_blk[nt][3]), hs1, facc[nt][3]);
        acc_blk[nt][0] = 0;
        acc_blk[nt][1] = 0;
        acc_blk[nt][2] = 0;
        acc_blk[nt][3] = 0;
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue: multiply facc by per-channel W_dn_sc (+ optional weighted FP32 scatter-add).
  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_ptr = W_dn_sc + src_e * D_out + n_blk_base;
  if constexpr (kScatter) {
    float* Out_f32 = reinterpret_cast<float*>(Out_ptr);
    const int tok_off = (Tok_off_gpu_opt != nullptr) ? __ldg(Tok_off_gpu_opt) : 0;
    const int32_t tok0 =
        v0_ok ? __ldg(Tok_idx_i32_opt + static_cast<int64_t>(tok_off) + m0 + r0) : 0;
    const int32_t tok1 =
        v1_ok ? __ldg(Tok_idx_i32_opt + static_cast<int64_t>(tok_off) + m0 + r1) : 0;
    const float wt0 =
        v0_ok ? __ldg(Wts_f32_opt + static_cast<int64_t>(tok_off) + m0 + r0) : 0.0f;
    const float wt1 =
        v1_ok ? __ldg(Wts_f32_opt + static_cast<int64_t>(tok_off) + m0 + r1) : 0.0f;
    const int64_t row0_off = static_cast<int64_t>(tok0) * dst_row_stride;
    const int64_t row1_off = static_cast<int64_t>(tok1) * dst_row_stride;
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
          atomicAdd(Out_f32 + row0_off + col, facc[idx][0] * w0 * wt0);
          atomicAdd(Out_f32 + row0_off + col + 1, facc[idx][1] * w1 * wt0);
        }
        if (v1_ok) {
          atomicAdd(Out_f32 + row1_off + col, facc[idx][2] * w0 * wt1);
          atomicAdd(Out_f32 + row1_off + col + 1, facc[idx][3] * w1 * wt1);
        }
      }
    }
  } else {
    uint16_t* Out_bf16 = reinterpret_cast<uint16_t*>(Out_ptr);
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
              pack_bf16x2_rn(facc[idx][0] * w0, facc[idx][1] * w1);
        }
        if (v1_ok) {
          *reinterpret_cast<uint32_t*>(Out_bf16 + static_cast<int64_t>(m0 + r1) * D_out + col) =
              pack_bf16x2_rn(facc[idx][2] * w0, facc[idx][3] * w1);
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
  } else if (D == 6144) {
    k_sm80_fwht256_to_i8_d6144<<<M, 256, 0, st>>>(in_bf16, out_i8, scales_f32, M, in_row_stride);
  } else if (D == 8192) {
    k_sm80_fwht256_to_i8_d8192<<<M, 256, 0, st>>>(in_bf16, out_i8, scales_f32, M, in_row_stride);
  } else {
    k_sm80_fwht256_to_i8_generic<<<M, 256, 0, st>>>(in_bf16, out_i8, scales_f32, M, D, in_row_stride);
  }
}

// =========================================================================
// 11c. v0.4.1 Track D1-v3.1: Zero-Regression Champion-Tile Per-Token MoE
//      (a) Inline indirect gather + in-SMEM sGate overwrite + 100%-coalesced
//          uint4 (256-byte half-warp bursts) writeback to Tmp_h_bf16.
//      BM=128, BN=128, BK=64, 4x2 warps, 3-stage 1-sync cp.async,
//      80 KiB SMEM -> 2 CTAs/SM, <=128 regs, 0 spill.
// =========================================================================
template <bool kIndirect>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_i8_v31(
    const int8_t* __restrict__ Head_x_i8,
    const float* __restrict__ Head_x_scales,
    const int32_t* __restrict__ Tok_idx_i32_opt,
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
  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard

  // pass=0: Gate [n_blk*128..+127] -> sGate; pass=1: Up -> SwiGLU7 -> sGate -> coalesced uint4 Out_h_bf16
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
        const int64_t src_row =
            ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                            : static_cast<int64_t>(m0 + row))
               : 0;
        cp_async16(sa + row * 64 + swz * 16,
                   ok ? (Head_x_i8 + src_row * D_in + kt0 * 64 + c16 * 16) : Head_x_i8, ok);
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
          const int64_t src_row =
              ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                              : static_cast<int64_t>(m0 + row))
                 : 0;
          cp_async16(sa_p + row * 64 + swz * 16,
                     ok ? (Head_x_i8 + src_row * D_in + pf * 64 + c16 * 16) : Head_x_i8, ok);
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
      const int64_t src_r0 =
          v0_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r0))
                             : static_cast<int64_t>(m0 + r0))
                : 0;
      const int64_t src_r1 =
          v1_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r1))
                             : static_cast<int64_t>(m0 + r1))
                : 0;
      const float xs0 = v0_ok ? __ldg(Head_x_scales + src_r0) : 0.0f;
      const float xs1 = v1_ok ? __ldg(Head_x_scales + src_r1) : 0.0f;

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
            *reinterpret_cast<uint32_t*>(sGate + g_off0) = out0;
            *reinterpret_cast<uint32_t*>(sGate + g_off1) = out1;
          }
        }
      }
    }
    if (pass == 0) {
      __syncthreads();
    } else {
      __syncthreads();
      const int c16 = tid & 15;     // 0..15 -> 8 bf16 = 16 bytes
      const int r_base = tid >> 4;  // 0..15
      const int g_col_base = n_blk * 128 + c16 * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int row = r_base + k * 16;
        if (m0 + row < row_end) {
          *reinterpret_cast<uint4*>(
              Out_h_bf16 + static_cast<int64_t>(m0 + row) * D_exp + g_col_base) =
              *reinterpret_cast<const uint4*>(sGate + row * 128 + c16 * 8);
        }
      }
    }
  }
}

// =========================================================================
// 11d. v0.4.1 Track D1-v3.1: Per-Token W_down + SMEM-staged Warp-Per-Row
//      128-byte Coalesced FP32 atomicAdd Epilogue (or coalesced BF16 store).
//      BM=64, BN=256, BK=64, 2x4 warps, 3-stage 1-sync cp.async,
//      60 KiB SMEM -> 2 CTAs/SM, <=128 regs, 0 spill. Splits BM=128 tiles
//      on the fly via sub_m = 0..1.
// =========================================================================
template <bool kScatter>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_down_scatter_i8_64x256_pertok(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales,
    const int8_t* __restrict__ W_dn_i8,
    const float* __restrict__ W_dn_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const float* __restrict__ Wts_f32_opt,
    void* __restrict__ Out_ptr,
    int64_t dst_row_stride,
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

  // Epilogue: all warps must finish reading sA/sB before aliasing smem for sOut.
  __syncthreads();
  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_ptr = W_dn_sc + src_e * D_out + n_blk_base;
  if constexpr (kScatter) {
    float* Out_f32 = reinterpret_cast<float*>(Out_ptr);
    float* sOut = reinterpret_cast<float*>(smem);  // 32 * 264 * 4 = 33792 B <= 61440 B
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      if (mt > 0) __syncthreads();
      const int r0 = warp_m * 32 + mt * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0_ok = (m0 + r0) < row_end;
      const bool v1_ok = (m0 + r1) < row_end;
      const float hs0 =
          v0_ok ? (__ldg(H_scales + m0 + r0) * __ldg(Wts_f32_opt + m0 + r0)) : 0.0f;
      const float hs1 =
          v1_ok ? (__ldg(H_scales + m0 + r1) * __ldg(Wts_f32_opt + m0 + r1)) : 0.0f;
      const int sr0 = warp_m * 16 + groupID;
      const int sr1 = sr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int idx = 2 * nt + t;
          const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
          const float w0 = __ldg(wsc_ptr + col_w);
          const float w1 = __ldg(wsc_ptr + col_w + 1);
          sOut[sr0 * 264 + col_w] = static_cast<float>(acc[mt][idx][0]) * hs0 * w0;
          sOut[sr0 * 264 + col_w + 1] = static_cast<float>(acc[mt][idx][1]) * hs0 * w1;
          sOut[sr1 * 264 + col_w] = static_cast<float>(acc[mt][idx][2]) * hs1 * w0;
          sOut[sr1 * 264 + col_w + 1] = static_cast<float>(acc[mt][idx][3]) * hs1 * w1;
        }
      }
      __syncthreads();
#pragma unroll
      for (int r_step = 0; r_step < 4; ++r_step) {
        const int sr = warp * 4 + r_step;  // 0..31
        const int tile_row = ((sr >> 4) << 5) + (mt << 4) + (sr & 15);
        if (m0 + tile_row < row_end) {
          const int64_t dst_tok = static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + tile_row));
          float* dst_row = Out_f32 + dst_tok * dst_row_stride + n_blk_base;
          const float* src_row = sOut + sr * 264;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c = i * 32 + lane;
            atomicAdd(dst_row + c, src_row[c]);
          }
        }
      }
    }
  } else {
    uint16_t* Out_bf16 = reinterpret_cast<uint16_t*>(Out_ptr);
    uint16_t* sOut16 = reinterpret_cast<uint16_t*>(smem);  // 32 * 256 * 2 = 16384 B <= 61440 B
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      if (mt > 0) __syncthreads();
      const int r0 = warp_m * 32 + mt * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0_ok = (m0 + r0) < row_end;
      const bool v1_ok = (m0 + r1) < row_end;
      const float hs0 = v0_ok ? __ldg(H_scales + m0 + r0) : 0.0f;
      const float hs1 = v1_ok ? __ldg(H_scales + m0 + r1) : 0.0f;
      const int sr0 = warp_m * 16 + groupID;
      const int sr1 = sr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int idx = 2 * nt + t;
          const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
          const float w0 = __ldg(wsc_ptr + col_w);
          const float w1 = __ldg(wsc_ptr + col_w + 1);
          *reinterpret_cast<uint32_t*>(sOut16 + sr0 * 256 + col_w) =
              pack_bf16x2_rn(static_cast<float>(acc[mt][idx][0]) * hs0 * w0,
                             static_cast<float>(acc[mt][idx][1]) * hs0 * w1);
          *reinterpret_cast<uint32_t*>(sOut16 + sr1 * 256 + col_w) =
              pack_bf16x2_rn(static_cast<float>(acc[mt][idx][2]) * hs1 * w0,
                             static_cast<float>(acc[mt][idx][3]) * hs1 * w1);
        }
      }
      __syncthreads();
#pragma unroll
      for (int r_step = 0; r_step < 4; ++r_step) {
        const int sr = warp * 4 + r_step;  // 0..31
        const int tile_row = ((sr >> 4) << 5) + (mt << 4) + (sr & 15);
        if (m0 + tile_row < row_end) {
          *reinterpret_cast<uint4*>(Out_bf16 + static_cast<int64_t>(m0 + tile_row) * D_out +
                                    n_blk_base + lane * 8) =
              *reinterpret_cast<const uint4*>(sOut16 + sr * 256 + lane * 8);
        }
      }
    }
  }
}

// =========================================================================
// 12. v0.5 Track E2: Half-Traffic INT8 Staging + 1-Pass sim64 + INT8 FWHT
// =========================================================================
template <bool kIndirect>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_i8_v32(
    const int8_t* __restrict__ Head_x_i8,
    const float* __restrict__ Head_x_scales,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const int8_t* __restrict__ W_gu_i8,
    const float* __restrict__ W_gu_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    int8_t* __restrict__ Tmp_h_i8,
    __half* __restrict__ Tmp_h_sc_f16,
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
  if (m0 >= row_end) return;
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard

  // pass=0: Gate [n_blk*128..+127] -> sGate; pass=1: Up -> SwiGLU7 -> sGate -> INT8 Tmp_h_i8 + fp16 scales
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
        const int64_t src_row =
            ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                            : static_cast<int64_t>(m0 + row))
               : 0;
        cp_async16(sa + row * 64 + swz * 16,
                   ok ? (Head_x_i8 + src_row * D_in + kt0 * 64 + c16 * 16) : Head_x_i8, ok);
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
          const int64_t src_row =
              ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                              : static_cast<int64_t>(m0 + row))
                 : 0;
          cp_async16(sa_p + row * 64 + swz * 16,
                     ok ? (Head_x_i8 + src_row * D_in + pf * 64 + c16 * 16) : Head_x_i8, ok);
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
      const int64_t src_r0 =
          v0_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r0))
                             : static_cast<int64_t>(m0 + r0))
                : 0;
      const int64_t src_r1 =
          v1_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r1))
                             : static_cast<int64_t>(m0 + r1))
                : 0;
      const float xs0 = v0_ok ? __ldg(Head_x_scales + src_r0) : 0.0f;
      const float xs1 = v1_ok ? __ldg(Head_x_scales + src_r1) : 0.0f;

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
            *reinterpret_cast<uint32_t*>(sGate + g_off0) = out0;
            *reinterpret_cast<uint32_t*>(sGate + g_off1) = out1;
          }
        }
      }
    }
    if (pass == 0) {
      __syncthreads();
    } else {
      __syncthreads();
      // 8 warps x 16 rows = 128 rows; 32 lanes x 4 bf16 = 128 cols of sGate.
      // Quantize to INT8 + 1 fp16 scale per 128 cols (Tmp_h_sc_f16 [M, D_exp/128]).
#pragma unroll 1
      for (int k = 0; k < 16; ++k) {
        const int row = warp * 16 + k;
        const uint2 v = reinterpret_cast<const uint2*>(sGate + row * 128)[lane];
        const float f0 = __uint_as_float(v.x << 16);
        const float f1 = __uint_as_float(v.x & 0xFFFF0000u);
        const float f2 = __uint_as_float(v.y << 16);
        const float f3 = __uint_as_float(v.y & 0xFFFF0000u);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float sc_f = fminf(fmaxf(amax / 127.0f, 5.9604645e-8f), 65504.0f);
        const __half sc_h = __float2half_rn(sc_f);
        const float sc_dec = __half2float(sc_h);
        const float inv_sc = (sc_dec > 0.0f) ? (1.0f / sc_dec) : 0.0f;
        const uint32_t q4 = pack_s8x4(float_to_s8_rn(f0 * inv_sc), float_to_s8_rn(f1 * inv_sc),
                                      float_to_s8_rn(f2 * inv_sc), float_to_s8_rn(f3 * inv_sc));
        if (m0 + row < row_end) {
          reinterpret_cast<uint32_t*>(
              Tmp_h_i8 + static_cast<int64_t>(m0 + row) * D_exp + n_blk * 128)[lane] = q4;
          if (lane == 0) {
            Tmp_h_sc_f16[static_cast<int64_t>(m0 + row) * (D_exp >> 7) + n_blk] = sc_h;
          }
        }
      }
    }
  }
}

// =========================================================================
// 12a. v0.5 Track E2: 1-Pass Simultaneous Gate+Up BM=128, BN=64+64, BK=64
//      3-stage 1-sync cp.async, 48 KiB SMEM -> 2 CTAs/SM, <=128 regs, 0 spill.
//      In-register FP32 SwiGLU7 (no BF16 gate truncation), sA reused as sOut
//      (16 KiB), half-warp 64-col INT8 quant + fp16 scale per 64 cols.
// =========================================================================
__device__ __forceinline__ float i8_byte_to_f32(uint32_t w, int b, float sc) {
  const uint32_t u = (w >> (8 * b)) & 0xFFu;
  const int v = (u & 0x80u) ? (static_cast<int>(u) - 256) : static_cast<int>(u);
  return static_cast<float>(v) * sc;
}

template <bool kIndirect>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_i8_sim64(
    const int8_t* __restrict__ Head_x_i8,
    const float* __restrict__ Head_x_scales,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const int8_t* __restrict__ W_gu_i8,
    const float* __restrict__ W_gu_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    int8_t* __restrict__ Tmp_h_i8,
    __half* __restrict__ Tmp_h_sc_f16,
    int D_in, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);          // 3 * 8192 = 24576 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 24576);  // 3 * 8192 = 24576 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (32 rows = 2 M-tiles each)
  const int warp_n = warp & 1;   // 0..1 (32 gate cols + 32 up cols each)

  // 2D G=8 L2-swizzle: bijection over [0, num_tiles) x [0, num_nblk).
  // All num_nblk N-blocks share A; 8 consecutive M-tiles share W_gu in L2.
  const int num_nblk = D_exp >> 6;
  const int total_grp_ctas = num_nblk << 3;  // 8 M-tiles per L2 group
  const int gm = blockIdx.x / total_grp_ctas;
  const int gm_start = gm << 3;
  const int gm_len = (num_tiles - gm_start < 8) ? (num_tiles - gm_start) : 8;
  const int rem = blockIdx.x - gm * total_grp_ctas;
  const int n_blk = rem / gm_len;
  const int tile_id = gm_start + (rem - n_blk * gm_len);

  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  if (m0 >= row_end) return;
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard

  int32_t acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
    }
  }

  // Preload K-tiles 0 and 1 into stages 0 and 1.
  // sB row r in 0..127 maps to: half_n = r>>6 (col half 0/1),
  // is_up = (r>>5)&1 (Gate/Up), r32 = r&31, w_row = is_up*D_exp + n_blk*64 + half_n*32 + r32.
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
      const int64_t src_row =
          ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                          : static_cast<int64_t>(m0 + row))
             : 0;
      cp_async16(sa + row * 64 + swz * 16,
                 ok ? (Head_x_i8 + src_row * D_in + kt0 * 64 + c16 * 16) : Head_x_i8, ok);
      const int half_n = row >> 6;
      const int is_up = (row >> 5) & 1;
      const int r32 = row & 31;
      const int w_row = is_up * D_exp + n_blk * 64 + half_n * 32 + r32;
      cp_async16(sb + row * 64 + swz * 16,
                 W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row) * D_in +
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
        const int64_t src_row =
            ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                            : static_cast<int64_t>(m0 + row))
               : 0;
        cp_async16(sa_p + row * 64 + swz * 16,
                   ok ? (Head_x_i8 + src_row * D_in + pf * 64 + c16 * 16) : Head_x_i8, ok);
        const int half_n = row >> 6;
        const int is_up = (row >> 5) & 1;
        const int r32 = row & 31;
        const int w_row = is_up * D_exp + n_blk * 64 + half_n * 32 + r32;
        cp_async16(sb_p + row * 64 + swz * 16,
                   W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row) * D_in +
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

  // sA (24 KiB) is now free: reuse first 18 KiB as sOut [128, 72] bf16 (padded stride).
  __syncthreads();
  uint16_t* sOut = reinterpret_cast<uint16_t*>(smem);

  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_g = W_gu_sc + src_e * (2 * D_exp) + n_blk * 64;
  const float* wsc_u = wsc_g + D_exp;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = warp_m * 32 + mt * 16 + groupID;
    const int r1 = r0 + 8;
    const bool v0_ok = (m0 + r0) < row_end;
    const bool v1_ok = (m0 + r1) < row_end;
    const int64_t src_r0 =
        v0_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r0))
                           : static_cast<int64_t>(m0 + r0))
              : 0;
    const int64_t src_r1 =
        v1_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r1))
                           : static_cast<int64_t>(m0 + r1))
              : 0;
    const float xs0 = v0_ok ? __ldg(Head_x_scales + src_r0) : 0.0f;
    const float xs1 = v1_ok ? __ldg(Head_x_scales + src_r1) : 0.0f;

#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
      const int nt = idx >> 1;
      const int t = idx & 1;
      const int col_w = warp_n * 32 + nt * 16 + t * 8 + 2 * tid_in_group;
      const float wg0 = __ldg(wsc_g + col_w);
      const float wg1 = __ldg(wsc_g + col_w + 1);
      const float wu0 = __ldg(wsc_u + col_w);
      const float wu1 = __ldg(wsc_u + col_w + 1);
      const float g0 = static_cast<float>(acc[mt][idx][0]) * xs0 * wg0;
      const float g1 = static_cast<float>(acc[mt][idx][1]) * xs0 * wg1;
      const float g2 = static_cast<float>(acc[mt][idx][2]) * xs1 * wg0;
      const float g3 = static_cast<float>(acc[mt][idx][3]) * xs1 * wg1;
      const float u0 = static_cast<float>(acc[mt][idx + 4][0]) * xs0 * wu0;
      const float u1 = static_cast<float>(acc[mt][idx + 4][1]) * xs0 * wu1;
      const float u2 = static_cast<float>(acc[mt][idx + 4][2]) * xs1 * wu0;
      const float u3 = static_cast<float>(acc[mt][idx + 4][3]) * xs1 * wu1;
      *reinterpret_cast<uint32_t*>(sOut + r0 * 72 + col_w) =
          pack_bf16x2_rn(swiglu7_f32(g0, u0), swiglu7_f32(g1, u1));
      *reinterpret_cast<uint32_t*>(sOut + r1 * 72 + col_w) =
          pack_bf16x2_rn(swiglu7_f32(g2, u2), swiglu7_f32(g3, u3));
    }
  }
  __syncthreads();

  // Half-warp per row: 16 lanes x 4 bf16 = 64 cols; 16 rows/pass x 8 passes = 128 rows.
  const int hlane = tid & 15;
  const int hwarp = tid >> 4;  // 0..15
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const int row = k * 16 + hwarp;
    const uint2 v = reinterpret_cast<const uint2*>(sOut + row * 72)[hlane];
    const float f0 = __uint_as_float(v.x << 16);
    const float f1 = __uint_as_float(v.x & 0xFFFF0000u);
    const float f2 = __uint_as_float(v.y << 16);
    const float f3 = __uint_as_float(v.y & 0xFFFF0000u);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc_f = fminf(fmaxf(amax / 127.0f, 5.9604645e-8f), 65504.0f);
    const __half sc_h = __float2half_rn(sc_f);
    const float sc_dec = __half2float(sc_h);
    const float inv_sc = (sc_dec > 0.0f) ? (1.0f / sc_dec) : 0.0f;
    const uint32_t q4 = pack_s8x4(float_to_s8_rn(f0 * inv_sc), float_to_s8_rn(f1 * inv_sc),
                                  float_to_s8_rn(f2 * inv_sc), float_to_s8_rn(f3 * inv_sc));
    if (m0 + row < row_end) {
      reinterpret_cast<uint32_t*>(
          Tmp_h_i8 + static_cast<int64_t>(m0 + row) * D_exp + n_blk * 64 + hlane * 4)[0] = q4;
      if (hlane == 0) {
        Tmp_h_sc_f16[static_cast<int64_t>(m0 + row) * (D_exp >> 6) + n_blk] = sc_h;
      }
    }
  }
}

// =========================================================================
// 12a2. v0.5 Track E2: 1-Pass sim64 BF16 Epilogue + 2D G=8 L2-Swizzle
//       Same 48 KiB SMEM / 3-stage 1-sync cp.async mainloop as sim64, but
//       writes 4 coalesced uint4 (STG.128) BF16 stores per thread directly
//       to Tmp_h_bf16 (no INT8 quant epilogue), then FWHT-256 quantizes.
// =========================================================================
template <bool kIndirect>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_i8_sim64_bf16(
    const int8_t* __restrict__ Head_x_i8,
    const float* __restrict__ Head_x_scales,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const int8_t* __restrict__ W_gu_i8,
    const float* __restrict__ W_gu_sc,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    uint16_t* __restrict__ Out_h_bf16,
    int D_in, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);          // 3 * 8192 = 24576 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 24576);  // 3 * 8192 = 24576 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (32 rows = 2 M-tiles each)
  const int warp_n = warp & 1;   // 0..1 (32 gate cols + 32 up cols each)

  // 2D G=8 L2-swizzle: bijection over [0, num_tiles) x [0, num_nblk).
  // All num_nblk N-blocks share A; 8 consecutive M-tiles share W_gu in L2.
  const int num_nblk = D_exp >> 6;
  const int total_grp_ctas = num_nblk << 3;  // 8 M-tiles per L2 group
  const int gm = blockIdx.x / total_grp_ctas;
  const int gm_start = gm << 3;
  const int gm_len = (num_tiles - gm_start < 8) ? (num_tiles - gm_start) : 8;
  const int rem = blockIdx.x - gm * total_grp_ctas;
  const int n_blk = rem / gm_len;
  const int tile_id = gm_start + (rem - n_blk * gm_len);

  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  if (m0 >= row_end) return;
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard

  int32_t acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
    }
  }

  // Preload K-tiles 0 and 1 into stages 0 and 1.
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
      const int64_t src_row =
          ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                          : static_cast<int64_t>(m0 + row))
             : 0;
      cp_async16(sa + row * 64 + swz * 16,
                 ok ? (Head_x_i8 + src_row * D_in + kt0 * 64 + c16 * 16) : Head_x_i8, ok);
      const int half_n = row >> 6;
      const int is_up = (row >> 5) & 1;
      const int r32 = row & 31;
      const int w_row = is_up * D_exp + n_blk * 64 + half_n * 32 + r32;
      cp_async16(sb + row * 64 + swz * 16,
                 W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row) * D_in +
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
        const int64_t src_row =
            ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                            : static_cast<int64_t>(m0 + row))
               : 0;
        cp_async16(sa_p + row * 64 + swz * 16,
                   ok ? (Head_x_i8 + src_row * D_in + pf * 64 + c16 * 16) : Head_x_i8, ok);
        const int half_n = row >> 6;
        const int is_up = (row >> 5) & 1;
        const int r32 = row & 31;
        const int w_row = is_up * D_exp + n_blk * 64 + half_n * 32 + r32;
        cp_async16(sb_p + row * 64 + swz * 16,
                   W_gu_i8 + (static_cast<int64_t>(local_e) * (2 * D_exp) + w_row) * D_in +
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

  // sA (24 KiB) is now free: reuse first 18 KiB as sOut [128, 72] bf16 (padded stride).
  __syncthreads();
  uint16_t* sOut = reinterpret_cast<uint16_t*>(smem);

  const int64_t src_e = __ldg(E_ids + local_e);
  const float* wsc_g = W_gu_sc + src_e * (2 * D_exp) + n_blk * 64;
  const float* wsc_u = wsc_g + D_exp;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = warp_m * 32 + mt * 16 + groupID;
    const int r1 = r0 + 8;
    const bool v0_ok = (m0 + r0) < row_end;
    const bool v1_ok = (m0 + r1) < row_end;
    const int64_t src_r0 =
        v0_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r0))
                           : static_cast<int64_t>(m0 + r0))
              : 0;
    const int64_t src_r1 =
        v1_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r1))
                           : static_cast<int64_t>(m0 + r1))
              : 0;
    const float xs0 = v0_ok ? __ldg(Head_x_scales + src_r0) : 0.0f;
    const float xs1 = v1_ok ? __ldg(Head_x_scales + src_r1) : 0.0f;

#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
      const int nt = idx >> 1;
      const int t = idx & 1;
      const int col_w = warp_n * 32 + nt * 16 + t * 8 + 2 * tid_in_group;
      const float wg0 = __ldg(wsc_g + col_w);
      const float wg1 = __ldg(wsc_g + col_w + 1);
      const float wu0 = __ldg(wsc_u + col_w);
      const float wu1 = __ldg(wsc_u + col_w + 1);
      const float g0 = static_cast<float>(acc[mt][idx][0]) * xs0 * wg0;
      const float g1 = static_cast<float>(acc[mt][idx][1]) * xs0 * wg1;
      const float g2 = static_cast<float>(acc[mt][idx][2]) * xs1 * wg0;
      const float g3 = static_cast<float>(acc[mt][idx][3]) * xs1 * wg1;
      const float u0 = static_cast<float>(acc[mt][idx + 4][0]) * xs0 * wu0;
      const float u1 = static_cast<float>(acc[mt][idx + 4][1]) * xs0 * wu1;
      const float u2 = static_cast<float>(acc[mt][idx + 4][2]) * xs1 * wu0;
      const float u3 = static_cast<float>(acc[mt][idx + 4][3]) * xs1 * wu1;
      *reinterpret_cast<uint32_t*>(sOut + r0 * 72 + col_w) =
          pack_bf16x2_rn(swiglu7_f32(g0, u0), swiglu7_f32(g1, u1));
      *reinterpret_cast<uint32_t*>(sOut + r1 * 72 + col_w) =
          pack_bf16x2_rn(swiglu7_f32(g2, u2), swiglu7_f32(g3, u3));
    }
  }
  __syncthreads();

  // Coalesced uint4 (STG.128): 8 BF16 = 16 B/thread, 8 threads = 64 cols = 128 B line.
  const int c8 = tid & 7;        // 0..7 -> 8 bf16 = 16 B -> 64 cols
  const int r_base = tid >> 3;   // 0..31 -> 32 rows/pass
  const int g_col_base = n_blk * 64 + c8 * 8;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int row = r_base + k * 32;
    if (m0 + row < row_end) {
      *reinterpret_cast<uint4*>(
          Out_h_bf16 + static_cast<int64_t>(m0 + row) * D_exp + g_col_base) =
          *reinterpret_cast<const uint4*>(sOut + row * 72 + c8 * 8);
    }
  }
}

// =========================================================================
// 12b. v0.5 Track E2: INT8 Tmp_h -> FWHT-256 -> per-token [M] INT8 + FP32 scales
//      kScPer256 = 2 (mode 0, 128-col fp16 scales) or 4 (mode 1, 64-col fp16 scales).
// =========================================================================
template <int kScPer256>
__global__ void __launch_bounds__(256) k_sm80_fwht256_i8_to_i8_d2048(
    const int8_t* __restrict__ In_i8,
    const __half* __restrict__ In_sc_f16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int warp = threadIdx.x >> 5;   // 0..7 (8 blocks of 256 = 2048)
  const int lane = threadIdx.x & 31;
  const int sub = (kScPer256 == 2) ? (lane >> 4) : (lane >> 3);
  const int sc_stride = (kScPer256 == 2) ? 16 : 32;  // 2048 / 128 or 2048 / 64
  const float sc = __half2float(__ldg(In_sc_f16 + static_cast<int64_t>(row) * sc_stride +
                                      warp * kScPer256 + sub));

  const uint2 v = *reinterpret_cast<const uint2*>(
      In_i8 + static_cast<int64_t>(row) * 2048 + warp * 256 + lane * 8);
  float x[8];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      x[4 * j + b] = i8_byte_to_f32((j == 0) ? v.x : v.y, b, sc);
    }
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

template <int kScPer256>
__global__ void __launch_bounds__(256) k_sm80_fwht256_i8_to_i8_generic(
    const int8_t* __restrict__ In_i8,
    const __half* __restrict__ In_sc_f16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int M, int D) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  if (row >= M) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_grp = D >> 8;
  const int sc_stride = (D >> 8) * kScPer256;
  const int sub = (kScPer256 == 2) ? (lane >> 4) : (lane >> 3);

  // Pass 1: find row max after FWHT-256
  float wmax = 0.0f;
  for (int g = warp; g < n_grp; g += 8) {
    const uint2 v = *reinterpret_cast<const uint2*>(
        In_i8 + static_cast<int64_t>(row) * D + g * 256 + lane * 8);
    const float sc = __half2float(__ldg(In_sc_f16 + static_cast<int64_t>(row) * sc_stride +
                                        g * kScPer256 + sub));
    float x[8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        x[4 * j + b] = i8_byte_to_f32((j == 0) ? v.x : v.y, b, sc);
      }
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
    const uint2 v = *reinterpret_cast<const uint2*>(
        In_i8 + static_cast<int64_t>(row) * D + g * 256 + lane * 8);
    const float sc = __half2float(__ldg(In_sc_f16 + static_cast<int64_t>(row) * sc_stride +
                                        g * kScPer256 + sub));
    float x[8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        x[4 * j + b] = i8_byte_to_f32((j == 0) ? v.x : v.y, b, sc);
      }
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
// 13. v0.6 Track F3: On-The-Fly W4A8->INT8 (zero-XU magic-FADD) Gate+Up+SwiGLU7
//     1-pass simultaneous Gate+Up sim64 BF16 epilogue + 2D G=8 L2-swizzle.
//     BM=128, BN=64+64, BK=64, 4x2 warps, 3-stage cp.async, 48 KiB SMEM,
//     2 CTAs/SM, <=128 regs, 0 spill. Reads W_gu_q/sr directly via E_ids[local_e].
// =========================================================================
template <bool kIndirect>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_gate_up_swiglu_w4_sim64(
    const int8_t* __restrict__ Head_x_i8,
    const float* __restrict__ Head_x_scales,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const uint8_t* __restrict__ W_gu_q,
    const uint8_t* __restrict__ W_gu_sr,
    const float* __restrict__ W_gu_sc,
    const float* __restrict__ W_gu_cb,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    uint16_t* __restrict__ Out_h_bf16,
    int D_in, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);          // 3 * 8192 = 24576 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 24576);  // 3 * 8192 = 24576 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float cb_val = __ldg(W_gu_cb + (lane & 15));
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp >> 1;  // 0..3 (32 rows = 2 M-tiles each)
  const int warp_n = warp & 1;   // 0..1 (32 gate cols + 32 up cols each)

  // 2D G=8 L2-swizzle bijection over [0, num_tiles) x [0, num_nblk).
  const int num_nblk = D_exp >> 6;
  const int total_grp_ctas = num_nblk << 3;
  const int gm = blockIdx.x / total_grp_ctas;
  const int gm_start = gm << 3;
  const int gm_len = (num_tiles - gm_start < 8) ? (num_tiles - gm_start) : 8;
  const int rem = blockIdx.x - gm * total_grp_ctas;
  const int n_blk = rem / gm_len;
  const int tile_id = gm_start + (rem - n_blk * gm_len);

  const int m0 = __ldg(Tile_table + tile_id * 3 + 0);
  const int row_end = __ldg(Tile_table + tile_id * 3 + 1);
  if (m0 >= row_end) return;
  const int local_e = __ldg(Tile_table + tile_id * 3 + 2);
  const int64_t src_e = __ldg(E_ids + local_e);
  const int total_k_tiles = D_in >> 6;  // >= 2 guaranteed by host guard

  const int64_t q_stride = D_in >> 1;
  const int64_t sr_stride = D_in >> 4;
  const int b_row = tid >> 1;    // 0..127
  const int b_half = tid & 1;    // 0 -> groups 0,1; 1 -> groups 2,3
  const int half_n = b_row >> 6;
  const int is_up = (b_row >> 5) & 1;
  const int r32 = b_row & 31;
  const int w_row = is_up * D_exp + n_blk * 64 + half_n * 32 + r32;
  const uint8_t* wq_row =
      W_gu_q + (src_e * (2 * D_exp) + w_row) * q_stride + b_half * 16;
  const uint8_t* wsr_row =
      W_gu_sr + (src_e * (2 * D_exp) + w_row) * sr_stride + b_half * 2;
  const int b_swz0 = swizzle_c16_4(b_row, b_half * 2);
  const int b_swz1 = swizzle_c16_4(b_row, b_half * 2 + 1);

  int32_t acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
    }
  }

  // Preload K-tiles 0 and 1: sA via cp.async, sB via __ldg + magic-FADD unpack.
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
      const int64_t src_row =
          ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                          : static_cast<int64_t>(m0 + row))
             : 0;
      cp_async16(sa + row * 64 + swz * 16,
                 ok ? (Head_x_i8 + src_row * D_in + kt0 * 64 + c16 * 16) : Head_x_i8, ok);
    }
    cp_commit();
    const uint4 q16 = __ldg(reinterpret_cast<const uint4*>(wq_row + kt0 * 32));
    const uint16_t sr2 = __ldg(reinterpret_cast<const uint16_t*>(wsr_row + kt0 * 4));
    const float sr_lo = e4m3_to_f32_alu(sr2 & 0xFFu);
    const float sr_hi = e4m3_to_f32_alu((sr2 >> 8) & 0xFFu);
    const uint4 p0 = unpack_w4a8_grp16_fadd(make_uint2(q16.x, q16.y), sr_lo, cb_val);
    const uint4 p1 = unpack_w4a8_grp16_fadd(make_uint2(q16.z, q16.w), sr_hi, cb_val);
    *reinterpret_cast<uint4*>(sb + b_row * 64 + b_swz0 * 16) = p0;
    *reinterpret_cast<uint4*>(sb + b_row * 64 + b_swz1 * 16) = p1;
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
    uint4 q16_pf{};
    uint16_t sr2_pf = 0;
    if (pf < total_k_tiles) {
      int8_t* sa_p = sA + pst * 8192;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = (c * 256 + tid) >> 2;
        const int c16 = tid & 3;
        const int swz = swizzle_c16_4(row, c16);
        const bool ok = (m0 + row) < row_end;
        const int64_t src_row =
            ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + row))
                            : static_cast<int64_t>(m0 + row))
               : 0;
        cp_async16(sa_p + row * 64 + swz * 16,
                   ok ? (Head_x_i8 + src_row * D_in + pf * 64 + c16 * 16) : Head_x_i8, ok);
      }
      cp_commit();
      q16_pf = __ldg(reinterpret_cast<const uint4*>(wq_row + pf * 32));
      sr2_pf = __ldg(reinterpret_cast<const uint16_t*>(wsr_row + pf * 4));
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
        if (kk == 1 && nt == 1 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 8192;
          const uint4 p0 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_pf.x, q16_pf.y), e4m3_to_f32_alu(sr2_pf & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row * 64 + b_swz0 * 16) = p0;
        }
        if (kk == 1 && nt == 3 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 8192;
          const uint4 p1 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_pf.z, q16_pf.w), e4m3_to_f32_alu((sr2_pf >> 8) & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row * 64 + b_swz1 * 16) = p1;
        }
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // sA (24 KiB) is now free: reuse first 18 KiB as sOut [128, 72] bf16 (padded stride).
  __syncthreads();
  uint16_t* sOut = reinterpret_cast<uint16_t*>(smem);

  const float* wsc_g = W_gu_sc + src_e * (2 * D_exp) + n_blk * 64;
  const float* wsc_u = wsc_g + D_exp;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = warp_m * 32 + mt * 16 + groupID;
    const int r1 = r0 + 8;
    const bool v0_ok = (m0 + r0) < row_end;
    const bool v1_ok = (m0 + r1) < row_end;
    const int64_t src_r0 =
        v0_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r0))
                           : static_cast<int64_t>(m0 + r0))
              : 0;
    const int64_t src_r1 =
        v1_ok ? (kIndirect ? static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + r1))
                           : static_cast<int64_t>(m0 + r1))
              : 0;
    const float xs0 = v0_ok ? __ldg(Head_x_scales + src_r0) : 0.0f;
    const float xs1 = v1_ok ? __ldg(Head_x_scales + src_r1) : 0.0f;

#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
      const int nt = idx >> 1;
      const int t = idx & 1;
      const int col_w = warp_n * 32 + nt * 16 + t * 8 + 2 * tid_in_group;
      const float wg0 = __ldg(wsc_g + col_w);
      const float wg1 = __ldg(wsc_g + col_w + 1);
      const float wu0 = __ldg(wsc_u + col_w);
      const float wu1 = __ldg(wsc_u + col_w + 1);
      const float g0 = static_cast<float>(acc[mt][idx][0]) * xs0 * wg0;
      const float g1 = static_cast<float>(acc[mt][idx][1]) * xs0 * wg1;
      const float g2 = static_cast<float>(acc[mt][idx][2]) * xs1 * wg0;
      const float g3 = static_cast<float>(acc[mt][idx][3]) * xs1 * wg1;
      const float u0 = static_cast<float>(acc[mt][idx + 4][0]) * xs0 * wu0;
      const float u1 = static_cast<float>(acc[mt][idx + 4][1]) * xs0 * wu1;
      const float u2 = static_cast<float>(acc[mt][idx + 4][2]) * xs1 * wu0;
      const float u3 = static_cast<float>(acc[mt][idx + 4][3]) * xs1 * wu1;
      *reinterpret_cast<uint32_t*>(sOut + r0 * 72 + col_w) =
          pack_bf16x2_rn(swiglu7_f32(g0, u0), swiglu7_f32(g1, u1));
      *reinterpret_cast<uint32_t*>(sOut + r1 * 72 + col_w) =
          pack_bf16x2_rn(swiglu7_f32(g2, u2), swiglu7_f32(g3, u3));
    }
  }
  __syncthreads();

  // Coalesced uint4 (STG.128): 8 BF16 = 16 B/thread, 8 threads = 64 cols = 128 B line.
  const int c8 = tid & 7;
  const int r_base = tid >> 3;
  const int g_col_base = n_blk * 64 + c8 * 8;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int row = r_base + k * 32;
    if (m0 + row < row_end) {
      *reinterpret_cast<uint4*>(
          Out_h_bf16 + static_cast<int64_t>(m0 + row) * D_exp + g_col_base) =
          *reinterpret_cast<const uint4*>(sOut + row * 72 + c8 * 8);
    }
  }
}

// =========================================================================
// 14. v0.6 Track F3: On-The-Fly W4A8->INT8 (zero-XU magic-FADD) W_down +
//     SMEM-staged coalesced FP32 weighted atomicAdd (or BF16 store).
//     BM=64, BN=256, BK=64, 2x4 warps, 3-stage cp.async, 60 KiB SMEM,
//     2 CTAs/SM, <=128 regs, 0 spill. Splits BM=128 tiles via sub_m=0..1.
// =========================================================================
template <bool kScatter>
__global__ void __launch_bounds__(256, 2) k_sm80_moe_down_scatter_w4_64x256_pertok(
    const int8_t* __restrict__ H_i8,
    const float* __restrict__ H_scales,
    const uint8_t* __restrict__ W_dn_q,
    const uint8_t* __restrict__ W_dn_sr,
    const float* __restrict__ W_dn_sc,
    const float* __restrict__ W_dn_cb,
    const int32_t* __restrict__ E_ids,
    const int32_t* __restrict__ Tile_table,
    int num_tiles,
    const int32_t* __restrict__ Tok_idx_i32_opt,
    const float* __restrict__ Wts_f32_opt,
    void* __restrict__ Out_ptr,
    int64_t dst_row_stride,
    int D_out, int D_exp) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);          // 3 * 4096 = 12288 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 12288);  // 3 * 16384 = 49152 B
  // Total dynamic SMEM = 61440 B (60 KiB -> 2 CTAs/SM = 120 KiB <= 164 KiB!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float cb_val = __ldg(W_dn_cb + (lane & 15));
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
  const int64_t src_e = __ldg(E_ids + local_e);
  const int n_blk_base = n_blk * 256;
  const int total_k_tiles = D_exp >> 6;  // >= 2 guaranteed by host guard

  const int64_t q_stride = D_exp >> 1;
  const int64_t sr_stride = D_exp >> 4;
  const int b_row0 = tid >> 1;  // 0..127
  const int b_row1 = b_row0 + 128;
  const int b_half = tid & 1;   // 0..1
  const uint8_t* wq_base = W_dn_q + (src_e * D_out + n_blk_base) * q_stride;
  const uint8_t* wq_row0 = wq_base + b_row0 * q_stride + b_half * 16;
  const uint8_t* wq_row1 = wq_row0 + 128 * q_stride;
  const uint8_t* wsr_base = W_dn_sr + (src_e * D_out + n_blk_base) * sr_stride;
  const uint8_t* wsr_row0 = wsr_base + b_row0 * sr_stride + b_half * 2;
  const uint8_t* wsr_row1 = wsr_row0 + 128 * sr_stride;
  // row1 = row0 + 128 -> ((row1 >> 1) & 3) == ((row0 >> 1) & 3), same swizzle.
  const int b_swz0 = swizzle_c16_4(b_row0, b_half * 2);
  const int b_swz1 = swizzle_c16_4(b_row0, b_half * 2 + 1);

  int32_t acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
    }
  }

  // Preload K-tiles 0 and 1 (sA via cp.async; sB via __ldg + magic-FADD unpack).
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
    cp_commit();
    const uint4 q16_0 = __ldg(reinterpret_cast<const uint4*>(wq_row0 + kt0 * 32));
    const uint4 q16_1 = __ldg(reinterpret_cast<const uint4*>(wq_row1 + kt0 * 32));
    const uint16_t sr2_0 = __ldg(reinterpret_cast<const uint16_t*>(wsr_row0 + kt0 * 4));
    const uint16_t sr2_1 = __ldg(reinterpret_cast<const uint16_t*>(wsr_row1 + kt0 * 4));
    const uint4 p00 = unpack_w4a8_grp16_fadd(make_uint2(q16_0.x, q16_0.y),
                                              e4m3_to_f32_alu(sr2_0 & 0xFFu), cb_val);
    const uint4 p01 = unpack_w4a8_grp16_fadd(make_uint2(q16_0.z, q16_0.w),
                                              e4m3_to_f32_alu((sr2_0 >> 8) & 0xFFu), cb_val);
    const uint4 p10 = unpack_w4a8_grp16_fadd(make_uint2(q16_1.x, q16_1.y),
                                              e4m3_to_f32_alu(sr2_1 & 0xFFu), cb_val);
    const uint4 p11 = unpack_w4a8_grp16_fadd(make_uint2(q16_1.z, q16_1.w),
                                              e4m3_to_f32_alu((sr2_1 >> 8) & 0xFFu), cb_val);
    *reinterpret_cast<uint4*>(sb + b_row0 * 64 + b_swz0 * 16) = p00;
    *reinterpret_cast<uint4*>(sb + b_row0 * 64 + b_swz1 * 16) = p01;
    *reinterpret_cast<uint4*>(sb + b_row1 * 64 + b_swz0 * 16) = p10;
    *reinterpret_cast<uint4*>(sb + b_row1 * 64 + b_swz1 * 16) = p11;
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
    uint4 q16_0{}, q16_1{};
    uint16_t sr2_0 = 0, sr2_1 = 0;
    if (pf < total_k_tiles) {
      int8_t* sa_p = sA + pst * 4096;
      {
        const int row = tid >> 2;
        const int c16 = tid & 3;
        const bool ok = (m0 + row) < row_end;
        cp_async16(sa_p + row * 64 + swizzle_c16_4(row, c16) * 16,
                   ok ? (H_i8 + static_cast<int64_t>(m0 + row) * D_exp + pf * 64 + c16 * 16) : H_i8,
                   ok);
      }
      cp_commit();
      q16_0 = __ldg(reinterpret_cast<const uint4*>(wq_row0 + pf * 32));
      q16_1 = __ldg(reinterpret_cast<const uint4*>(wq_row1 + pf * 32));
      sr2_0 = __ldg(reinterpret_cast<const uint16_t*>(wsr_row0 + pf * 4));
      sr2_1 = __ldg(reinterpret_cast<const uint16_t*>(wsr_row1 + pf * 4));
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
        if (kk == 1 && nt == 0 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 16384;
          const uint4 p00 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_0.x, q16_0.y), e4m3_to_f32_alu(sr2_0 & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row0 * 64 + b_swz0 * 16) = p00;
        }
        if (kk == 1 && nt == 1 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 16384;
          const uint4 p01 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_0.z, q16_0.w), e4m3_to_f32_alu((sr2_0 >> 8) & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row0 * 64 + b_swz1 * 16) = p01;
        }
        if (kk == 1 && nt == 2 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 16384;
          const uint4 p10 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_1.x, q16_1.y), e4m3_to_f32_alu(sr2_1 & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row1 * 64 + b_swz0 * 16) = p10;
        }
        if (kk == 1 && nt == 3 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 16384;
          const uint4 p11 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_1.z, q16_1.w), e4m3_to_f32_alu((sr2_1 >> 8) & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row1 * 64 + b_swz1 * 16) = p11;
        }
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue: all warps must finish reading sA/sB before aliasing smem for sOut.
  __syncthreads();
  const float* wsc_ptr = W_dn_sc + src_e * D_out + n_blk_base;
  if constexpr (kScatter) {
    float* Out_f32 = reinterpret_cast<float*>(Out_ptr);
    float* sOut = reinterpret_cast<float*>(smem);  // 32 * 264 * 4 = 33792 B <= 61440 B
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      if (mt > 0) __syncthreads();
      const int r0 = warp_m * 32 + mt * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0_ok = (m0 + r0) < row_end;
      const bool v1_ok = (m0 + r1) < row_end;
      const float hs0 =
          v0_ok ? (__ldg(H_scales + m0 + r0) * __ldg(Wts_f32_opt + m0 + r0)) : 0.0f;
      const float hs1 =
          v1_ok ? (__ldg(H_scales + m0 + r1) * __ldg(Wts_f32_opt + m0 + r1)) : 0.0f;
      const int sr0 = warp_m * 16 + groupID;
      const int sr1 = sr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int idx = 2 * nt + t;
          const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
          const float w0 = __ldg(wsc_ptr + col_w);
          const float w1 = __ldg(wsc_ptr + col_w + 1);
          sOut[sr0 * 264 + col_w] = static_cast<float>(acc[mt][idx][0]) * hs0 * w0;
          sOut[sr0 * 264 + col_w + 1] = static_cast<float>(acc[mt][idx][1]) * hs0 * w1;
          sOut[sr1 * 264 + col_w] = static_cast<float>(acc[mt][idx][2]) * hs1 * w0;
          sOut[sr1 * 264 + col_w + 1] = static_cast<float>(acc[mt][idx][3]) * hs1 * w1;
        }
      }
      __syncthreads();
#pragma unroll
      for (int r_step = 0; r_step < 4; ++r_step) {
        const int sr = warp * 4 + r_step;  // 0..31
        const int tile_row = ((sr >> 4) << 5) + (mt << 4) + (sr & 15);
        if (m0 + tile_row < row_end) {
          const int64_t dst_tok = static_cast<int64_t>(__ldg(Tok_idx_i32_opt + m0 + tile_row));
          float* dst_row = Out_f32 + dst_tok * dst_row_stride + n_blk_base;
          const float* src_row = sOut + sr * 264;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int c = i * 32 + lane;
            atomicAdd(dst_row + c, src_row[c]);
          }
        }
      }
    }
  } else {
    uint16_t* Out_bf16 = reinterpret_cast<uint16_t*>(Out_ptr);
    uint16_t* sOut16 = reinterpret_cast<uint16_t*>(smem);  // 32 * 256 * 2 = 16384 B <= 61440 B
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      if (mt > 0) __syncthreads();
      const int r0 = warp_m * 32 + mt * 16 + groupID;
      const int r1 = r0 + 8;
      const bool v0_ok = (m0 + r0) < row_end;
      const bool v1_ok = (m0 + r1) < row_end;
      const float hs0 = v0_ok ? __ldg(H_scales + m0 + r0) : 0.0f;
      const float hs1 = v1_ok ? __ldg(H_scales + m0 + r1) : 0.0f;
      const int sr0 = warp_m * 16 + groupID;
      const int sr1 = sr0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int idx = 2 * nt + t;
          const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
          const float w0 = __ldg(wsc_ptr + col_w);
          const float w1 = __ldg(wsc_ptr + col_w + 1);
          *reinterpret_cast<uint32_t*>(sOut16 + sr0 * 256 + col_w) =
              pack_bf16x2_rn(static_cast<float>(acc[mt][idx][0]) * hs0 * w0,
                             static_cast<float>(acc[mt][idx][1]) * hs0 * w1);
          *reinterpret_cast<uint32_t*>(sOut16 + sr1 * 256 + col_w) =
              pack_bf16x2_rn(static_cast<float>(acc[mt][idx][2]) * hs1 * w0,
                             static_cast<float>(acc[mt][idx][3]) * hs1 * w1);
        }
      }
      __syncthreads();
#pragma unroll
      for (int r_step = 0; r_step < 4; ++r_step) {
        const int sr = warp * 4 + r_step;  // 0..31
        const int tile_row = ((sr >> 4) << 5) + (mt << 4) + (sr & 15);
        if (m0 + tile_row < row_end) {
          *reinterpret_cast<uint4*>(Out_bf16 + static_cast<int64_t>(m0 + tile_row) * D_out +
                                    n_blk_base + lane * 8) =
              *reinterpret_cast<const uint4*>(sOut16 + sr * 256 + lane * 8);
        }
      }
    }
  }
}

// =========================================================================
// 15. v0.6 Track F4: Native Zero-Spill SM80 W4A8 INT8 Dense Linear
//     Out_bf16 = X @ W.T (kAccum=false) or Out_bf16 = X @ W.T + beta*Out_bf16.
//     BM=128, BN=128, BK=64, 4x2 warps, 3-stage cp.async, 48 KiB SMEM,
//     2 CTAs/SM, <=128 regs, 0 spill. 2D G=8 L2-swizzle + fused epilogue.
// =========================================================================
template <bool kAccum>
__global__ void __launch_bounds__(256, 2) k_sm80_w4a8_linear_i8_bf16(
    const int8_t* __restrict__ X_i8_ws,
    const float* __restrict__ X_sc_ws,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_sr,
    const float* __restrict__ W_sc,
    const float* __restrict__ W_cb,
    uint16_t* __restrict__ Out_bf16,
    int M, int N, int K, float beta) {
  extern __shared__ uint8_t smem[];
  int8_t* sA = reinterpret_cast<int8_t*>(smem);          // 3 * 8192 = 24576 B
  int8_t* sB = reinterpret_cast<int8_t*>(smem + 24576);  // 3 * 8192 = 24576 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float cb_val = __ldg(W_cb + (lane & 15));
  const int warp_m = warp >> 1;  // 0..3 (32 rows each -> BM=128)
  const int warp_n = warp & 1;   // 0..1 (64 cols each -> BN=128)

  // 2D G=8 L2-swizzle exact bijection over [0, num_m) x [0, num_n).
  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 127) >> 7;
  const int total_grp_ctas = num_n << 3;
  const int gm = blockIdx.x / total_grp_ctas;
  const int gm_start = gm << 3;
  const int gm_len = (num_m - gm_start < 8) ? (num_m - gm_start) : 8;
  const int rem = blockIdx.x - gm * total_grp_ctas;
  const int n_blk = rem / gm_len;
  const int m_blk = gm_start + (rem - n_blk * gm_len);
  const int m0 = m_blk * 128;
  const int n0 = n_blk * 128;

  const int total_k_tiles = K >> 6;  // >= 2 guaranteed by host guard
  const int64_t q_stride = K >> 1;
  const int64_t sr_stride = K >> 4;

  const int b_row = tid >> 1;  // 0..127
  const int b_half = tid & 1;  // 0..1
  const int w_row = n0 + b_row;
  const bool ok_b = w_row < N;
  const int64_t w_row_safe = ok_b ? static_cast<int64_t>(w_row) : 0;
  const uint8_t* wq_row = W_q + w_row_safe * q_stride + b_half * 16;
  const uint8_t* wsr_row = W_sr + w_row_safe * sr_stride + b_half * 2;
  const int b_swz0 = swizzle_c16_4(b_row, b_half * 2);
  const int b_swz1 = swizzle_c16_4(b_row, b_half * 2 + 1);

  int32_t acc[2][8][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mt][nt][j] = 0;
    }
  }

  // Preload K-tiles 0 and 1: sA via cp.async, sB via __ldg + magic-FADD unpack.
#pragma unroll
  for (int kt0 = 0; kt0 < 2; ++kt0) {
    int8_t* sa = sA + kt0 * 8192;
    int8_t* sb = sB + kt0 * 8192;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = (c * 256 + tid) >> 2;
      const int c16 = tid & 3;
      const int swz = swizzle_c16_4(row, c16);
      const bool ok = (m0 + row) < M;
      cp_async16(sa + row * 64 + swz * 16,
                 ok ? (X_i8_ws + static_cast<int64_t>(m0 + row) * K + kt0 * 64 + c16 * 16)
                    : X_i8_ws,
                 ok);
    }
    cp_commit();
    uint4 q16{};
    uint16_t sr2 = 0;
    if (ok_b) {
      q16 = __ldg(reinterpret_cast<const uint4*>(wq_row + kt0 * 32));
      sr2 = __ldg(reinterpret_cast<const uint16_t*>(wsr_row + kt0 * 4));
    }
    const uint4 p0 = unpack_w4a8_grp16_fadd(make_uint2(q16.x, q16.y),
                                             e4m3_to_f32_alu(sr2 & 0xFFu), cb_val);
    const uint4 p1 = unpack_w4a8_grp16_fadd(make_uint2(q16.z, q16.w),
                                             e4m3_to_f32_alu((sr2 >> 8) & 0xFFu), cb_val);
    *reinterpret_cast<uint4*>(sb + b_row * 64 + b_swz0 * 16) = p0;
    *reinterpret_cast<uint4*>(sb + b_row * 64 + b_swz1 * 16) = p1;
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
    uint4 q16_pf{};
    uint16_t sr2_pf = 0;
    if (pf < total_k_tiles) {
      int8_t* sa_p = sA + pst * 8192;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = (c * 256 + tid) >> 2;
        const int c16 = tid & 3;
        const int swz = swizzle_c16_4(row, c16);
        const bool ok = (m0 + row) < M;
        cp_async16(sa_p + row * 64 + swz * 16,
                   ok ? (X_i8_ws + static_cast<int64_t>(m0 + row) * K + pf * 64 + c16 * 16)
                      : X_i8_ws,
                   ok);
      }
      cp_commit();
      if (ok_b) {
        q16_pf = __ldg(reinterpret_cast<const uint4*>(wq_row + pf * 32));
        sr2_pf = __ldg(reinterpret_cast<const uint16_t*>(wsr_row + pf * 4));
      }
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
        if (kk == 1 && nt == 1 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 8192;
          const uint4 p0 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_pf.x, q16_pf.y), e4m3_to_f32_alu(sr2_pf & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row * 64 + b_swz0 * 16) = p0;
        }
        if (kk == 1 && nt == 3 && pf < total_k_tiles) {
          int8_t* sb_p = sB + pst * 8192;
          const uint4 p1 = unpack_w4a8_grp16_fadd(
              make_uint2(q16_pf.z, q16_pf.w), e4m3_to_f32_alu((sr2_pf >> 8) & 0xFFu), cb_val);
          *reinterpret_cast<uint4*>(sb_p + b_row * 64 + b_swz1 * 16) = p1;
        }
        if (nt < 3) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue reuses full 48 KiB SMEM as sOut [128, 136] bf16 (34,816 B <= 49,152 B).
  __syncthreads();
  uint16_t* sOut = reinterpret_cast<uint16_t*>(smem);
  const bool aligned_n = ((reinterpret_cast<uintptr_t>(Out_bf16) & 15u) == 0) &&
                         ((N & 7) == 0) && (n0 + 128 <= N);
  if constexpr (kAccum) {
    if (aligned_n) {
      const int c8 = tid & 15;
      const int r_base = tid >> 4;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int row = r_base + k * 16;
        if (m0 + row < M) {
          *reinterpret_cast<uint4*>(sOut + row * 136 + c8 * 8) =
              __ldg(reinterpret_cast<const uint4*>(
                  Out_bf16 + static_cast<int64_t>(m0 + row) * N + n0 + c8 * 8));
        } else {
          *reinterpret_cast<uint4*>(sOut + row * 136 + c8 * 8) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      for (int e = tid; e < 128 * 128; e += 256) {
        const int row = e >> 7;
        const int col = e & 127;
        uint16_t val = 0;
        if (m0 + row < M && n0 + col < N) {
          val = __ldg(Out_bf16 + static_cast<int64_t>(m0 + row) * N + n0 + col);
        }
        sOut[row * 136 + col] = val;
      }
    }
    __syncthreads();
  }

  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = warp_m * 32 + mt * 16 + groupID;
    const int r1 = r0 + 8;
    const bool v0_ok = (m0 + r0) < M;
    const bool v1_ok = (m0 + r1) < M;
    const float xs0 = v0_ok ? __ldg(X_sc_ws + m0 + r0) : 0.0f;
    const float xs1 = v1_ok ? __ldg(X_sc_ws + m0 + r1) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int idx = 2 * nt + t;
        const int col_w = warp_n * 64 + nt * 16 + t * 8 + 2 * tid_in_group;
        const float w0 = (n0 + col_w < N) ? __ldg(W_sc + n0 + col_w) : 0.0f;
        const float w1 = (n0 + col_w + 1 < N) ? __ldg(W_sc + n0 + col_w + 1) : 0.0f;
        const float f0 = static_cast<float>(acc[mt][idx][0]) * xs0 * w0;
        const float f1 = static_cast<float>(acc[mt][idx][1]) * xs0 * w1;
        const float f2 = static_cast<float>(acc[mt][idx][2]) * xs1 * w0;
        const float f3 = static_cast<float>(acc[mt][idx][3]) * xs1 * w1;
        if constexpr (kAccum) {
          const uint32_t old0 =
              *reinterpret_cast<const uint32_t*>(sOut + r0 * 136 + col_w);
          const uint32_t old1 =
              *reinterpret_cast<const uint32_t*>(sOut + r1 * 136 + col_w);
          const float o0 = __uint_as_float(old0 << 16);
          const float o1 = __uint_as_float(old0 & 0xFFFF0000u);
          const float o2 = __uint_as_float(old1 << 16);
          const float o3 = __uint_as_float(old1 & 0xFFFF0000u);
          *reinterpret_cast<uint32_t*>(sOut + r0 * 136 + col_w) =
              pack_bf16x2_rn(fmaf(beta, o0, f0), fmaf(beta, o1, f1));
          *reinterpret_cast<uint32_t*>(sOut + r1 * 136 + col_w) =
              pack_bf16x2_rn(fmaf(beta, o2, f2), fmaf(beta, o3, f3));
        } else {
          *reinterpret_cast<uint32_t*>(sOut + r0 * 136 + col_w) =
              pack_bf16x2_rn(f0, f1);
          *reinterpret_cast<uint32_t*>(sOut + r1 * 136 + col_w) =
              pack_bf16x2_rn(f2, f3);
        }
      }
    }
  }
  __syncthreads();

  if (aligned_n) {
    const int c8 = tid & 15;
    const int r_base = tid >> 4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int row = r_base + k * 16;
      if (m0 + row < M) {
        *reinterpret_cast<uint4*>(Out_bf16 + static_cast<int64_t>(m0 + row) * N + n0 + c8 * 8) =
            *reinterpret_cast<const uint4*>(sOut + row * 136 + c8 * 8);
      }
    }
  } else {
    for (int e = tid; e < 128 * 128; e += 256) {
      const int row = e >> 7;
      const int col = e & 127;
      if (m0 + row < M && n0 + col < N) {
        Out_bf16[static_cast<int64_t>(m0 + row) * N + n0 + col] = sOut[row * 136 + col];
      }
    }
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
  if (device_id >= 0 && device_id < 32) {
    g_moe_i8_lut_init_mask.fetch_or(1u << device_id, std::memory_order_release);
  }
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

void magi2_moe_build_batch_plan_gpu(const void* Counts_gpu, int base, int lo, int hi, int bm,
                                    int s_off, int s_end, void* E_ids_out,
                                    void* Tile_table_out, void* Num_tiles_out, void* stream) {
  if (lo < 0 || hi <= lo || hi > 256 || bm <= 0 || s_end < s_off) {
    fprintf(stderr,
            "[magi2_moe_int8] bad batch plan args: lo=%d hi=%d bm=%d s_off=%d s_end=%d\n",
            lo, hi, bm, s_off, s_end);
    std::abort();
  }
  // Empty slice (s_end == s_off) is valid: the kernel naturally emits 0 tiles and writes
  // Num_tiles_out[0] = 0 while still filling E_ids_out[0..hi-lo).
  k_sm80_moe_build_batch_plan_gpu<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int32_t*>(Counts_gpu), base, lo, hi, bm, s_off, s_end,
      static_cast<int32_t*>(E_ids_out), static_cast<int32_t*>(Tile_table_out),
      static_cast<int32_t*>(Num_tiles_out));
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_gate_up_swiglu_fwht_i8_v2(const void* X_i8, const void* X_scales,
                                         const void* W_gu_i8, const void* W_gu_sc,
                                         const void* E_ids, const void* Tile_table,
                                         int max_tiles, const void* Num_tiles_gpu_opt,
                                         void* Out_h_i8, void* Out_h_scales_grp256,
                                         int M, int D_in, int D_exp, void* stream) {
  if (max_tiles <= 0 || M <= 0) return;
  if (D_in < 128 || (D_in & 63) != 0 || D_exp < 256 || (D_exp & 255) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad gate_up_v2 dims: D_in=%d (>=128, 64-aligned), D_exp=%d (>=256, 256-aligned)\n",
            D_in, D_exp);
    std::abort();
  }
  static std::atomic<uint32_t> attr_set_mask_gu_v2{0u};
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  if (!track || !(attr_set_mask_gu_v2.load(std::memory_order_acquire) & (1u << dev))) {
    CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_fwht_i8_v2,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 139264));
    if (track) attr_set_mask_gu_v2.fetch_or(1u << dev, std::memory_order_release);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int n_grp = D_exp >> 8;
  const dim3 grid(max_tiles * n_grp);
  k_sm80_moe_gate_up_swiglu_fwht_i8_v2<<<grid, 256, 139264, st>>>(
      static_cast<const int8_t*>(X_i8), static_cast<const float*>(X_scales),
      static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
      static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
      max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
      static_cast<int8_t*>(Out_h_i8), static_cast<float*>(Out_h_scales_grp256),
      D_in, D_exp);
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_down_i8_grp256(const void* H_i8, const void* H_scales_grp256,
                              const void* W_dn_i8, const void* W_dn_sc,
                              const void* E_ids, const void* Tile_table,
                              int max_tiles, const void* Num_tiles_gpu_opt,
                              void* Out_bf16, int M, int D_out, int D_exp, void* stream) {
  if (max_tiles <= 0 || M <= 0) return;
  if (D_exp < 256 || (D_exp & 255) != 0 || D_out < 128 || (D_out & 127) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad down_grp256 dims: D_exp=%d (>=256, 256-aligned), D_out=%d (>=128, 128-aligned)\n",
            D_exp, D_out);
    std::abort();
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if ((D_out & 255) == 0) {
    static std::atomic<uint32_t> attr_set_mask_dn256{0u};
    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    const bool track = (dev >= 0 && dev < 32);
    if (!track || !(attr_set_mask_dn256.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_i8_64x256_grp256,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 61440));
      if (track) attr_set_mask_dn256.fetch_or(1u << dev, std::memory_order_release);
    }
    const int num_nblk = D_out >> 8;
    const dim3 grid((max_tiles << 1) * num_nblk);
    k_sm80_moe_down_i8_64x256_grp256<<<grid, 256, 61440, st>>>(
        static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales_grp256),
        static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
        max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
        static_cast<uint16_t*>(Out_bf16), D_out, D_exp);
  } else {
    static std::atomic<uint32_t> attr_set_mask_dn_grp256{0u};
    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    const bool track = (dev >= 0 && dev < 32);
    if (!track || !(attr_set_mask_dn_grp256.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_i8_grp256,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 36864));
      if (track) attr_set_mask_dn_grp256.fetch_or(1u << dev, std::memory_order_release);
    }
    const int num_nblk = D_out >> 7;
    const dim3 grid((max_tiles << 1) * num_nblk);
    k_sm80_moe_down_i8_grp256<<<grid, 256, 36864, st>>>(
        static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales_grp256),
        static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
        max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
        static_cast<uint16_t*>(Out_bf16), D_out, D_exp);
  }
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_build_batch_plan_gpu_v2(const void* Counts_gpu,
                                       int base, int lo, int hi, int bm,
                                       int slice_off, int slice_cap, int max_tiles,
                                       void* E_ids_out, void* Tile_table_out,
                                       void* Num_tiles_out, void* Slice_meta_out, void* stream) {
  if (lo < 0 || hi <= lo || hi > 256 || bm <= 0 || slice_off < 0 || slice_cap < 0 ||
      max_tiles <= 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad batch plan v2 args: lo=%d hi=%d bm=%d slice_off=%d slice_cap=%d max_tiles=%d\n",
            lo, hi, bm, slice_off, slice_cap, max_tiles);
    std::abort();
  }
  k_sm80_moe_build_batch_plan_gpu_v2<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int32_t*>(Counts_gpu), base, lo, hi, bm, slice_off, slice_cap, max_tiles,
      static_cast<int32_t*>(E_ids_out), static_cast<int32_t*>(Tile_table_out),
      static_cast<int32_t*>(Num_tiles_out), static_cast<int32_t*>(Slice_meta_out));
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_gate_up_swiglu_fwht_i8_v3(const void* Head_x_i8, const void* Head_x_scales,
                                         const void* Tok_idx_i32_opt, const void* Tok_off_gpu_opt,
                                         const void* W_gu_i8, const void* W_gu_sc,
                                         const void* E_ids, const void* Tile_table,
                                         int max_tiles, const void* Num_tiles_gpu_opt,
                                         void* Out_h_i8, void* Out_h_scales_grp256,
                                         int M, int D_in, int D_exp, void* stream) {
  if (max_tiles <= 0 || M <= 0) return;
  if (D_in < 128 || (D_in & 63) != 0 || D_exp < 256 || (D_exp & 255) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad gate_up_v3 dims: D_in=%d (>=128, 64-aligned), D_exp=%d (>=256, 256-aligned)\n",
            D_in, D_exp);
    std::abort();
  }
  static std::atomic<uint32_t> attr_set_mask_gu_v3{0u};
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  if (!track || !(attr_set_mask_gu_v3.load(std::memory_order_acquire) & (1u << dev))) {
    CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_fwht_64x256_2cta,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 74240));
    if (track) attr_set_mask_gu_v3.fetch_or(1u << dev, std::memory_order_release);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int n_grp = D_exp >> 8;
  const dim3 grid(max_tiles * n_grp);
  k_sm80_moe_gate_up_swiglu_fwht_64x256_2cta<<<grid, 256, 74240, st>>>(
      static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
      static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const int32_t*>(Tok_off_gpu_opt),
      static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
      static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
      max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
      static_cast<int8_t*>(Out_h_i8), static_cast<float*>(Out_h_scales_grp256),
      D_in, D_exp);
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_down_scatter_i8_v3(const void* H_i8, const void* H_scales_grp256,
                                  const void* W_dn_i8, const void* W_dn_sc,
                                  const void* E_ids, const void* Tile_table,
                                  int max_tiles, const void* Num_tiles_gpu_opt,
                                  const void* Tok_idx_i32_opt, const void* Wts_f32_opt,
                                  const void* Tok_off_gpu_opt,
                                  void* Out_ptr, int64_t dst_row_stride,
                                  int M, int D_out, int D_exp, int mode_tile, void* stream) {
  if (max_tiles <= 0 || M <= 0) return;
  if (D_exp < 256 || (D_exp & 255) != 0 || D_out < 128 || (D_out & 127) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad down_scatter_v3 dims: D_exp=%d (>=256, 256-aligned), D_out=%d (>=128, 128-aligned)\n",
            D_exp, D_out);
    std::abort();
  }
  if ((Tok_idx_i32_opt == nullptr) != (Wts_f32_opt == nullptr)) {
    fprintf(stderr,
            "[magi2_moe_int8] down_scatter_v3 requires Tok_idx_i32_opt and Wts_f32_opt both NULL or both non-NULL\n");
    std::abort();
  }
  if (mode_tile < 0 || mode_tile > 2) {
    fprintf(stderr,
            "[magi2_moe_int8] down_scatter_v3 invalid mode_tile=%d (expected 0, 1, or 2)\n",
            mode_tile);
    std::abort();
  }
  if (mode_tile == 1 && (D_out & 255) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] down_scatter_v3 mode_tile=1 requires D_out %% 256 == 0 (got D_out=%d)\n",
            D_out);
    std::abort();
  }
  const bool use_32x256 = (mode_tile == 1) || (mode_tile == 0 && (D_out & 255) == 0);
  const bool scatter = (Tok_idx_i32_opt != nullptr);
  if (scatter && dst_row_stride < D_out) {
    fprintf(stderr,
            "[magi2_moe_int8] down_scatter_v3 scatter requires dst_row_stride >= D_out (got %lld < %d)\n",
            static_cast<long long>(dst_row_stride), D_out);
    std::abort();
  }
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (use_32x256) {
    const int num_sub = max_tiles << 1;
    const int num_nblk = D_out >> 8;
    const dim3 grid(num_sub * num_nblk);
    if (scatter) {
      static std::atomic<uint32_t> attr_mask_dn32_s{0u};
      if (!track || !(attr_mask_dn32_s.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_i8_32x256_grp256<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 55296));
        if (track) attr_mask_dn32_s.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_down_scatter_i8_32x256_grp256<true><<<grid, 256, 55296, st>>>(
          static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales_grp256),
          static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
          max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
          static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
          static_cast<const int32_t*>(Tok_off_gpu_opt), Out_ptr, dst_row_stride, D_out, D_exp);
    } else {
      static std::atomic<uint32_t> attr_mask_dn32_n{0u};
      if (!track || !(attr_mask_dn32_n.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_i8_32x256_grp256<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 55296));
        if (track) attr_mask_dn32_n.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_down_scatter_i8_32x256_grp256<false><<<grid, 256, 55296, st>>>(
          static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales_grp256),
          static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
          max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
          static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
          static_cast<const int32_t*>(Tok_off_gpu_opt), Out_ptr, dst_row_stride, D_out, D_exp);
    }
  } else {
    const int num_nblk = D_out >> 7;
    const dim3 grid(max_tiles * num_nblk);
    if (scatter) {
      static std::atomic<uint32_t> attr_mask_dn64_s{0u};
      if (!track || !(attr_mask_dn64_s.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_i8_64x128_grp256<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 36864));
        if (track) attr_mask_dn64_s.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_down_scatter_i8_64x128_grp256<true><<<grid, 256, 36864, st>>>(
          static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales_grp256),
          static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
          max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
          static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
          static_cast<const int32_t*>(Tok_off_gpu_opt), Out_ptr, dst_row_stride, D_out, D_exp);
    } else {
      static std::atomic<uint32_t> attr_mask_dn64_n{0u};
      if (!track || !(attr_mask_dn64_n.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_i8_64x128_grp256<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 36864));
        if (track) attr_mask_dn64_n.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_down_scatter_i8_64x128_grp256<false><<<grid, 256, 36864, st>>>(
          static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales_grp256),
          static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table),
          max_tiles, static_cast<const int32_t*>(Num_tiles_gpu_opt),
          static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
          static_cast<const int32_t*>(Tok_off_gpu_opt), Out_ptr, dst_row_stride, D_out, D_exp);
    }
  }
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_gate_up_swiglu_fwht_i8_v31(const void* Head_x_i8, const void* Head_x_scales,
                                          const void* Tok_idx_i32_opt,
                                          const void* W_gu_i8, const void* W_gu_sc,
                                          const void* E_ids, const void* Tile_table, int num_tiles,
                                          void* Tmp_h_bf16, void* Out_h_i8, void* Out_h_scales,
                                          int M, int D_in, int D_exp, void* stream) {
  if (num_tiles <= 0 || M <= 0) return;
  if (D_in < 128 || (D_in & 63) != 0 || D_exp < 256 || (D_exp & 255) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad gate_up_v31 dims: D_in=%d (>=128, 64-aligned), D_exp=%d (>=256, 256-aligned)\n",
            D_in, D_exp);
    std::abort();
  }
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int num_nblk = D_exp >> 7;
  const dim3 grid(num_tiles * num_nblk);
  if (Tok_idx_i32_opt != nullptr) {
    static std::atomic<uint32_t> attr_set_mask_gu_v31_i{0u};
    if (!track || !(attr_set_mask_gu_v31_i.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_v31<true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 81920));
      if (track) attr_set_mask_gu_v31_i.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_gate_up_swiglu_i8_v31<true><<<grid, 256, 81920, st>>>(
        static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
        static_cast<const int32_t*>(Tok_idx_i32_opt),
        static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<uint16_t*>(Tmp_h_bf16), D_in, D_exp);
  } else {
    static std::atomic<uint32_t> attr_set_mask_gu_v31_c{0u};
    if (!track || !(attr_set_mask_gu_v31_c.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_v31<false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 81920));
      if (track) attr_set_mask_gu_v31_c.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_gate_up_swiglu_i8_v31<false><<<grid, 256, 81920, st>>>(
        static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
        static_cast<const int32_t*>(Tok_idx_i32_opt),
        static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<uint16_t*>(Tmp_h_bf16), D_in, D_exp);
  }
  CK_CUDA(cudaGetLastError());
  launch_fwht256_to_i8_pertok(
      static_cast<const uint16_t*>(Tmp_h_bf16), static_cast<int8_t*>(Out_h_i8),
      static_cast<float*>(Out_h_scales), M, D_exp, D_exp, st);
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_down_scatter_i8_64x256_pertok(const void* H_i8, const void* H_scales,
                                             const void* W_dn_i8, const void* W_dn_sc,
                                             const void* E_ids, const void* Tile_table, int num_tiles,
                                             const void* Tok_idx_i32_opt, const void* Wts_f32_opt,
                                             void* Out_ptr, int64_t dst_row_stride,
                                             int M, int D_out, int D_exp, void* stream) {
  if (num_tiles <= 0 || M <= 0) return;
  if (D_exp < 128 || (D_exp & 63) != 0 || D_out < 256 || (D_out & 255) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad down_pertok dims: D_exp=%d (>=128, 64-aligned), D_out=%d (>=256, 256-aligned)\n",
            D_exp, D_out);
    std::abort();
  }
  if ((Tok_idx_i32_opt == nullptr) != (Wts_f32_opt == nullptr)) {
    fprintf(stderr,
            "[magi2_moe_int8] down_pertok requires Tok_idx_i32_opt and Wts_f32_opt both NULL or both non-NULL\n");
    std::abort();
  }
  if ((Tok_idx_i32_opt != nullptr) && dst_row_stride < D_out) {
    fprintf(stderr,
            "[magi2_moe_int8] down_pertok scatter requires dst_row_stride >= D_out (got %lld < %d)\n",
            static_cast<long long>(dst_row_stride), D_out);
    std::abort();
  }
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int num_nblk = D_out >> 8;
  const dim3 grid((num_tiles << 1) * num_nblk);
  if (Tok_idx_i32_opt != nullptr && Wts_f32_opt != nullptr) {
    static std::atomic<uint32_t> attr_mask_dn_pertok_s{0u};
    if (!track || !(attr_mask_dn_pertok_s.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_i8_64x256_pertok<true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 61440));
      if (track) attr_mask_dn_pertok_s.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_down_scatter_i8_64x256_pertok<true><<<grid, 256, 61440, st>>>(
        static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales),
        static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
        Out_ptr, dst_row_stride, D_out, D_exp);
  } else {
    static std::atomic<uint32_t> attr_mask_dn_pertok_n{0u};
    if (!track || !(attr_mask_dn_pertok_n.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_i8_64x256_pertok<false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 61440));
      if (track) attr_mask_dn_pertok_n.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_down_scatter_i8_64x256_pertok<false><<<grid, 256, 61440, st>>>(
        static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales),
        static_cast<const int8_t*>(W_dn_i8), static_cast<const float*>(W_dn_sc),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
        Out_ptr, dst_row_stride, D_out, D_exp);
  }
  CK_CUDA(cudaGetLastError());
}


void magi2_moe_gate_up_swiglu_fwht_i8_v32(const void* Head_x_i8, const void* Head_x_scales,
                                          const void* Tok_idx_i32_opt,
                                          const void* W_gu_i8, const void* W_gu_sc,
                                          const void* E_ids, const void* Tile_table, int num_tiles,
                                          void* Tmp_h_i8, void* Tmp_h_sc_f16,
                                          void* Out_h_i8, void* Out_h_scales,
                                          int M, int D_in, int D_exp, int mode, void* stream) {
  if (num_tiles <= 0 || M <= 0) return;
  if (D_in < 128 || (D_in & 63) != 0 || D_exp < 256 || (D_exp & 255) != 0 ||
      (mode != 0 && mode != 1 && mode != 2)) {
    fprintf(stderr,
            "[magi2_moe_int8] bad gate_up_v32 dims/mode: D_in=%d (>=128, 64-aligned), "
            "D_exp=%d (>=256, 256-aligned), mode=%d (0, 1 or 2)\n",
            D_in, D_exp, mode);
    std::abort();
  }
  const int grid_nblk = (mode == 0) ? (D_exp >> 7) : (D_exp >> 6);
  if (static_cast<int64_t>(num_tiles) * grid_nblk > INT32_MAX) {
    fprintf(stderr,
            "[magi2_moe_int8] gate_up_v32 grid overflow: num_tiles=%d num_nblk=%d\n",
            num_tiles, grid_nblk);
    std::abort();
  }
  const bool need_sc = (mode == 0 || mode == 1);
  if (!Head_x_i8 || !Head_x_scales || !W_gu_i8 || !W_gu_sc || !E_ids || !Tile_table ||
      !Tmp_h_i8 || !Out_h_i8 || !Out_h_scales || (need_sc && !Tmp_h_sc_f16)) {
    fprintf(stderr,
            "[magi2_moe_int8] gate_up_v32 NULL ptr: Head_x_i8=%p Head_x_scales=%p W_gu_i8=%p "
            "W_gu_sc=%p E_ids=%p Tile_table=%p Tmp_h_i8=%p Tmp_h_sc_f16=%p Out_h_i8=%p "
            "Out_h_scales=%p mode=%d\n",
            Head_x_i8, Head_x_scales, W_gu_i8, W_gu_sc, E_ids, Tile_table, Tmp_h_i8,
            Tmp_h_sc_f16, Out_h_i8, Out_h_scales, mode);
    std::abort();
  }
  if (Tmp_h_i8 == Out_h_i8) {
    fprintf(stderr, "[magi2_moe_int8] gate_up_v32 alias hazard: Tmp_h_i8 == Out_h_i8 (%p)\n",
            Tmp_h_i8);
    std::abort();
  }
  const uintptr_t tmp_align = (mode == 2) ? 15u : 7u;
  if ((reinterpret_cast<uintptr_t>(Head_x_i8) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(W_gu_i8) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(Tmp_h_i8) & tmp_align) != 0 ||
      (reinterpret_cast<uintptr_t>(Out_h_i8) & 7u) != 0 ||
      (need_sc && (reinterpret_cast<uintptr_t>(Tmp_h_sc_f16) & 1u) != 0)) {
    fprintf(stderr,
            "[magi2_moe_int8] gate_up_v32 misaligned ptr: Head_x_i8=%p (16B) W_gu_i8=%p (16B) "
            "Tmp_h_i8=%p (%s) Out_h_i8=%p (8B) Tmp_h_sc_f16=%p (2B) mode=%d\n",
            Head_x_i8, W_gu_i8, Tmp_h_i8, (mode == 2) ? "16B" : "8B", Out_h_i8,
            Tmp_h_sc_f16, mode);
    std::abort();
  }
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const bool indirect = (Tok_idx_i32_opt != nullptr);

  if (mode == 0) {
    const int num_nblk = D_exp >> 7;
    const dim3 grid(num_tiles * num_nblk);
    if (indirect) {
      static std::atomic<uint32_t> attr_set_gu_v32_i{0u};
      if (!track || !(attr_set_gu_v32_i.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_v32<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 81920));
        if (track) attr_set_gu_v32_i.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_gate_up_swiglu_i8_v32<true><<<grid, 256, 81920, st>>>(
          static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
          static_cast<const int32_t*>(Tok_idx_i32_opt),
          static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
          static_cast<int8_t*>(Tmp_h_i8), static_cast<__half*>(Tmp_h_sc_f16), D_in, D_exp);
    } else {
      static std::atomic<uint32_t> attr_set_gu_v32_c{0u};
      if (!track || !(attr_set_gu_v32_c.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_v32<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 81920));
        if (track) attr_set_gu_v32_c.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_gate_up_swiglu_i8_v32<false><<<grid, 256, 81920, st>>>(
          static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
          static_cast<const int32_t*>(Tok_idx_i32_opt),
          static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
          static_cast<int8_t*>(Tmp_h_i8), static_cast<__half*>(Tmp_h_sc_f16), D_in, D_exp);
    }
  } else if (mode == 1) {
    const int num_nblk = D_exp >> 6;
    const dim3 grid(num_tiles * num_nblk);
    if (indirect) {
      static std::atomic<uint32_t> attr_set_sim64_i{0u};
      if (!track || !(attr_set_sim64_i.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_sim64<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
        if (track) attr_set_sim64_i.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_gate_up_swiglu_i8_sim64<true><<<grid, 256, 49152, st>>>(
          static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
          static_cast<const int32_t*>(Tok_idx_i32_opt),
          static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
          static_cast<int8_t*>(Tmp_h_i8), static_cast<__half*>(Tmp_h_sc_f16), D_in, D_exp);
    } else {
      static std::atomic<uint32_t> attr_set_sim64_c{0u};
      if (!track || !(attr_set_sim64_c.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_sim64<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
        if (track) attr_set_sim64_c.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_gate_up_swiglu_i8_sim64<false><<<grid, 256, 49152, st>>>(
          static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
          static_cast<const int32_t*>(Tok_idx_i32_opt),
          static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
          static_cast<int8_t*>(Tmp_h_i8), static_cast<__half*>(Tmp_h_sc_f16), D_in, D_exp);
    }
  } else {
    const int num_nblk = D_exp >> 6;
    const dim3 grid(num_tiles * num_nblk);
    if (indirect) {
      static std::atomic<uint32_t> attr_set_sim64_bf16_i{0u};
      if (!track || !(attr_set_sim64_bf16_i.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
        if (track) attr_set_sim64_bf16_i.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<true><<<grid, 256, 49152, st>>>(
          static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
          static_cast<const int32_t*>(Tok_idx_i32_opt),
          static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
          static_cast<uint16_t*>(Tmp_h_i8), D_in, D_exp);
    } else {
      static std::atomic<uint32_t> attr_set_sim64_bf16_c{0u};
      if (!track || !(attr_set_sim64_bf16_c.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
        if (track) attr_set_sim64_bf16_c.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<false><<<grid, 256, 49152, st>>>(
          static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
          static_cast<const int32_t*>(Tok_idx_i32_opt),
          static_cast<const int8_t*>(W_gu_i8), static_cast<const float*>(W_gu_sc),
          static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
          static_cast<uint16_t*>(Tmp_h_i8), D_in, D_exp);
    }
    CK_CUDA(cudaGetLastError());
    launch_fwht256_to_i8_pertok(
        static_cast<const uint16_t*>(Tmp_h_i8), static_cast<int8_t*>(Out_h_i8),
        static_cast<float*>(Out_h_scales), M, D_exp, static_cast<int64_t>(D_exp), st);
    CK_CUDA(cudaGetLastError());
    return;
  }
  CK_CUDA(cudaGetLastError());

  if (D_exp == 2048) {
    if (mode == 0) {
      k_sm80_fwht256_i8_to_i8_d2048<2><<<M, 256, 0, st>>>(
          static_cast<const int8_t*>(Tmp_h_i8), static_cast<const __half*>(Tmp_h_sc_f16),
          static_cast<int8_t*>(Out_h_i8), static_cast<float*>(Out_h_scales), M);
    } else {
      k_sm80_fwht256_i8_to_i8_d2048<4><<<M, 256, 0, st>>>(
          static_cast<const int8_t*>(Tmp_h_i8), static_cast<const __half*>(Tmp_h_sc_f16),
          static_cast<int8_t*>(Out_h_i8), static_cast<float*>(Out_h_scales), M);
    }
  } else {
    if (mode == 0) {
      k_sm80_fwht256_i8_to_i8_generic<2><<<M, 256, 0, st>>>(
          static_cast<const int8_t*>(Tmp_h_i8), static_cast<const __half*>(Tmp_h_sc_f16),
          static_cast<int8_t*>(Out_h_i8), static_cast<float*>(Out_h_scales), M, D_exp);
    } else {
      k_sm80_fwht256_i8_to_i8_generic<4><<<M, 256, 0, st>>>(
          static_cast<const int8_t*>(Tmp_h_i8), static_cast<const __half*>(Tmp_h_sc_f16),
          static_cast<int8_t*>(Out_h_i8), static_cast<float*>(Out_h_scales), M, D_exp);
    }
  }
  CK_CUDA(cudaGetLastError());
}

void magi2_moe_gate_up_swiglu_fwht_w4_sim64(const void* Head_x_i8, const void* Head_x_scales,
                                            const void* Tok_idx_i32_opt,
                                            const void* W_gu_q, const void* W_gu_sr,
                                            const void* W_gu_sc, const void* W_gu_cb,
                                            const void* E_ids, const void* Tile_table, int num_tiles,
                                            void* Tmp_h_bf16, void* Out_h_i8, void* Out_h_scales,
                                            int M, int D_in, int D_exp, void* stream) {
  if (M <= 0 || num_tiles <= 0) return;
  if (D_in < 128 || (D_in & 63) != 0 || D_exp < 256 || (D_exp & 255) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad gate_up_w4 dims: D_in=%d (>=128, 64-aligned), "
            "D_exp=%d (>=256, 256-aligned)\n",
            D_in, D_exp);
    std::abort();
  }
  if (!Head_x_i8 || !Head_x_scales || !W_gu_q || !W_gu_sr || !W_gu_sc || !W_gu_cb ||
      !E_ids || !Tile_table || !Tmp_h_bf16 || !Out_h_i8 || !Out_h_scales) {
    fprintf(stderr, "[magi2_moe_int8] gate_up_w4 NULL pointer argument\n");
    std::abort();
  }
  if (static_cast<const void*>(Tmp_h_bf16) == static_cast<const void*>(Out_h_i8)) {
    fprintf(stderr, "[magi2_moe_int8] gate_up_w4 alias hazard: Tmp_h_bf16 == Out_h_i8 (%p)\n",
            static_cast<const void*>(Tmp_h_bf16));
    std::abort();
  }
  if ((reinterpret_cast<uintptr_t>(Head_x_i8) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(W_gu_q) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(Tmp_h_bf16) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(Out_h_i8) & 7u) != 0 ||
      (reinterpret_cast<uintptr_t>(W_gu_sr) & 1u) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] gate_up_w4 misaligned ptr: Head_x_i8=%p (16B) W_gu_q=%p (16B) "
            "Tmp_h_bf16=%p (16B) Out_h_i8=%p (8B) W_gu_sr=%p (2B)\n",
            Head_x_i8, W_gu_q, Tmp_h_bf16, Out_h_i8, W_gu_sr);
    std::abort();
  }
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int num_nblk = D_exp >> 6;
  const int64_t grid_x = static_cast<int64_t>(num_tiles) * num_nblk;
  if (grid_x <= 0 || grid_x > INT32_MAX) {
    fprintf(stderr,
            "[magi2_moe_int8] gate_up_w4 grid overflow: num_tiles=%d num_nblk=%d grid_x=%lld\n",
            num_tiles, num_nblk, static_cast<long long>(grid_x));
    std::abort();
  }
  const dim3 grid(static_cast<unsigned>(grid_x));
  if (Tok_idx_i32_opt != nullptr) {
    static std::atomic<uint32_t> attr_mask_gu_w4_i{0u};
    if (!track || !(attr_mask_gu_w4_i.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_w4_sim64<true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
      if (track) attr_mask_gu_w4_i.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_gate_up_swiglu_w4_sim64<true><<<grid, 256, 49152, st>>>(
        static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
        static_cast<const int32_t*>(Tok_idx_i32_opt),
        static_cast<const uint8_t*>(W_gu_q), static_cast<const uint8_t*>(W_gu_sr),
        static_cast<const float*>(W_gu_sc), static_cast<const float*>(W_gu_cb),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<uint16_t*>(Tmp_h_bf16), D_in, D_exp);
    CK_LAUNCH();
  } else {
    static std::atomic<uint32_t> attr_mask_gu_w4_c{0u};
    if (!track || !(attr_mask_gu_w4_c.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_gate_up_swiglu_w4_sim64<false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
      if (track) attr_mask_gu_w4_c.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_gate_up_swiglu_w4_sim64<false><<<grid, 256, 49152, st>>>(
        static_cast<const int8_t*>(Head_x_i8), static_cast<const float*>(Head_x_scales),
        static_cast<const int32_t*>(Tok_idx_i32_opt),
        static_cast<const uint8_t*>(W_gu_q), static_cast<const uint8_t*>(W_gu_sr),
        static_cast<const float*>(W_gu_sc), static_cast<const float*>(W_gu_cb),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<uint16_t*>(Tmp_h_bf16), D_in, D_exp);
    CK_LAUNCH();
  }
  launch_fwht256_to_i8_pertok(
      static_cast<const uint16_t*>(Tmp_h_bf16), static_cast<int8_t*>(Out_h_i8),
      static_cast<float*>(Out_h_scales), M, D_exp, D_exp, st);
  CK_LAUNCH();
}

void magi2_moe_down_scatter_w4_64x256_pertok(const void* H_i8, const void* H_scales,
                                             const void* W_dn_q, const void* W_dn_sr,
                                             const void* W_dn_sc, const void* W_dn_cb,
                                             const void* E_ids, const void* Tile_table, int num_tiles,
                                             const void* Tok_idx_i32_opt, const void* Wts_f32_opt,
                                             void* Out_ptr, int64_t dst_row_stride,
                                             int M, int D_out, int D_exp, void* stream) {
  if (M <= 0 || num_tiles <= 0) return;
  if (D_exp < 128 || (D_exp & 63) != 0 || D_out < 256 || (D_out & 255) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] bad down_w4 dims: D_exp=%d (>=128, 64-aligned), "
            "D_out=%d (>=256, 256-aligned)\n",
            D_exp, D_out);
    std::abort();
  }
  if ((Tok_idx_i32_opt == nullptr) != (Wts_f32_opt == nullptr)) {
    fprintf(stderr,
            "[magi2_moe_int8] down_w4 requires Tok_idx_i32_opt and Wts_f32_opt both NULL or both non-NULL\n");
    std::abort();
  }
  if (Tok_idx_i32_opt != nullptr && dst_row_stride < D_out) {
    fprintf(stderr,
            "[magi2_moe_int8] down_w4 scatter requires dst_row_stride >= D_out (got %lld < %d)\n",
            static_cast<long long>(dst_row_stride), D_out);
    std::abort();
  }
  if (!H_i8 || !H_scales || !W_dn_q || !W_dn_sr || !W_dn_sc || !W_dn_cb || !E_ids ||
      !Tile_table || !Out_ptr) {
    fprintf(stderr, "[magi2_moe_int8] down_w4 NULL pointer argument\n");
    std::abort();
  }
  const bool scatter_f32 = (Tok_idx_i32_opt != nullptr);
  if ((reinterpret_cast<uintptr_t>(H_i8) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(W_dn_q) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(W_dn_sr) & 1u) != 0 ||
      (reinterpret_cast<uintptr_t>(Out_ptr) & (scatter_f32 ? 3u : 15u)) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] down_w4 misaligned ptr: H_i8=%p (16B) W_dn_q=%p (16B) "
            "W_dn_sr=%p (2B) Out_ptr=%p (%s)\n",
            H_i8, W_dn_q, W_dn_sr, Out_ptr,
            scatter_f32 ? "4B f32 scatter" : "16B bf16 uint4");
    std::abort();
  }
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int num_nblk = D_out >> 8;
  const int64_t grid_x = static_cast<int64_t>(num_tiles) * 2 * num_nblk;
  if (grid_x <= 0 || grid_x > INT32_MAX) {
    fprintf(stderr,
            "[magi2_moe_int8] down_w4 grid overflow: num_tiles=%d num_nblk=%d grid_x=%lld\n",
            num_tiles, num_nblk, static_cast<long long>(grid_x));
    std::abort();
  }
  const dim3 grid(static_cast<unsigned>(grid_x));
  if (Tok_idx_i32_opt != nullptr && Wts_f32_opt != nullptr) {
    static std::atomic<uint32_t> attr_mask_dn_w4_s{0u};
    if (!track || !(attr_mask_dn_w4_s.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_w4_64x256_pertok<true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 61440));
      if (track) attr_mask_dn_w4_s.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_down_scatter_w4_64x256_pertok<true><<<grid, 256, 61440, st>>>(
        static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales),
        static_cast<const uint8_t*>(W_dn_q), static_cast<const uint8_t*>(W_dn_sr),
        static_cast<const float*>(W_dn_sc), static_cast<const float*>(W_dn_cb),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
        Out_ptr, dst_row_stride, D_out, D_exp);
    CK_LAUNCH();
  } else {
    static std::atomic<uint32_t> attr_mask_dn_w4_n{0u};
    if (!track || !(attr_mask_dn_w4_n.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_moe_down_scatter_w4_64x256_pertok<false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 61440));
      if (track) attr_mask_dn_w4_n.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_moe_down_scatter_w4_64x256_pertok<false><<<grid, 256, 61440, st>>>(
        static_cast<const int8_t*>(H_i8), static_cast<const float*>(H_scales),
        static_cast<const uint8_t*>(W_dn_q), static_cast<const uint8_t*>(W_dn_sr),
        static_cast<const float*>(W_dn_sc), static_cast<const float*>(W_dn_cb),
        static_cast<const int32_t*>(E_ids), static_cast<const int32_t*>(Tile_table), num_tiles,
        static_cast<const int32_t*>(Tok_idx_i32_opt), static_cast<const float*>(Wts_f32_opt),
        Out_ptr, dst_row_stride, D_out, D_exp);
    CK_LAUNCH();
  }
}

void magi2_w4a8_linear_i8_bf16(const void* X_bf16, const void* W_q, const void* W_sr,
                               const void* W_sc, const void* W_cb,
                               void* X_i8_ws, void* X_sc_ws, void* Out_bf16,
                               int M, int N, int K, int rot_size, int reuse_x_i8,
                               float beta, void* stream) {
  if (M <= 0 || N <= 0) return;
  if (K < 128 || (K & 63) != 0) {
    fprintf(stderr, "[magi2_moe_int8] bad w4a8_linear K=%d (must be >=128 and 64-aligned)\n", K);
    std::abort();
  }
  if (!W_q || !W_sr || !W_sc || !W_cb || !X_i8_ws || !X_sc_ws || !Out_bf16) {
    fprintf(stderr, "[magi2_moe_int8] w4a8_linear NULL weight/workspace/out pointer\n");
    std::abort();
  }
  if (!std::isfinite(beta)) {
    fprintf(stderr, "[magi2_moe_int8] w4a8_linear non-finite beta=%g\n",
            static_cast<double>(beta));
    std::abort();
  }
  if ((reinterpret_cast<uintptr_t>(X_i8_ws) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(W_q) & 15u) != 0 ||
      (reuse_x_i8 == 0 && (reinterpret_cast<uintptr_t>(X_bf16) & 15u) != 0) ||
      (reinterpret_cast<uintptr_t>(W_sr) & 1u) != 0 ||
      (reinterpret_cast<uintptr_t>(Out_bf16) & 1u) != 0) {
    fprintf(stderr,
            "[magi2_moe_int8] w4a8_linear misaligned ptr: X_i8_ws=%p (16B) W_q=%p (16B) "
            "X_bf16=%p (16B) W_sr=%p (2B) Out_bf16=%p (2B)\n",
            X_i8_ws, W_q, X_bf16, W_sr, Out_bf16);
    std::abort();
  }
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (reuse_x_i8 == 0) {
    if (!X_bf16) {
      fprintf(stderr, "[magi2_moe_int8] w4a8_linear X_bf16 is NULL with reuse_x_i8=0\n");
      std::abort();
    }
    if (rot_size == 256) {
      if ((K & 255) != 0) {
        fprintf(stderr,
                "[magi2_moe_int8] w4a8_linear rot_size=256 requires K %% 256 == 0 (got K=%d)\n",
                K);
        std::abort();
      }
      launch_fwht256_to_i8_pertok(
          static_cast<const uint16_t*>(X_bf16), static_cast<int8_t*>(X_i8_ws),
          static_cast<float*>(X_sc_ws), M, K, K, st);
      CK_LAUNCH();
    } else if (rot_size == 0) {
      k_sm80_raw_bf16_to_i8<<<M, 256, 0, st>>>(
          static_cast<const uint16_t*>(X_bf16), static_cast<int8_t*>(X_i8_ws),
          static_cast<float*>(X_sc_ws), M, K, K);
      CK_LAUNCH();
    } else {
      fprintf(stderr,
              "[magi2_moe_int8] w4a8_linear unsupported rot_size=%d (expected 0 or 256)\n",
              rot_size);
      std::abort();
    }
  }
  const int64_t num_m = (static_cast<int64_t>(M) + 127) >> 7;
  const int64_t num_n = (static_cast<int64_t>(N) + 127) >> 7;
  const int64_t grid_x = num_m * num_n;
  if (grid_x <= 0 || grid_x > INT32_MAX) {
    fprintf(stderr,
            "[magi2_moe_int8] w4a8_linear grid overflow: num_m=%lld num_n=%lld grid_x=%lld\n",
            static_cast<long long>(num_m), static_cast<long long>(num_n),
            static_cast<long long>(grid_x));
    std::abort();
  }
  const dim3 grid(static_cast<unsigned>(grid_x));
  if (beta == 0.0f) {
    static std::atomic<uint32_t> attr_mask_w4lin_n{0u};
    if (!track || !(attr_mask_w4lin_n.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_w4a8_linear_i8_bf16<false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
      if (track) attr_mask_w4lin_n.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_w4a8_linear_i8_bf16<false><<<grid, 256, 49152, st>>>(
        static_cast<const int8_t*>(X_i8_ws), static_cast<const float*>(X_sc_ws),
        static_cast<const uint8_t*>(W_q), static_cast<const uint8_t*>(W_sr),
        static_cast<const float*>(W_sc), static_cast<const float*>(W_cb),
        static_cast<uint16_t*>(Out_bf16), M, N, K, beta);
    CK_LAUNCH();
  } else {
    static std::atomic<uint32_t> attr_mask_w4lin_a{0u};
    if (!track || !(attr_mask_w4lin_a.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_w4a8_linear_i8_bf16<true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
      if (track) attr_mask_w4lin_a.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_w4a8_linear_i8_bf16<true><<<grid, 256, 49152, st>>>(
        static_cast<const int8_t*>(X_i8_ws), static_cast<const float*>(X_sc_ws),
        static_cast<const uint8_t*>(W_q), static_cast<const uint8_t*>(W_sr),
        static_cast<const float*>(W_sc), static_cast<const float*>(W_cb),
        static_cast<uint16_t*>(Out_bf16), M, N, K, beta);
    CK_LAUNCH();
  }
}

}  // extern "C"
