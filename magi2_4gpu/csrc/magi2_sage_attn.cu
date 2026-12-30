// Track B2 v3: Zero-Spill SM80 SageAttention-2 (BM=128, BN=128, Full INT8 QK^T + INT8 PV, D=128)
//
// Architecture (GA100 / CMP 170HX, sm_80, 552 TOPS INT8 TC vs 276 TFLOPS BF16 TC):
//   - BM=128, BN=128, D=128, 8 warps (256 threads), 3-stage sK[3] + sV[3] + sQ = 112 KiB SMEM
//     -> SINGLE __syncthreads() per 128 keys (only 253 syncs for 32K tokens!), 2 full 128-key blocks in flight!
//   - Cuts PV int32->fp32 accumulation (64 I2F + 64 FFMA) in HALF vs BN=64!
//   - INT32 row-max before I2F + fused log2(255) shift:
//       q = ex2.approx.ftz(fma(I2F(s_i32 - imx), sc, log2(255))) in [0, 255]
//     eliminates 64 FMUL + 32 FADD per block and removes all s_buf.f aliasing!
//   - SM80 native u8 x s8 PV MMA (P in [0,255] u8, V in [-127,127] s8).
//   - Exact Attention Sink + K-mean + V-mean compensation + 64-CTA parallel kv_stats (~0.09 ms).

#include "sm80_common.cuh"
#include "magi2_sm80_abi.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace magi2_sm80;

namespace {

constexpr float kLog2e = 1.44269504088896340736f;
constexpr float kLog2_255 = 7.9943533f;  // 2^7.9943533 = 254.99999 (< 255.5), clamped pack -> [0, 255]
constexpr int kStatSplits = 64;

struct SageWsLayout {
  size_t k_mean;
  size_t v_mean;
  size_t v_scale;
  size_t kv_part;
  size_t q_i8;
  size_t q_scale;
  size_t sink_eff;
  size_t k_i8;
  size_t k_scale;
  size_t v_i8_t;
  size_t total;
};

static inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

static inline SageWsLayout sage_ws_layout(int valid_pad, int hq, int hkv) {
  const size_t n_kblk = static_cast<size_t>(valid_pad >> 7);  // BN = 128
  SageWsLayout L{};
  size_t off = 0;
  L.k_mean = off;   off = align256(off + static_cast<size_t>(hkv) * 128 * sizeof(float));
  L.v_mean = off;   off = align256(off + static_cast<size_t>(hkv) * 128 * sizeof(float));
  L.v_scale = off;  off = align256(off + static_cast<size_t>(hkv) * 128 * sizeof(float));
  L.kv_part = off;  off = align256(off + static_cast<size_t>(hkv) * kStatSplits * 256 * sizeof(float));
  L.q_i8 = off;     off = align256(off + static_cast<size_t>(hq) * valid_pad * 128 * sizeof(int8_t));
  L.q_scale = off;  off = align256(off + static_cast<size_t>(hq) * valid_pad * sizeof(float));
  L.sink_eff = off; off = align256(off + static_cast<size_t>(hq) * valid_pad * sizeof(float));
  L.k_i8 = off;     off = align256(off + static_cast<size_t>(hkv) * valid_pad * 128 * sizeof(int8_t));
  L.k_scale = off;  off = align256(off + static_cast<size_t>(hkv) * n_kblk * sizeof(float));
  L.v_i8_t = off;   off = align256(off + static_cast<size_t>(hkv) * n_kblk * 128 * 128 * sizeof(int8_t));
  L.total = off;
  return L;
}

// NOTE: mma_u8s8 is provided by sm80_common.cuh in namespace magi2_sm80.

// Fast pack of 4 floats ALREADY scaled to [0.0f, 255.0f] -> uint32_t u8x4 (clamped!)
__device__ __forceinline__ uint32_t pack_u255_u8x4(float a, float b, float c, float d) {
  uint32_t x0, x1, x2, x3, r01, r23, out;
  asm("cvt.rni.u32.f32 %0, %1;" : "=r"(x0) : "f"(a));
  asm("cvt.rni.u32.f32 %0, %1;" : "=r"(x1) : "f"(b));
  asm("cvt.rni.u32.f32 %0, %1;" : "=r"(x2) : "f"(c));
  asm("cvt.rni.u32.f32 %0, %1;" : "=r"(x3) : "f"(d));
  x0 = min(x0, 255u);
  x1 = min(x1, 255u);
  x2 = min(x2, 255u);
  x3 = min(x3, 255u);
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(r01) : "r"(x0), "r"(x1));
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(r23) : "r"(x2), "r"(x3));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(r01), "r"(r23));
  return out;
}

// Masked fused log2(255) softmax exp2: padding keys on is_last contribute exact 0.0f.
__device__ __forceinline__ float sage_p_ex2(int32_t s, int32_t imx, float sc,
                                            int col, int valid, bool is_last) {
  return (!is_last || (col < valid))
             ? ex2_approx_f32(fmaf(static_cast<float>(s - imx), sc, kLog2_255))
             : 0.0f;
}

// =========================================================================
// 1. 64-CTA parallel K & V channel mean + per-channel max(|V - V_mean|)
// =========================================================================
__global__ void __launch_bounds__(256) k_sm80_sage_kv_sum_part_d128(
    const uint16_t* __restrict__ K_hnd,
    const uint16_t* __restrict__ V_hnd,
    float* __restrict__ Kv_part,
    int valid) {
  __shared__ float s_k[256];
  __shared__ float s_v[256];
  const int sp = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int d = tid & 127;
  const int half = tid >> 7;
  const int t_start = static_cast<int>((static_cast<int64_t>(valid) * sp) / kStatSplits);
  const int t_end = static_cast<int>((static_cast<int64_t>(valid) * (sp + 1)) / kStatSplits);
  const uint16_t* k_base = K_hnd + static_cast<int64_t>(kv_h) * valid * 128 + d;
  const uint16_t* v_base = V_hnd + static_cast<int64_t>(kv_h) * valid * 128 + d;

  float ks = 0.0f, vs = 0.0f;
  for (int t = t_start + half; t < t_end; t += 2) {
    ks += __uint_as_float(static_cast<uint32_t>(__ldg(k_base + static_cast<int64_t>(t) * 128)) << 16);
    vs += __uint_as_float(static_cast<uint32_t>(__ldg(v_base + static_cast<int64_t>(t) * 128)) << 16);
  }
  s_k[tid] = ks;
  s_v[tid] = vs;
  __syncthreads();
  if (half == 0) {
    float* out = Kv_part + (static_cast<int64_t>(kv_h) * kStatSplits + sp) * 256;
    out[d] = s_k[d] + s_k[128 + d];
    out[128 + d] = s_v[d] + s_v[128 + d];
  }
}

__global__ void __launch_bounds__(128) k_sm80_sage_kv_mean_reduce_d128(
    const float* __restrict__ Kv_part,
    float* __restrict__ K_mean,
    float* __restrict__ V_mean,
    int valid) {
  const int kv_h = blockIdx.x;
  const int d = threadIdx.x;
  const float* base = Kv_part + static_cast<int64_t>(kv_h) * kStatSplits * 256 + d;
  float ks = 0.0f, vs = 0.0f;
#pragma unroll
  for (int sp = 0; sp < kStatSplits; ++sp) {
    ks += base[sp * 256];
    vs += base[sp * 256 + 128];
  }
  const float inv_n = 1.0f / static_cast<float>(valid);
  K_mean[kv_h * 128 + d] = ks * inv_n;
  V_mean[kv_h * 128 + d] = vs * inv_n;
}

__global__ void __launch_bounds__(256) k_sm80_sage_v_amax_part_d128(
    const uint16_t* __restrict__ V_hnd,
    const float* __restrict__ V_mean,
    float* __restrict__ Kv_part,
    int valid) {
  __shared__ float s_m[256];
  const int sp = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int d = tid & 127;
  const int half = tid >> 7;
  const float vm = __ldg(V_mean + kv_h * 128 + d);
  const int t_start = static_cast<int>((static_cast<int64_t>(valid) * sp) / kStatSplits);
  const int t_end = static_cast<int>((static_cast<int64_t>(valid) * (sp + 1)) / kStatSplits);
  const uint16_t* v_base = V_hnd + static_cast<int64_t>(kv_h) * valid * 128 + d;

  float mx = 0.0f;
  for (int t = t_start + half; t < t_end; t += 2) {
    const float vv = __uint_as_float(static_cast<uint32_t>(__ldg(v_base + static_cast<int64_t>(t) * 128)) << 16);
    mx = fmaxf(mx, fabsf(vv - vm));
  }
  s_m[tid] = mx;
  __syncthreads();
  if (half == 0) {
    Kv_part[(static_cast<int64_t>(kv_h) * kStatSplits + sp) * 256 + d] = fmaxf(s_m[d], s_m[128 + d]);
  }
}

__global__ void __launch_bounds__(128) k_sm80_sage_v_scale_reduce_d128(
    const float* __restrict__ Kv_part,
    float* __restrict__ V_scale) {
  const int kv_h = blockIdx.x;
  const int d = threadIdx.x;
  const float* base = Kv_part + static_cast<int64_t>(kv_h) * kStatSplits * 256 + d;
  float mx = 0.0f;
#pragma unroll
  for (int sp = 0; sp < kStatSplits; ++sp) {
    mx = fmaxf(mx, base[sp * 256]);
  }
  V_scale[kv_h * 128 + d] = fmaxf(mx, 1e-12f) / 127.0f;
}

// =========================================================================
// 2. Per-row Q INT8 quantization + exact sink shift (8 warps = 8 Q rows/CTA)
// =========================================================================
__global__ void __launch_bounds__(256) k_sm80_sage_quant_q_d128(
    const uint16_t* __restrict__ Q_hnd,
    const float* __restrict__ K_mean,
    const float* __restrict__ Sinks_f32,
    int8_t* __restrict__ Q_i8,
    float* __restrict__ Q_scale,
    float* __restrict__ Sink_eff,
    int valid, int valid_pad, int hq, int repeat, float sm_scale) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int global_row = blockIdx.x * 8 + warp;
  const int total_rows = hq * valid_pad;
  if (global_row >= total_rows) return;

  const int q_h = global_row / valid_pad;
  const int t = global_row - q_h * valid_pad;
  int8_t* q_out = Q_i8 + static_cast<int64_t>(global_row) * 128 + lane * 4;
  if (t >= valid) {
    *reinterpret_cast<uint32_t*>(q_out) = 0u;
    if (lane == 0) {
      Q_scale[global_row] = 0.0f;
      Sink_eff[global_row] = 0.0f;
    }
    return;
  }

  const int kv_h = q_h / repeat;
  const uint2 qv = *reinterpret_cast<const uint2*>(
      Q_hnd + (static_cast<int64_t>(q_h) * valid + t) * 128 + lane * 4);
  const float q0 = __uint_as_float(qv.x << 16);
  const float q1 = __uint_as_float(qv.x & 0xFFFF0000u);
  const float q2 = __uint_as_float(qv.y << 16);
  const float q3 = __uint_as_float(qv.y & 0xFFFF0000u);

  const float4 kmv = *reinterpret_cast<const float4*>(K_mean + kv_h * 128 + lane * 4);
  float dot = fmaf(q0, kmv.x, fmaf(q1, kmv.y, fmaf(q2, kmv.z, q3 * kmv.w)));
  float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));

#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    dot += __shfl_xor_sync(0xffffffffu, dot, off);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }

  const float denom = fmaxf(amax, 1e-12f);
  const float inv_sc = 127.0f / denom;
  *reinterpret_cast<uint32_t*>(q_out) = pack_s8x4(
      float_to_s8_rn(q0 * inv_sc), float_to_s8_rn(q1 * inv_sc),
      float_to_s8_rn(q2 * inv_sc), float_to_s8_rn(q3 * inv_sc));

  if (lane == 0) {
    Q_scale[global_row] = denom / 127.0f;
    Sink_eff[global_row] = __ldg(Sinks_f32 + q_h) - dot * sm_scale;
  }
}

// =========================================================================
// 3. Block-128 K-smoothed INT8 quantization (1 CTA = 128 K tokens)
// =========================================================================
__global__ void __launch_bounds__(256) k_sm80_sage_quant_k_blk128_d128(
    const uint16_t* __restrict__ K_hnd,
    const float* __restrict__ K_mean,
    int8_t* __restrict__ K_i8,
    float* __restrict__ K_scale,
    int valid, int valid_pad, int n_kblk) {
  __shared__ float s_km[128];
  __shared__ float s_max[8];

  const int blk = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = lane * 4;
  if (tid < 128) s_km[tid] = __ldg(K_mean + kv_h * 128 + tid);
  __syncthreads();

  const float km0 = s_km[d + 0];
  const float km1 = s_km[d + 1];
  const float km2 = s_km[d + 2];
  const float km3 = s_km[d + 3];
  const int k_base = blk * 128;
  const uint16_t* k_hnd_base = K_hnd + static_cast<int64_t>(kv_h) * valid * 128;

  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k_row = k_base + warp * 16 + i;
    if (k_row < valid) {
      const uint2 kv = *reinterpret_cast<const uint2*>(k_hnd_base + static_cast<int64_t>(k_row) * 128 + d);
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.x << 16) - km0));
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.x & 0xFFFF0000u) - km1));
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.y << 16) - km2));
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.y & 0xFFFF0000u) - km3));
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_max[warp] = local_max;
  __syncthreads();
  if (tid == 0) {
    float m = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, s_max[w]);
    s_max[0] = fmaxf(m, 1e-12f);
  }
  __syncthreads();
  const float denom = s_max[0];
  const float inv_sc = 127.0f / denom;

  int8_t* k_i8_base = K_i8 + static_cast<int64_t>(kv_h) * valid_pad * 128;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k_row = k_base + warp * 16 + i;
    uint32_t packed = 0u;
    if (k_row < valid) {
      const uint2 kv = *reinterpret_cast<const uint2*>(k_hnd_base + static_cast<int64_t>(k_row) * 128 + d);
      packed = pack_s8x4(
          float_to_s8_rn((__uint_as_float(kv.x << 16) - km0) * inv_sc),
          float_to_s8_rn((__uint_as_float(kv.x & 0xFFFF0000u) - km1) * inv_sc),
          float_to_s8_rn((__uint_as_float(kv.y << 16) - km2) * inv_sc),
          float_to_s8_rn((__uint_as_float(kv.y & 0xFFFF0000u) - km3) * inv_sc));
    }
    *reinterpret_cast<uint32_t*>(k_i8_base + static_cast<int64_t>(k_row) * 128 + d) = packed;
  }
  if (tid == 0) K_scale[static_cast<int64_t>(kv_h) * n_kblk + blk] = denom / 127.0f;
}

// =========================================================================
// 4. V per-channel INT8 quant + block-128 transpose + m16n8k32 perm_k layout
//    Output V_i8_t: [hkv, n_kblk, 128, 128] int8 (16 KiB/block, 128-byte rows!)
//    1 CTA = 128 K tokens (processed in two 64-key SMEM halves so SMEM stays 9.5 KiB!)
// =========================================================================
__global__ void __launch_bounds__(256) k_sm80_sage_quant_v_trans_blk128_d128(
    const uint16_t* __restrict__ V_hnd,
    const float* __restrict__ V_mean,
    const float* __restrict__ V_scale,
    int8_t* __restrict__ V_i8_t,
    int valid, int n_kblk) {
  __shared__ float s_vm[128];
  __shared__ float s_inv[128];
  __shared__ int8_t s_v[64][132];

  const int blk = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < 128) {
    s_vm[tid] = __ldg(V_mean + kv_h * 128 + tid);
    s_inv[tid] = 1.0f / __ldg(V_scale + kv_h * 128 + tid);
  }
  __syncthreads();

  const uint16_t* v_base = V_hnd + static_cast<int64_t>(kv_h) * valid * 128;
  const int d4 = lane * 4;
  const float vm0 = s_vm[d4 + 0], inv0 = s_inv[d4 + 0];
  const float vm1 = s_vm[d4 + 1], inv1 = s_inv[d4 + 1];
  const float vm2 = s_vm[d4 + 2], inv2 = s_inv[d4 + 2];
  const float vm3 = s_vm[d4 + 3], inv3 = s_inv[d4 + 3];
  int8_t* out_blk = V_i8_t + (static_cast<int64_t>(kv_h) * n_kblk + blk) * (128 * 128);

#pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int k_base = blk * 128 + half * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rk = warp * 8 + i;
      const int k_row = k_base + rk;
      uint32_t packed = 0u;
      if (k_row < valid) {
        const uint2 vv = *reinterpret_cast<const uint2*>(v_base + static_cast<int64_t>(k_row) * 128 + d4);
        packed = pack_s8x4(
            float_to_s8_rn((__uint_as_float(vv.x << 16) - vm0) * inv0),
            float_to_s8_rn((__uint_as_float(vv.x & 0xFFFF0000u) - vm1) * inv1),
            float_to_s8_rn((__uint_as_float(vv.y << 16) - vm2) * inv2),
            float_to_s8_rn((__uint_as_float(vv.y & 0xFFFF0000u) - vm3) * inv3));
      }
      *reinterpret_cast<uint32_t*>(&s_v[rk][d4]) = packed;
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int chunk = c * 256 + tid;     // 0..511 (16B chunks of [128, 64])
      const int d_row = chunk >> 2;        // 0..127
      const int p16 = (chunk & 3) << 4;    // 0, 16, 32, 48
      uint32_t words[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int k0 = p16 + 2 * t;
        const int k1 = k0 + 1;
        const int k2 = k0 + 8;
        const int k3 = k0 + 9;
        words[t] = pack_s8x4(s_v[k0][d_row], s_v[k1][d_row], s_v[k2][d_row], s_v[k3][d_row]);
      }
      *reinterpret_cast<uint4*>(out_blk + d_row * 128 + half * 64 + p16) =
          make_uint4(words[0], words[1], words[2], words[3]);
    }
    if (half == 0) __syncthreads();
  }
}

// =========================================================================
// 5. SageAttention-2 Flash Kernel: BM=128, BN=128, D=128 (INT8 QK^T + INT8 PV)
//    3-stage sK[3][128x128] (48 KiB) + sV[3][128x128] (48 KiB) + sQ (16 KiB) = 112 KiB
//    SINGLE __syncthreads() per 128 keys! INT32-max + fused log2(127) softmax!
//    256 threads (8 warps), <=255 regs, 0 bytes stack, 0 bytes spill!
// =========================================================================
__global__ void __launch_bounds__(256, 1) k_sm80_sage2_flash_attn_d128(
    const int8_t* __restrict__ Q_i8,
    const float* __restrict__ Q_scale,
    const float* __restrict__ Sink_eff,
    const int8_t* __restrict__ K_i8,
    const float* __restrict__ K_scale,
    const int8_t* __restrict__ V_i8_t,
    const float* __restrict__ V_mean,
    const float* __restrict__ V_scale,
    uint16_t* __restrict__ Out_shd,
    int valid, int valid_pad, int n_kblk, int repeat,
    int out_h_lo, int out_h_tot, float sm_scale) {
  extern __shared__ uint8_t smem[];
  int8_t* sQ = reinterpret_cast<int8_t*>(smem);                 // 128 * 128 = 16384 B
  int8_t* sK = reinterpret_cast<int8_t*>(smem + 16384);         // 3 * 16384 = 49152 B
  int8_t* sV = reinterpret_cast<int8_t*>(smem + 65536);         // 3 * 16384 = 49152 B
  // Total = 114688 B (112 KiB <= 164 KiB on SM80!)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int m0 = blockIdx.x * 128;
  const int q_h = blockIdx.y;
  const int kv_h = q_h / repeat;
  const int r0 = warp * 16 + groupID;
  const int r1 = r0 + 8;
  const int64_t q_row0 = static_cast<int64_t>(q_h) * valid_pad + m0 + r0;
  const int64_t q_row1 = static_cast<int64_t>(q_h) * valid_pad + m0 + r1;

  // Load sQ [128, 128] once (4 x 16B/thread)
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int chunk = c * 256 + tid;
    const int row = chunk >> 3;
    const int c16 = chunk & 7;
    const bool ok = (m0 + row) < valid;
    cp_async16(sQ + row * 128 + swizzle_c16_8(row, c16) * 16,
               ok ? (Q_i8 + (static_cast<int64_t>(q_h) * valid_pad + m0 + row) * 128 + c16 * 16) : Q_i8,
               ok);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  float o_acc[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) o_acc[dt][j] = 0.0f;
  }

  float m_i0 = (m0 + r0 < valid) ? (__ldg(Sink_eff + q_row0) * kLog2e) : 0.0f;
  float m_i1 = (m0 + r1 < valid) ? (__ldg(Sink_eff + q_row1) * kLog2e) : 0.0f;
  float l_i0 = 1.0f;
  float l_i1 = 1.0f;
  const float q_sc0 = __ldg(Q_scale + q_row0) * sm_scale * kLog2e;
  const float q_sc1 = __ldg(Q_scale + q_row1) * sm_scale * kLog2e;

  // Preload kb=0 and kb=1 into stages 0 and 1 (4 x 16B/thread for 16 KiB sK + 4 x 16B/thread for 16 KiB sV)
  const int pre_n = (n_kblk < 2) ? n_kblk : 2;
  for (int kb0 = 0; kb0 < pre_n; ++kb0) {
    int8_t* sk = sK + kb0 * 16384;
    int8_t* sv = sV + kb0 * 16384;
    const int64_t k_blk_base = (static_cast<int64_t>(kv_h) * valid_pad + kb0 * 128) * 128;
    const int64_t v_blk_base = (static_cast<int64_t>(kv_h) * n_kblk + kb0) * 16384;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int chunk = c * 256 + tid;
      const int row = chunk >> 3;  // 0..127
      const int c16 = chunk & 7;   // 0..7
      const int swz = swizzle_c16_8(row, c16);
      cp_async16(sk + row * 128 + swz * 16, K_i8 + k_blk_base + row * 128 + c16 * 16, true);
      cp_async16(sv + row * 128 + swz * 16, V_i8_t + v_blk_base + row * 128 + c16 * 16, true);
    }
    cp_commit();
  }

  int st = 0;
  int pst = 2;

#pragma unroll 1
  for (int kb = 0; kb < n_kblk; ++kb) {
    if (kb + 1 < n_kblk) {
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();  // SINGLE sync per 128 keys!

    const int pf = kb + 2;
    if (pf < n_kblk) {
      int8_t* sk_p = sK + pst * 16384;
      int8_t* sv_p = sV + pst * 16384;
      const int64_t k_blk_base = (static_cast<int64_t>(kv_h) * valid_pad + pf * 128) * 128;
      const int64_t v_blk_base = (static_cast<int64_t>(kv_h) * n_kblk + pf) * 16384;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int chunk = c * 256 + tid;
        const int row = chunk >> 3;
        const int c16 = chunk & 7;
        const int swz = swizzle_c16_8(row, c16);
        cp_async16(sk_p + row * 128 + swz * 16, K_i8 + k_blk_base + row * 128 + c16 * 16, true);
        cp_async16(sv_p + row * 128 + swz * 16, V_i8_t + v_blk_base + row * 128 + c16 * 16, true);
      }
      cp_commit();
    }

    const int8_t* sk_cur = sK + st * 16384;
    const int8_t* sv_cur = sV + st * 16384;

    // ---- Stage 1: QK^T [16, 128] via 64 mma_s8 (software-pipelined ldsm_x4!) ----
    int32_t s_i32[16][4];
#pragma unroll
    for (int ti = 0; ti < 16; ++ti) {
#pragma unroll
      for (int j = 0; j < 4; ++j) s_i32[ti][j] = 0;
    }
#pragma unroll 1
    for (int kd = 0; kd < 4; ++kd) {
      const int a_row = warp * 16 + (lane & 15);
      const int a_c16 = (lane >> 4) + 2 * kd;
      const int b_c16 = ((lane >> 3) & 1) + 2 * kd;
      const int b_base = ((lane >> 4) * 8) + (lane & 7);
      uint32_t a[4], b_cur[4], b_nxt[4];
      ldsm_x4(a, sQ + a_row * 128 + swizzle_c16_8(a_row, a_c16) * 16);
      ldsm_x4(b_cur, sk_cur + b_base * 128 + swizzle_c16_8(b_base, b_c16) * 16);

#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        if (nt < 7) {
          const int brn = b_base + (nt + 1) * 16;
          ldsm_x4(b_nxt, sk_cur + brn * 128 + swizzle_c16_8(brn, b_c16) * 16);
        }
        mma_s8(s_i32[2 * nt], a, b_cur[0], b_cur[1]);
        mma_s8(s_i32[2 * nt + 1], a, b_cur[2], b_cur[3]);
        if (nt < 7) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
          b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    // ---- Stage 2: INT32 row-max + fused log2(127) softmax -> p_i8[4][4] ----
    const float k_sc = __ldg(K_scale + static_cast<int64_t>(kv_h) * n_kblk + kb);
    const float sc0 = q_sc0 * k_sc;
    const float sc1 = q_sc1 * k_sc;
    const bool is_last = (kb == n_kblk - 1);

    int32_t imx0 = -1000000000;
    int32_t imx1 = -1000000000;
    if (!is_last) {
#pragma unroll
      for (int ti = 0; ti < 16; ++ti) {
        imx0 = max(imx0, max(s_i32[ti][0], s_i32[ti][1]));
        imx1 = max(imx1, max(s_i32[ti][2], s_i32[ti][3]));
      }
    } else {
#pragma unroll
      for (int ti = 0; ti < 16; ++ti) {
        const int col = kb * 128 + ti * 8 + 2 * tid_in_group;
        if (col >= valid) {
          s_i32[ti][0] = -1000000000;
          s_i32[ti][2] = -1000000000;
        }
        if (col + 1 >= valid) {
          s_i32[ti][1] = -1000000000;
          s_i32[ti][3] = -1000000000;
        }
        imx0 = max(imx0, max(s_i32[ti][0], s_i32[ti][1]));
        imx1 = max(imx1, max(s_i32[ti][2], s_i32[ti][3]));
      }
    }
    imx0 = max(imx0, __shfl_xor_sync(0xffffffffu, imx0, 1));
    imx0 = max(imx0, __shfl_xor_sync(0xffffffffu, imx0, 2));
    imx1 = max(imx1, __shfl_xor_sync(0xffffffffu, imx1, 1));
    imx1 = max(imx1, __shfl_xor_sync(0xffffffffu, imx1, 2));

    const float mx0 = static_cast<float>(imx0) * sc0;
    const float mx1 = static_cast<float>(imx1) * sc1;
    const float m_new0 = fmaxf(m_i0, mx0);
    const float m_new1 = fmaxf(m_i1, mx1);
    if (__any_sync(0xffffffffu, (m_new0 > m_i0) || (m_new1 > m_i1))) {
      const float alpha0 = ex2_approx_f32(m_i0 - m_new0);
      const float alpha1 = ex2_approx_f32(m_i1 - m_new1);
      l_i0 *= alpha0;
      l_i1 *= alpha1;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] *= alpha0;
        o_acc[dt][1] *= alpha0;
        o_acc[dt][2] *= alpha1;
        o_acc[dt][3] *= alpha1;
      }
    }

    // ---- Stage 2: fused log2(255) softmax -> p_i8[4][4] (kills s_i32 before PV!) ----
    const float pv_sc0 = ex2_approx_f32(mx0 - m_new0) * (1.0f / 255.0f);
    const float pv_sc1 = ex2_approx_f32(mx1 - m_new1) * (1.0f / 255.0f);
    m_i0 = m_new0;
    m_i1 = m_new1;

    uint32_t p_i8[4][4];
    float rs0 = 0.0f;
    float rs1 = 0.0f;
#pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
      const int b0 = kp * 4;
      const int col0 = kb * 128 + b0 * 8 + 2 * tid_in_group;
      {
        const float q0 = sage_p_ex2(s_i32[b0 + 0][0], imx0, sc0, col0, valid, is_last);
        const float q1 = sage_p_ex2(s_i32[b0 + 0][1], imx0, sc0, col0 + 1, valid, is_last);
        const float q2 = sage_p_ex2(s_i32[b0 + 1][0], imx0, sc0, col0 + 8, valid, is_last);
        const float q3 = sage_p_ex2(s_i32[b0 + 1][1], imx0, sc0, col0 + 9, valid, is_last);
        p_i8[kp][0] = pack_u255_u8x4(q0, q1, q2, q3);
        rs0 += (q0 + q1) + (q2 + q3);
      }
      {
        const float q0 = sage_p_ex2(s_i32[b0 + 0][2], imx1, sc1, col0, valid, is_last);
        const float q1 = sage_p_ex2(s_i32[b0 + 0][3], imx1, sc1, col0 + 1, valid, is_last);
        const float q2 = sage_p_ex2(s_i32[b0 + 1][2], imx1, sc1, col0 + 8, valid, is_last);
        const float q3 = sage_p_ex2(s_i32[b0 + 1][3], imx1, sc1, col0 + 9, valid, is_last);
        p_i8[kp][1] = pack_u255_u8x4(q0, q1, q2, q3);
        rs1 += (q0 + q1) + (q2 + q3);
      }
      {
        const float q0 = sage_p_ex2(s_i32[b0 + 2][0], imx0, sc0, col0 + 16, valid, is_last);
        const float q1 = sage_p_ex2(s_i32[b0 + 2][1], imx0, sc0, col0 + 17, valid, is_last);
        const float q2 = sage_p_ex2(s_i32[b0 + 3][0], imx0, sc0, col0 + 24, valid, is_last);
        const float q3 = sage_p_ex2(s_i32[b0 + 3][1], imx0, sc0, col0 + 25, valid, is_last);
        p_i8[kp][2] = pack_u255_u8x4(q0, q1, q2, q3);
        rs0 += (q0 + q1) + (q2 + q3);
      }
      {
        const float q0 = sage_p_ex2(s_i32[b0 + 2][2], imx1, sc1, col0 + 16, valid, is_last);
        const float q1 = sage_p_ex2(s_i32[b0 + 2][3], imx1, sc1, col0 + 17, valid, is_last);
        const float q2 = sage_p_ex2(s_i32[b0 + 3][2], imx1, sc1, col0 + 24, valid, is_last);
        const float q3 = sage_p_ex2(s_i32[b0 + 3][3], imx1, sc1, col0 + 25, valid, is_last);
        p_i8[kp][3] = pack_u255_u8x4(q0, q1, q2, q3);
        rs1 += (q0 + q1) + (q2 + q3);
      }
    }
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
    l_i0 = fmaf(rs0, pv_sc0, l_i0);
    l_i1 = fmaf(rs1, pv_sc1, l_i1);

    // ---- Stage 3: PV [16, 128] in two D=64 halves (pv_i32[8][4] = 32 regs -> ~175 peak regs, ILP!) ----
    const int b_base0 = ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
      int32_t pv_i32[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) pv_i32[nt][j] = 0;
      }
      const int b_base = dh * 64 + b_base0;
#pragma unroll
      for (int kp = 0; kp < 4; ++kp) {
        const int b_c16 = ((lane >> 3) & 1) + 2 * kp;
        uint32_t b_cur[4], b_nxt[4];
        ldsm_x4(b_cur, sv_cur + b_base * 128 + swizzle_c16_8(b_base, b_c16) * 16);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if (nt < 3) {
            const int brn = b_base + (nt + 1) * 16;
            ldsm_x4(b_nxt, sv_cur + brn * 128 + swizzle_c16_8(brn, b_c16) * 16);
          }
          mma_u8s8(pv_i32[2 * nt], p_i8[kp], b_cur[0], b_cur[1]);
          mma_u8s8(pv_i32[2 * nt + 1], p_i8[kp], b_cur[2], b_cur[3]);
          if (nt < 3) {
            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int odt = dh * 8 + nt;
        o_acc[odt][0] = fmaf(static_cast<float>(pv_i32[nt][0]), pv_sc0, o_acc[odt][0]);
        o_acc[odt][1] = fmaf(static_cast<float>(pv_i32[nt][1]), pv_sc0, o_acc[odt][1]);
        o_acc[odt][2] = fmaf(static_cast<float>(pv_i32[nt][2]), pv_sc1, o_acc[odt][2]);
        o_acc[odt][3] = fmaf(static_cast<float>(pv_i32[nt][3]), pv_sc1, o_acc[odt][3]);
      }
    }

    st = (st == 2) ? 0 : (st + 1);
    pst = (pst == 2) ? 0 : (pst + 1);
  }

  // Epilogue: normalize by l_i, apply per-channel V_scale, add exact (1 - p_sink)*V_mean
  const float inv_l0 = 1.0f / l_i0;
  const float inv_l1 = 1.0f / l_i1;
  const float sink0_log2 = (m0 + r0 < valid) ? (__ldg(Sink_eff + q_row0) * kLog2e) : 0.0f;
  const float sink1_log2 = (m0 + r1 < valid) ? (__ldg(Sink_eff + q_row1) * kLog2e) : 0.0f;
  const float w_vm0 = 1.0f - exp2f(sink0_log2 - m_i0) * inv_l0;
  const float w_vm1 = 1.0f - exp2f(sink1_log2 - m_i1) * inv_l1;
  const float* vm_ptr = V_mean + kv_h * 128;
  const float* vs_ptr = V_scale + kv_h * 128;
  const int64_t out_base0 = (static_cast<int64_t>(m0 + r0) * out_h_tot + (out_h_lo + q_h)) * 128;
  const int64_t out_base1 = (static_cast<int64_t>(m0 + r1) * out_h_tot + (out_h_lo + q_h)) * 128;
  const bool ok_r0 = (m0 + r0) < valid;
  const bool ok_r1 = (m0 + r1) < valid;

#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int idx = 2 * dt + t;
      const int col = dt * 16 + t * 8 + 2 * tid_in_group;
      const float vs0 = __ldg(vs_ptr + col);
      const float vs1 = __ldg(vs_ptr + col + 1);
      const float vm0 = __ldg(vm_ptr + col);
      const float vm1 = __ldg(vm_ptr + col + 1);
      if (ok_r0) {
        *reinterpret_cast<uint32_t*>(Out_shd + out_base0 + col) = pack_bf16x2_rn(
            fmaf(o_acc[idx][0] * inv_l0, vs0, w_vm0 * vm0),
            fmaf(o_acc[idx][1] * inv_l0, vs1, w_vm0 * vm1));
      }
      if (ok_r1) {
        *reinterpret_cast<uint32_t*>(Out_shd + out_base1 + col) = pack_bf16x2_rn(
            fmaf(o_acc[idx][2] * inv_l1, vs0, w_vm1 * vm0),
            fmaf(o_acc[idx][3] * inv_l1, vs1, w_vm1 * vm1));
      }
    }
  }
}

// =========================================================================
// 6. v0.4 v4: 2-CTA BM=64, BN=128 paired-block Dense/Sparse Sage-2 (+ BN=64 sparse fallback)
//    + Unified Strided Quant + Native Block-Sparse
// =========================================================================
constexpr float kLog2_254 = 7.9940f;        // 2^7.9940 = 254.9376 (< 255)
constexpr float kInvP254 = 1.0f / 254.9376f;

struct SageV4WsLayout {
  size_t k_mean;
  size_t v_mean;
  size_t v_scale;
  size_t kv_part;
  size_t k_i8;
  size_t k_scale;
  size_t v_i8_t;
  size_t k_blk_mean;
  size_t q_i8;
  size_t q_scale;
  size_t sink_eff;
  size_t q_blk_mean;
  size_t active_k_idx;
  size_t active_k_count;
  size_t total;
};

// CRITICAL kv_shared_reuse invariant: ALL KV buffer offsets depend ONLY on (valid_pad_k, hkv),
// NEVER on hq or enable_sparse. k_blk_mean is reserved unconditionally (tiny) so chunk 0 and
// chunk 1 always agree on every KV offset.
static inline SageV4WsLayout sage_v4_ws_layout(int valid, int hq, int hkv, bool enable_sparse) {
  const int valid_pad_q = ((valid + 127) / 128) * 128;
  const int valid_pad_k = ((valid + 63) / 64) * 64;
  const int n_qblk = valid_pad_q >> 7;
  const int n_kblk = valid_pad_k >> 6;
  SageV4WsLayout L{};
  size_t off = 0;
  L.k_mean = off;      off = align256(off + static_cast<size_t>(hkv) * 128 * sizeof(float));
  L.v_mean = off;      off = align256(off + static_cast<size_t>(hkv) * 128 * sizeof(float));
  L.v_scale = off;     off = align256(off + static_cast<size_t>(hkv) * 128 * sizeof(float));
  L.kv_part = off;     off = align256(off + static_cast<size_t>(hkv) * kStatSplits * 512 * sizeof(float));
  L.k_i8 = off;        off = align256(off + static_cast<size_t>(hkv) * valid_pad_k * 128 * sizeof(int8_t));
  L.k_scale = off;     off = align256(off + static_cast<size_t>(hkv) * n_kblk * sizeof(float));
  L.v_i8_t = off;      off = align256(off + static_cast<size_t>(hkv) * n_kblk * 128 * 64 * sizeof(int8_t));
  L.k_blk_mean = off;  off = align256(off + static_cast<size_t>(hkv) * n_kblk * 128 * sizeof(float));
  L.q_i8 = off;        off = align256(off + static_cast<size_t>(hq) * valid_pad_q * 128 * sizeof(int8_t));
  L.q_scale = off;     off = align256(off + static_cast<size_t>(hq) * valid_pad_q * sizeof(float));
  L.sink_eff = off;    off = align256(off + static_cast<size_t>(hq) * valid_pad_q * sizeof(float));
  if (enable_sparse) {
    L.q_blk_mean = off;     off = align256(off + static_cast<size_t>(hq) * n_qblk * 128 * sizeof(float));
    L.active_k_idx = off;   off = align256(off + static_cast<size_t>(hq) * n_qblk * n_kblk * sizeof(int32_t));
    L.active_k_count = off; off = align256(off + static_cast<size_t>(hq) * n_qblk * sizeof(int32_t));
  }
  L.total = off;
  return L;
}

// ---- Unified strided KV stats (HND: h_stride=valid*128, t_stride=128;
//      packed SHD: h_stride=128, t_stride=stride_h*128) ----
// Single-pass (K_sum, V_sum, V_min, V_max) -> exact (K_mean, V_mean, V_scale):
// max_t |v[t,d] - v_mean[d]| == max(v_max[d] - v_mean[d], v_mean[d] - v_min[d]).
// Eliminates the 2nd full HBM read of V (4 stat launches -> 2).
__global__ void __launch_bounds__(256) k_sm80_sage_v4_kv_sum_minmax_part_d128(
    const uint16_t* __restrict__ K_base,
    const uint16_t* __restrict__ V_base,
    float* __restrict__ Kv_part,
    int valid, int64_t h_stride, int64_t t_stride) {
  __shared__ float s_k[256], s_v[256], s_vmin[256], s_vmax[256];
  const int sp = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int d = tid & 127;
  const int half = tid >> 7;
  const int t_start = static_cast<int>((static_cast<int64_t>(valid) * sp) / kStatSplits);
  const int t_end = static_cast<int>((static_cast<int64_t>(valid) * (sp + 1)) / kStatSplits);
  const uint16_t* kp = K_base + static_cast<int64_t>(kv_h) * h_stride + d;
  const uint16_t* vp = V_base + static_cast<int64_t>(kv_h) * h_stride + d;

  float ks = 0.0f, vs = 0.0f, vmn = INFINITY, vmx = -INFINITY;
  for (int t = t_start + half; t < t_end; t += 2) {
    const int64_t toff = static_cast<int64_t>(t) * t_stride;
    ks += __uint_as_float(static_cast<uint32_t>(__ldg(kp + toff)) << 16);
    const float vv = __uint_as_float(static_cast<uint32_t>(__ldg(vp + toff)) << 16);
    vs += vv;
    vmn = fminf(vmn, vv);
    vmx = fmaxf(vmx, vv);
  }
  s_k[tid] = ks;
  s_v[tid] = vs;
  s_vmin[tid] = vmn;
  s_vmax[tid] = vmx;
  __syncthreads();
  if (half == 0) {
    float* out = Kv_part + (static_cast<int64_t>(kv_h) * kStatSplits + sp) * 512;
    out[d] = s_k[d] + s_k[128 + d];
    out[128 + d] = s_v[d] + s_v[128 + d];
    out[256 + d] = fminf(s_vmin[d], s_vmin[128 + d]);
    out[384 + d] = fmaxf(s_vmax[d], s_vmax[128 + d]);
  }
}

__global__ void __launch_bounds__(128) k_sm80_sage_v4_kv_mean_scale_reduce_d128(
    const float* __restrict__ Kv_part,
    float* __restrict__ K_mean,
    float* __restrict__ V_mean,
    float* __restrict__ V_scale,
    int valid) {
  const int kv_h = blockIdx.x;
  const int d = threadIdx.x;
  const float* base = Kv_part + static_cast<int64_t>(kv_h) * kStatSplits * 512 + d;
  float ks = 0.0f, vs = 0.0f, vmn = INFINITY, vmx = -INFINITY;
#pragma unroll
  for (int sp = 0; sp < kStatSplits; ++sp) {
    const float* p = base + sp * 512;
    ks += p[0];
    vs += p[128];
    vmn = fminf(vmn, p[256]);
    vmx = fmaxf(vmx, p[384]);
  }
  const float inv_n = 1.0f / static_cast<float>(valid);
  const float km = ks * inv_n;
  const float vm = vs * inv_n;
  const float v_amax = (vmn <= vmx) ? fmaxf(vmx - vm, vm - vmn) : 0.0f;
  K_mean[kv_h * 128 + d] = km;
  V_mean[kv_h * 128 + d] = vm;
  V_scale[kv_h * 128 + d] = fmaxf(v_amax, 1e-12f) / 127.0f;
}

// ---- Q block-128 quant + Sink_eff + optional Q_blk_mean (8 warps x 16 rows/warp) ----
__global__ void __launch_bounds__(256) k_sm80_sage_v4_quant_q_blk128_d128(
    const uint16_t* __restrict__ Q_base,
    const float* __restrict__ K_mean,
    const float* __restrict__ Sinks_f32,
    int8_t* __restrict__ Q_i8,
    float* __restrict__ Q_scale,
    float* __restrict__ Sink_eff,
    float* __restrict__ Q_blk_mean,
    int valid, int valid_pad_q, int repeat, float sm_scale,
    int64_t h_stride, int64_t t_stride) {
  __shared__ float s_qm[8][128];
  const int q_blk = blockIdx.x;
  const int q_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = lane * 4;
  const int kv_h = q_h / repeat;
  const float4 kmv = *reinterpret_cast<const float4*>(K_mean + kv_h * 128 + d);
  const uint16_t* q_h_base = Q_base + static_cast<int64_t>(q_h) * h_stride + d;
  float qm[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int q_row = q_blk * 128 + warp * 16 + i;
    const int64_t global_row = static_cast<int64_t>(q_h) * valid_pad_q + q_row;
    int8_t* q_out = Q_i8 + global_row * 128 + d;
    if (q_row < valid) {
      const uint2 qv = *reinterpret_cast<const uint2*>(q_h_base + static_cast<int64_t>(q_row) * t_stride);
      const float q0 = __uint_as_float(qv.x << 16);
      const float q1 = __uint_as_float(qv.x & 0xFFFF0000u);
      const float q2 = __uint_as_float(qv.y << 16);
      const float q3 = __uint_as_float(qv.y & 0xFFFF0000u);
      float dot = fmaf(q0, kmv.x, fmaf(q1, kmv.y, fmaf(q2, kmv.z, q3 * kmv.w)));
      float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const float denom = fmaxf(amax, 1e-12f);
      const float inv_sc = 127.0f / denom;
      *reinterpret_cast<uint32_t*>(q_out) = pack_s8x4(
          float_to_s8_rn(q0 * inv_sc), float_to_s8_rn(q1 * inv_sc),
          float_to_s8_rn(q2 * inv_sc), float_to_s8_rn(q3 * inv_sc));
      if (lane == 0) {
        Q_scale[global_row] = denom / 127.0f;
        Sink_eff[global_row] = __ldg(Sinks_f32 + q_h) - dot * sm_scale;
      }
      qm[0] += q0; qm[1] += q1; qm[2] += q2; qm[3] += q3;
    } else {
      *reinterpret_cast<uint32_t*>(q_out) = 0u;
      if (lane == 0) {
        Q_scale[global_row] = 0.0f;
        Sink_eff[global_row] = 0.0f;
      }
    }
  }
  if (Q_blk_mean != nullptr) {
    s_qm[warp][d + 0] = qm[0];
    s_qm[warp][d + 1] = qm[1];
    s_qm[warp][d + 2] = qm[2];
    s_qm[warp][d + 3] = qm[3];
    __syncthreads();
    const int w = tid >> 7;
    const int dd = tid & 127;
    float acc = 0.0f;
#pragma unroll
    for (int ww = w; ww < 8; ww += 2) acc += s_qm[ww][dd];
    s_qm[w][dd] = acc;
    __syncthreads();
    if (tid < 128) {
      const int cnt_valid = max(0, min(128, valid - q_blk * 128));
      Q_blk_mean[(static_cast<int64_t>(q_h) * (valid_pad_q >> 7) + q_blk) * 128 + tid] =
          (s_qm[0][tid] + s_qm[1][tid]) / static_cast<float>(max(cnt_valid, 1));
    }
  }
}

// ---- K block-64 smoothed INT8 quant + optional K_blk_mean (8 warps x 8 rows/warp) ----
__global__ void __launch_bounds__(256) k_sm80_sage_v4_quant_k_blk64_d128(
    const uint16_t* __restrict__ K_base,
    const float* __restrict__ K_mean,
    int8_t* __restrict__ K_i8,
    float* __restrict__ K_scale,
    float* __restrict__ K_blk_mean,
    int valid, int valid_pad_k, int n_kblk,
    int64_t h_stride, int64_t t_stride) {
  __shared__ float s_max[8];
  __shared__ float s_km_acc[8][128];
  const int blk = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = lane * 4;
  const float4 kmv = *reinterpret_cast<const float4*>(K_mean + kv_h * 128 + d);
  const uint16_t* k_h_base = K_base + static_cast<int64_t>(kv_h) * h_stride + d;
  const int k_base = blk * 64 + warp * 8;

  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int k_row = k_base + i;
    if (k_row < valid) {
      const uint2 kv = *reinterpret_cast<const uint2*>(k_h_base + static_cast<int64_t>(k_row) * t_stride);
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.x << 16) - kmv.x));
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.x & 0xFFFF0000u) - kmv.y));
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.y << 16) - kmv.z));
      local_max = fmaxf(local_max, fabsf(__uint_as_float(kv.y & 0xFFFF0000u) - kmv.w));
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_max[warp] = local_max;
  __syncthreads();
  if (tid == 0) {
    float m = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, s_max[w]);
    s_max[0] = fmaxf(m, 1e-12f);
  }
  __syncthreads();
  const float denom = s_max[0];
  const float inv_sc = 127.0f / denom;
  float km_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int8_t* k_i8_base = K_i8 + static_cast<int64_t>(kv_h) * valid_pad_k * 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int k_row = k_base + i;
    uint32_t packed = 0u;
    if (k_row < valid) {
      const uint2 kv = *reinterpret_cast<const uint2*>(k_h_base + static_cast<int64_t>(k_row) * t_stride);
      const float k0 = __uint_as_float(kv.x << 16) - kmv.x;
      const float k1 = __uint_as_float(kv.x & 0xFFFF0000u) - kmv.y;
      const float k2 = __uint_as_float(kv.y << 16) - kmv.z;
      const float k3 = __uint_as_float(kv.y & 0xFFFF0000u) - kmv.w;
      km_acc[0] += k0; km_acc[1] += k1; km_acc[2] += k2; km_acc[3] += k3;
      packed = pack_s8x4(float_to_s8_rn(k0 * inv_sc), float_to_s8_rn(k1 * inv_sc),
                         float_to_s8_rn(k2 * inv_sc), float_to_s8_rn(k3 * inv_sc));
    }
    *reinterpret_cast<uint32_t*>(k_i8_base + static_cast<int64_t>(k_row) * 128 + d) = packed;
  }
  if (tid == 0) K_scale[static_cast<int64_t>(kv_h) * n_kblk + blk] = denom / 127.0f;
  if (K_blk_mean != nullptr) {
    s_km_acc[warp][d + 0] = km_acc[0];
    s_km_acc[warp][d + 1] = km_acc[1];
    s_km_acc[warp][d + 2] = km_acc[2];
    s_km_acc[warp][d + 3] = km_acc[3];
    __syncthreads();
    const int w = tid >> 7;
    const int dd = tid & 127;
    float acc = 0.0f;
#pragma unroll
    for (int ww = w; ww < 8; ww += 2) acc += s_km_acc[ww][dd];
    s_km_acc[w][dd] = acc;
    __syncthreads();
    if (tid < 128) {
      const int cnt_valid = max(0, min(64, valid - blk * 64));
      K_blk_mean[(static_cast<int64_t>(kv_h) * n_kblk + blk) * 128 + tid] =
          (s_km_acc[0][tid] + s_km_acc[1][tid]) / static_cast<float>(max(cnt_valid, 1));
    }
  }
}

// ---- V per-channel INT8 quant + block-64 transpose -> [128, 64] (8192 B/block) ----
__global__ void __launch_bounds__(256) k_sm80_sage_v4_quant_v_trans_blk64_d128(
    const uint16_t* __restrict__ V_base,
    const float* __restrict__ V_mean,
    const float* __restrict__ V_scale,
    int8_t* __restrict__ V_i8_t,
    int valid, int n_kblk,
    int64_t h_stride, int64_t t_stride) {
  __shared__ float s_vm[128];
  __shared__ float s_inv[128];
  __shared__ int8_t s_v[64][132];
  const int blk = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d4 = lane * 4;
  if (tid < 128) {
    s_vm[tid] = __ldg(V_mean + kv_h * 128 + tid);
    s_inv[tid] = 1.0f / __ldg(V_scale + kv_h * 128 + tid);
  }
  __syncthreads();
  const uint16_t* v_h_base = V_base + static_cast<int64_t>(kv_h) * h_stride + d4;
  const float vm0 = s_vm[d4 + 0], inv0 = s_inv[d4 + 0];
  const float vm1 = s_vm[d4 + 1], inv1 = s_inv[d4 + 1];
  const float vm2 = s_vm[d4 + 2], inv2 = s_inv[d4 + 2];
  const float vm3 = s_vm[d4 + 3], inv3 = s_inv[d4 + 3];

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rk = warp * 8 + i;
    const int k_row = blk * 64 + rk;
    uint32_t packed = 0u;
    if (k_row < valid) {
      const uint2 vv = *reinterpret_cast<const uint2*>(v_h_base + static_cast<int64_t>(k_row) * t_stride);
      packed = pack_s8x4(
          float_to_s8_rn((__uint_as_float(vv.x << 16) - vm0) * inv0),
          float_to_s8_rn((__uint_as_float(vv.x & 0xFFFF0000u) - vm1) * inv1),
          float_to_s8_rn((__uint_as_float(vv.y << 16) - vm2) * inv2),
          float_to_s8_rn((__uint_as_float(vv.y & 0xFFFF0000u) - vm3) * inv3));
    }
    *reinterpret_cast<uint32_t*>(&s_v[rk][d4]) = packed;
  }
  __syncthreads();

  int8_t* out_blk = V_i8_t + (static_cast<int64_t>(kv_h) * n_kblk + blk) * (128 * 64);
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int chunk = c * 256 + tid;     // 0..511 (16B chunks of [128, 64])
    const int d_row = chunk >> 2;        // 0..127
    const int p16 = (chunk & 3) << 4;    // 0, 16, 32, 48
    uint32_t words[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k0 = p16 + 2 * t;
      const int k1 = k0 + 1;
      const int k2 = k0 + 8;
      const int k3 = k0 + 9;
      words[t] = pack_s8x4(s_v[k0][d_row], s_v[k1][d_row], s_v[k2][d_row], s_v[k3][d_row]);
    }
    *reinterpret_cast<uint4*>(out_blk + d_row * 64 + p16) =
        make_uint4(words[0], words[1], words[2], words[3]);
  }
}

// ---- Native SpargeAttn block-sparse mask builder (top-p over block-mean logits) ----
__global__ void __launch_bounds__(256) k_sm80_sage_v4_build_block_mask(
    const float* __restrict__ Q_blk_mean,
    const float* __restrict__ K_blk_mean,
    int32_t* __restrict__ ActiveKIdx,
    int32_t* __restrict__ ActiveKCount,
    int valid, int n_qblk, int n_kblk, int repeat, float sm_scale,
    float sparse_top_p, int sparse_local_radius, int sparse_protected_tail) {
  __shared__ float s_qm[128];
  __shared__ float s_sc[4096];
  __shared__ uint8_t s_keep[4096];
  __shared__ float s_wred0[8];
  __shared__ float s_wred1[8];
  __shared__ int s_cnt[1];

  const int q_blk = blockIdx.x;
  const int q_h = blockIdx.y;
  const int kv_h = q_h / repeat;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t qb = static_cast<int64_t>(q_h) * n_qblk + q_blk;
  int32_t* active_idx = ActiveKIdx + qb * n_kblk;

  if (n_kblk > 4096) {
    for (int kb = tid; kb < n_kblk; kb += 256) active_idx[kb] = kb;
    if (tid == 0) ActiveKCount[qb] = n_kblk;
    return;
  }

  if (tid < 128) s_qm[tid] = Q_blk_mean[qb * 128 + tid];
  __syncthreads();

  // Step A: block-mean logits s_sc[kb] = dot(Q_blk_mean, K_blk_mean[kv_h, kb]) * sm_scale
  for (int kb = warp; kb < n_kblk; kb += 8) {
    const float* kbm = K_blk_mean + (static_cast<int64_t>(kv_h) * n_kblk + kb) * 128;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane * 4 + j;
      dot = fmaf(s_qm[d], kbm[d], dot);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) s_sc[kb] = dot * sm_scale;
  }
  __syncthreads();

  // Step B: max/min -> log2-shifted scores <= 0
  float lmax = -1e30f, lmin = 1e30f;
  for (int kb = tid; kb < n_kblk; kb += 256) {
    lmax = fmaxf(lmax, s_sc[kb]);
    lmin = fminf(lmin, s_sc[kb]);
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
  }
  if (lane == 0) {
    s_wred0[warp] = lmax;
    s_wred1[warp] = lmin;
  }
  __syncthreads();
  if (tid == 0) {
    float mx = s_wred0[0];
    float mn = s_wred1[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      mx = fmaxf(mx, s_wred0[w]);
      mn = fminf(mn, s_wred1[w]);
    }
    s_wred0[0] = mx;
    s_wred1[0] = mn;
  }
  __syncthreads();
  const float max_sc = s_wred0[0];
  const float min_sc = (s_wred1[0] - max_sc) * kLog2e;
  for (int kb = tid; kb < n_kblk; kb += 256) s_sc[kb] = (s_sc[kb] - max_sc) * kLog2e;
  __syncthreads();

  // Step C: mandatory last block + local band + protected tail
  for (int kb = tid; kb < n_kblk; kb += 256) {
    const bool keep = (kb == n_kblk - 1) ||
                      (kb >= (2 * q_blk - sparse_local_radius) &&
                       kb <= (2 * q_blk + 1 + sparse_local_radius)) ||
                      (sparse_protected_tail > 0 &&
                       (kb * 64 + 63) >= (valid - sparse_protected_tail));
    s_keep[kb] = keep ? 1u : 0u;
  }
  __syncthreads();

  // Step D: total_w and mand_w
  float tw = 0.0f, mw = 0.0f;
  for (int kb = tid; kb < n_kblk; kb += 256) {
    const float w = ex2_approx_f32(s_sc[kb]);
    tw += w;
    if (s_keep[kb]) mw += w;
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    tw += __shfl_xor_sync(0xffffffffu, tw, off);
    mw += __shfl_xor_sync(0xffffffffu, mw, off);
  }
  if (lane == 0) {
    s_wred0[warp] = tw;
    s_wred1[warp] = mw;
  }
  __syncthreads();
  if (tid == 0) {
    float st0 = s_wred0[0];
    float sm0 = s_wred1[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      st0 += s_wred0[w];
      sm0 += s_wred1[w];
    }
    s_wred0[0] = st0;
    s_wred1[0] = sm0;
  }
  __syncthreads();
  const float total_w = s_wred0[0];
  const float mand_w = s_wred1[0];
  __syncthreads();

  if (mand_w < sparse_top_p * total_w) {
    float lo = fmaxf(min_sc, -126.0f), hi = 0.0f;
#pragma unroll 1
    for (int it = 0; it < 12; ++it) {
      const float mid = 0.5f * (lo + hi);
      float kw = 0.0f;
      for (int kb = tid; kb < n_kblk; kb += 256) {
        if (s_keep[kb] || s_sc[kb] >= mid) kw += ex2_approx_f32(s_sc[kb]);
      }
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) kw += __shfl_xor_sync(0xffffffffu, kw, off);
      float* wred = (it & 1) ? s_wred1 : s_wred0;
      if (lane == 0) wred[warp] = kw;
      __syncthreads();
      if (tid == 0) {
        float s = wred[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) s += wred[w];
        wred[0] = s;
      }
      __syncthreads();
      const float cur_kw = wred[0];
      if (cur_kw >= sparse_top_p * total_w) lo = mid;
      else hi = mid;
    }
    for (int kb = tid; kb < n_kblk; kb += 256) {
      if (s_sc[kb] >= lo) s_keep[kb] = 1u;
    }
    __syncthreads();
  }

  // Step E: compact ascending into ActiveKIdx
  if (tid == 0) {
    int pos = 0;
    for (int kb = 0; kb < n_kblk; ++kb) {
      if (s_keep[kb]) active_idx[pos++] = kb;
    }
    if (pos == 0) { active_idx[0] = n_kblk - 1; pos = 1; }
    s_cnt[0] = pos;
    ActiveKCount[qb] = s_cnt[0];
  }
}

// ---- Track F5b: cross-step sparse block-mask bitset pack/unpack (1 warp per (qb, q_h)) ----
__global__ void __launch_bounds__(32) k_sm80_sage_v4_pack_block_mask(
    const int32_t* __restrict__ ActiveKIdx,
    const int32_t* __restrict__ ActiveKCount,
    uint32_t* __restrict__ ExtMaskBits,
    int n_qblk, int n_kblk, int n_kwords) {
  __shared__ uint32_t s_bits[128];
  const int qb = static_cast<int>(blockIdx.x);
  const int qh = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int64_t qb_lin = static_cast<int64_t>(qh) * n_qblk + qb;
  const int n_act = ActiveKCount[qb_lin];
  const int32_t* act = ActiveKIdx + qb_lin * n_kblk;
  uint32_t* out_bits = ExtMaskBits + qb_lin * n_kwords;
  if (n_kwords <= 128) {
    for (int w = lane; w < n_kwords; w += 32) s_bits[w] = 0u;
    __syncwarp();
    for (int i = lane; i < n_act; i += 32) {
      const int kb = act[i];
      if (kb >= 0 && kb < n_kblk) atomicOr(&s_bits[kb >> 5], 1u << (kb & 31));
    }
    __syncwarp();
    for (int w = lane; w < n_kwords; w += 32) out_bits[w] = s_bits[w];
  } else {
    for (int w = lane; w < n_kwords; w += 32) out_bits[w] = 0u;
    __syncwarp();
    for (int i = lane; i < n_act; i += 32) {
      const int kb = act[i];
      if (kb >= 0 && kb < n_kblk) atomicOr(&out_bits[kb >> 5], 1u << (kb & 31));
    }
  }
}

__global__ void __launch_bounds__(32) k_sm80_sage_v4_unpack_block_mask(
    const uint32_t* __restrict__ ExtMaskBits,
    int32_t* __restrict__ ActiveKIdx,
    int32_t* __restrict__ ActiveKCount,
    int n_qblk, int n_kblk, int n_kwords) {
  const int qb = static_cast<int>(blockIdx.x);
  const int qh = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int64_t qb_lin = static_cast<int64_t>(qh) * n_qblk + qb;
  const uint32_t* in_bits = ExtMaskBits + qb_lin * n_kwords;
  int32_t* out_idx = ActiveKIdx + qb_lin * n_kblk;
  int out_cnt = 0;
  const uint32_t lane_mask = (1u << lane) - 1u;
  for (int w = 0; w < n_kwords; ++w) {
    const uint32_t word = __ldg(in_bits + w);
    const int kb = (w << 5) + lane;
    const bool bit = (kb < n_kblk) && (((word >> lane) & 1u) != 0u);
    const uint32_t m = __ballot_sync(0xffffffffu, bit);
    if (bit) {
      out_idx[out_cnt + __popc(m & lane_mask)] = kb;
    }
    out_cnt += __popc(m);
  }
  if (lane == 0) {
    if (out_cnt == 0 && n_kblk > 0) {
      out_idx[0] = n_kblk - 1;
      out_cnt = 1;
    }
    ActiveKCount[qb_lin] = out_cnt;
  }
}

// ---- Sparse 3-CTA BM=64, BN=64 Sage-2 core helpers: <=128 regs, 0 spill ----
// Magic IEEE-754 float-to-uint8 round-to-nearest-even for a,b,c,d in [0.0f, 254.0f]:
// Uses 16-wide FP32 FADD instead of 4-wide XU F2I (cvt.rni.u32.f32)!
__device__ __forceinline__ uint32_t pack_u255_u8x4_magic(float a, float b, float c, float d) {
  const uint32_t x0 = __float_as_uint(__fadd_rn(a, 12582912.0f));
  const uint32_t x1 = __float_as_uint(__fadd_rn(b, 12582912.0f));
  const uint32_t x2 = __float_as_uint(__fadd_rn(c, 12582912.0f));
  const uint32_t x3 = __float_as_uint(__fadd_rn(d, 12582912.0f));
  uint32_t r01, r23, out;
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(r01) : "r"(x0), "r"(x1));
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(r23) : "r"(x2), "r"(x3));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(r01), "r"(r23));
  return out;
}

template <bool kCheckMask>
__device__ __forceinline__ float sage2_v4_p_ex2(int32_t s, int32_t imx, float sc,
                                                int col, int valid) {
  return (!kCheckMask || (col < valid))
             ? ex2_approx_f32(fmaf(static_cast<float>(s - imx), sc, kLog2_254))
             : 0.0f;
}

__device__ __forceinline__ void sage2_v4_load_stage_128t(
    uint8_t* __restrict__ smem, int st_off,
    const int8_t* __restrict__ K_i8, const int8_t* __restrict__ V_i8_t,
    int kv_h, int kb, int n_kblk, int tid) {
  int8_t* sk_stage = reinterpret_cast<int8_t*>(smem + 8192 + st_off);
  int8_t* sv_stage = reinterpret_cast<int8_t*>(smem + 24576 + st_off);
  const int64_t blk_off = (static_cast<int64_t>(kv_h) * n_kblk + kb) * 8192;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int chunk = c * 128 + tid;   // 0..511 (8192 B = 512 x 16B)
    const int row = chunk >> 3;        // 0..63 (sK rows)
    const int c16 = chunk & 7;         // 0..7
    cp_async16(sk_stage + row * 128 + swizzle_c16_8(row, c16) * 16,
               K_i8 + blk_off + row * 128 + c16 * 16, true);
    const int d_row = chunk >> 2;      // 0..127 (sV rows)
    const int vc16 = chunk & 3;        // 0..3
    cp_async16(sv_stage + d_row * 64 + swizzle_c16_4(d_row, vc16) * 16,
               V_i8_t + blk_off + d_row * 64 + vc16 * 16, true);
  }
  cp_commit();
}

template <bool kCheckMask>
__device__ __forceinline__ void sage2_v4_block_compute(
    const uint8_t* __restrict__ smem, int st_off,
    const float* __restrict__ K_scale,
    int kv_h, int n_kblk, int kb, int valid,
    float& m_i0, float& m_i1, float& l_i0, float& l_i1,
    float (&o_acc)[16][4]) {
  const int8_t* sQ = reinterpret_cast<const int8_t*>(smem);
  const int8_t* sk_cur = reinterpret_cast<const int8_t*>(smem + 8192 + st_off);
  const int8_t* sv_cur = reinterpret_cast<const int8_t*>(smem + 24576 + st_off);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tid_in_group = lane & 3;
  uint32_t p_i8[2][4];
  float pv_sc0 = 0.0f, pv_sc1 = 0.0f;
  {
    // Stage 1: QK^T [16, 64] -> s_i32[8][4] (32 regs)
    int32_t s_i32[8][4];
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
      s_i32[ti][0] = 0; s_i32[ti][1] = 0; s_i32[ti][2] = 0; s_i32[ti][3] = 0;
    }
#pragma unroll 1
    for (int kd = 0; kd < 4; ++kd) {
      const int a_row = warp * 16 + (lane & 15);
      const int a_c16 = (lane >> 4) + 2 * kd;
      const int b_c16 = ((lane >> 3) & 1) + 2 * kd;
      const int b_base = ((lane >> 4) * 8) + (lane & 7);
      uint32_t a[4], b[4];
      ldsm_x4(a, sQ + a_row * 128 + swizzle_c16_8(a_row, a_c16) * 16);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int br = b_base + nt * 16;
        ldsm_x4(b, sk_cur + br * 128 + swizzle_c16_8(br, b_c16) * 16);
        mma_s8(s_i32[2 * nt], a, b[0], b[1]);
        mma_s8(s_i32[2 * nt + 1], a, b[2], b[3]);
      }
    }

    // Stage 2: INT32 row-max + fused log2(254) softmax -> p_i8[2][4] (8 regs)
    const float* s_qsc = reinterpret_cast<const float*>(sQ + 40960);
    const int r0 = warp * 16 + (lane >> 2);
    const float k_sc = __ldg(K_scale + static_cast<int64_t>(kv_h) * n_kblk + kb);
    const float sc0 = s_qsc[r0] * k_sc;
    const float sc1 = s_qsc[r0 + 8] * k_sc;
    int32_t imx0 = -1000000000;
    int32_t imx1 = -1000000000;
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
      if (kCheckMask) {
        const int col = kb * 64 + ti * 8 + 2 * tid_in_group;
        if (col >= valid) {
          s_i32[ti][0] = -1000000000;
          s_i32[ti][2] = -1000000000;
        }
        if (col + 1 >= valid) {
          s_i32[ti][1] = -1000000000;
          s_i32[ti][3] = -1000000000;
        }
      }
      imx0 = max(imx0, max(s_i32[ti][0], s_i32[ti][1]));
      imx1 = max(imx1, max(s_i32[ti][2], s_i32[ti][3]));
    }
    imx0 = max(imx0, __shfl_xor_sync(0xffffffffu, imx0, 1));
    imx0 = max(imx0, __shfl_xor_sync(0xffffffffu, imx0, 2));
    imx1 = max(imx1, __shfl_xor_sync(0xffffffffu, imx1, 1));
    imx1 = max(imx1, __shfl_xor_sync(0xffffffffu, imx1, 2));
    const float mx0 = static_cast<float>(imx0) * sc0;
    const float mx1 = static_cast<float>(imx1) * sc1;
    const float m_new0 = fmaxf(m_i0, mx0);
    const float m_new1 = fmaxf(m_i1, mx1);
    if (__any_sync(0xffffffffu, (m_new0 > m_i0) || (m_new1 > m_i1))) {
      const float alpha0 = ex2_approx_f32(m_i0 - m_new0);
      const float alpha1 = ex2_approx_f32(m_i1 - m_new1);
      l_i0 *= alpha0;
      l_i1 *= alpha1;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
        o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
      }
    }
    pv_sc0 = ex2_approx_f32(mx0 - m_new0) * kInvP254;
    pv_sc1 = ex2_approx_f32(mx1 - m_new1) * kInvP254;
    m_i0 = m_new0;
    m_i1 = m_new1;

    float rs0 = 0.0f, rs1 = 0.0f;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int b0 = kp * 4;
      const int col0 = kb * 64 + b0 * 8 + 2 * tid_in_group;
      {
        const float q0 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 0][0], imx0, sc0, col0, valid);
        const float q1 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 0][1], imx0, sc0, col0 + 1, valid);
        const float q2 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 1][0], imx0, sc0, col0 + 8, valid);
        const float q3 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 1][1], imx0, sc0, col0 + 9, valid);
        p_i8[kp][0] = pack_u255_u8x4_magic(q0, q1, q2, q3);
        rs0 += (q0 + q1) + (q2 + q3);
      }
      {
        const float q0 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 0][2], imx1, sc1, col0, valid);
        const float q1 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 0][3], imx1, sc1, col0 + 1, valid);
        const float q2 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 1][2], imx1, sc1, col0 + 8, valid);
        const float q3 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 1][3], imx1, sc1, col0 + 9, valid);
        p_i8[kp][1] = pack_u255_u8x4_magic(q0, q1, q2, q3);
        rs1 += (q0 + q1) + (q2 + q3);
      }
      {
        const float q0 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 2][0], imx0, sc0, col0 + 16, valid);
        const float q1 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 2][1], imx0, sc0, col0 + 17, valid);
        const float q2 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 3][0], imx0, sc0, col0 + 24, valid);
        const float q3 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 3][1], imx0, sc0, col0 + 25, valid);
        p_i8[kp][2] = pack_u255_u8x4_magic(q0, q1, q2, q3);
        rs0 += (q0 + q1) + (q2 + q3);
      }
      {
        const float q0 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 2][2], imx1, sc1, col0 + 16, valid);
        const float q1 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 2][3], imx1, sc1, col0 + 17, valid);
        const float q2 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 3][2], imx1, sc1, col0 + 24, valid);
        const float q3 = sage2_v4_p_ex2<kCheckMask>(s_i32[b0 + 3][3], imx1, sc1, col0 + 25, valid);
        p_i8[kp][3] = pack_u255_u8x4_magic(q0, q1, q2, q3);
        rs1 += (q0 + q1) + (q2 + q3);
      }
    }
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
    l_i0 = fmaf(rs0, pv_sc0, l_i0);
    l_i1 = fmaf(rs1, pv_sc1, l_i1);
  }

  // Stage 3: PV [16, 64] in four D=32 quarters (pv_i32[4][4] = ONLY 16 regs -> <=128 regs, 0 spill, 2 CTAs/SM!)
  const int b_base0 = ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
  for (int dq = 0; dq < 4; ++dq) {
    int32_t pv_i32[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      pv_i32[nt][0] = 0; pv_i32[nt][1] = 0; pv_i32[nt][2] = 0; pv_i32[nt][3] = 0;
    }
    const int b_base = dq * 32 + b_base0;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      const int b_c16 = ((lane >> 3) & 1) + 2 * kp;
      uint32_t b0[4], b1[4];
      ldsm_x4(b0, sv_cur + b_base * 64 + swizzle_c16_4(b_base, b_c16) * 16);
      const int br1 = b_base + 16;
      ldsm_x4(b1, sv_cur + br1 * 64 + swizzle_c16_4(br1, b_c16) * 16);
      mma_u8s8(pv_i32[0], p_i8[kp], b0[0], b0[1]);
      mma_u8s8(pv_i32[1], p_i8[kp], b0[2], b0[3]);
      mma_u8s8(pv_i32[2], p_i8[kp], b1[0], b1[1]);
      mma_u8s8(pv_i32[3], p_i8[kp], b1[2], b1[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int odt = dq * 4 + nt;
      o_acc[odt][0] = fmaf(static_cast<float>(pv_i32[nt][0]), pv_sc0, o_acc[odt][0]);
      o_acc[odt][1] = fmaf(static_cast<float>(pv_i32[nt][1]), pv_sc0, o_acc[odt][1]);
      o_acc[odt][2] = fmaf(static_cast<float>(pv_i32[nt][2]), pv_sc1, o_acc[odt][2]);
      o_acc[odt][3] = fmaf(static_cast<float>(pv_i32[nt][3]), pv_sc1, o_acc[odt][3]);
    }
  }
}

// 3-CTA/SM (12 warps/SM, <=168 regs/thread, 0 spill!) BM=64, BN=64, 4-warp (128 threads) Sage-2 v4 core.
// Dynamic SMEM = 40 KiB (sQ[64x128]=8K + sK[2][64x128]=16K + sV[2][128x64]=16K) -> 3 CTAs/SM = 120 KiB <= 164 KiB!
template <bool kSparse>
__global__ void __launch_bounds__(128, 3) k_sm80_sage2_flash_attn_bn64_d128(
    const int8_t* __restrict__ Q_i8,
    const float* __restrict__ Q_scale,
    const float* __restrict__ Sink_eff,
    const int8_t* __restrict__ K_i8,
    const float* __restrict__ K_scale,
    const int8_t* __restrict__ V_i8_t,
    const float* __restrict__ V_mean,
    const float* __restrict__ V_scale,
    const int32_t* __restrict__ ActiveKIdx,
    const int32_t* __restrict__ ActiveKCount,
    uint16_t* __restrict__ Out_shd,
    int valid, int valid_pad_q, int valid_pad_k, int n_kblk, int repeat,
    int out_h_lo, int out_h_tot, float sm_scale) {
  extern __shared__ uint8_t smem[];
  int8_t* sQ = reinterpret_cast<int8_t*>(smem);                // 64 * 128 = 8192 B
  // sK = smem + 8192 (2 * 8192 = 16384 B), sV = smem + 24576 (2 * 8192 = 16384 B)
  float* s_qsc = reinterpret_cast<float*>(smem + 40960);       // 64 * 4 = 256 B
  // Total = 41216 B (~40.25 KiB) -> 3 CTAs/SM = 123.6 KiB <= 164 KiB!

  const int tid = threadIdx.x;
  const int kv_h = static_cast<int>(blockIdx.y) / repeat;

  // Load sQ [64, 128] and s_qsc[64] once (4 x 16B/thread across 128 threads = 8192 B)
  {
    const int m0 = static_cast<int>(blockIdx.x) * 64;
    const int q_h = static_cast<int>(blockIdx.y);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int chunk = c * 128 + tid;
      const int row = chunk >> 3;  // 0..63
      const int c16 = chunk & 7;   // 0..7
      const bool ok = (m0 + row) < valid;
      cp_async16(sQ + row * 128 + swizzle_c16_8(row, c16) * 16,
                 ok ? (Q_i8 + (static_cast<int64_t>(q_h) * valid_pad_q + m0 + row) * 128 + c16 * 16) : Q_i8,
                 ok);
    }
    cp_commit();
    if (tid < 64) {
      const int64_t qr = static_cast<int64_t>(q_h) * valid_pad_q + m0 + tid;
      s_qsc[tid] = (m0 + tid < valid) ? (__ldg(Q_scale + qr) * sm_scale * kLog2e) : 0.0f;
    }
    cp_wait<0>();
    __syncthreads();
  }

  float o_acc[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }
  float m_i0, m_i1;
  {
    const int m0 = static_cast<int>(blockIdx.x) * 64;
    const int q_h = static_cast<int>(blockIdx.y);
    const int r0 = (tid >> 5) * 16 + ((tid & 31) >> 2);
    const int r1 = r0 + 8;
    const int64_t q_row0 = static_cast<int64_t>(q_h) * valid_pad_q + m0 + r0;
    const int64_t q_row1 = static_cast<int64_t>(q_h) * valid_pad_q + m0 + r1;
    m_i0 = (m0 + r0 < valid) ? (__ldg(Sink_eff + q_row0) * kLog2e) : 0.0f;
    m_i1 = (m0 + r1 < valid) ? (__ldg(Sink_eff + q_row1) * kLog2e) : 0.0f;
  }
  float l_i0 = 1.0f;
  float l_i1 = 1.0f;

  int st_off = 0;
  if (!kSparse) {
    // 2-stage 1-sync cp.async double buffer: single loop with compile-time <false>/<true> dispatch
    // keeps nvcc live ranges tight (<=168 regs, 0 bytes spill, 3 CTAs/SM = 12 warps/SM!).
    if (n_kblk > 0) {
      sage2_v4_load_stage_128t(smem, 0, K_i8, V_i8_t, kv_h, 0, n_kblk, tid);
#pragma unroll 1
      for (int kb = 0; kb < n_kblk; ++kb) {
        cp_wait<0>();
        __syncthreads();
        if (kb + 1 < n_kblk) {
          sage2_v4_load_stage_128t(smem, st_off ^ 8192, K_i8, V_i8_t, kv_h, kb + 1, n_kblk, tid);
        }
        if (kb + 1 < n_kblk) {
          sage2_v4_block_compute<false>(smem, st_off, K_scale, kv_h, n_kblk, kb, valid,
                                        m_i0, m_i1, l_i0, l_i1, o_acc);
        } else {
          sage2_v4_block_compute<true>(smem, st_off, K_scale, kv_h, n_kblk, kb, valid,
                                       m_i0, m_i1, l_i0, l_i1, o_acc);
        }
        st_off ^= 8192;
      }
    }
  } else {
    const int64_t qb = static_cast<int64_t>(blockIdx.y) * (valid_pad_q >> 7) + (blockIdx.x >> 1);
    const int n_act = ActiveKCount[qb];
    const int32_t* act_idx = ActiveKIdx + qb * n_kblk;
    if (n_act > 0) {
      sage2_v4_load_stage_128t(smem, 0, K_i8, V_i8_t, kv_h, act_idx[0], n_kblk, tid);
    }
#pragma unroll 1
    for (int idx = 0; idx < n_act; ++idx) {
      cp_wait<0>();
      __syncthreads();
      if (idx + 1 < n_act) {
        sage2_v4_load_stage_128t(smem, st_off ^ 8192, K_i8, V_i8_t, kv_h, act_idx[idx + 1], n_kblk, tid);
      }
      const int kb = act_idx[idx];
      if (kb == n_kblk - 1) {
        sage2_v4_block_compute<true>(smem, st_off, K_scale, kv_h, n_kblk, kb, valid,
                                     m_i0, m_i1, l_i0, l_i1, o_acc);
      } else {
        sage2_v4_block_compute<false>(smem, st_off, K_scale, kv_h, n_kblk, kb, valid,
                                      m_i0, m_i1, l_i0, l_i1, o_acc);
      }
      st_off ^= 8192;
    }
  }

  // Epilogue: normalize by l_i, apply per-channel V_scale, add exact (1 - p_sink)*V_mean
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int q_h = static_cast<int>(blockIdx.y);
  const int r0 = (tid >> 5) * 16 + ((tid & 31) >> 2);
  const int r1 = r0 + 8;
  const int tid_in_group = tid & 3;
  const int64_t q_row0 = static_cast<int64_t>(q_h) * valid_pad_q + m0 + r0;
  const int64_t q_row1 = static_cast<int64_t>(q_h) * valid_pad_q + m0 + r1;
  const float inv_l0 = 1.0f / l_i0;
  const float inv_l1 = 1.0f / l_i1;
  const float sink0_log2 = (m0 + r0 < valid) ? (__ldg(Sink_eff + q_row0) * kLog2e) : 0.0f;
  const float sink1_log2 = (m0 + r1 < valid) ? (__ldg(Sink_eff + q_row1) * kLog2e) : 0.0f;
  const float w_vm0 = 1.0f - exp2f(sink0_log2 - m_i0) * inv_l0;
  const float w_vm1 = 1.0f - exp2f(sink1_log2 - m_i1) * inv_l1;
  const float* vm_ptr = V_mean + kv_h * 128;
  const float* vs_ptr = V_scale + kv_h * 128;
  const int64_t out_base0 = (static_cast<int64_t>(m0 + r0) * out_h_tot + (out_h_lo + q_h)) * 128;
  const int64_t out_base1 = (static_cast<int64_t>(m0 + r1) * out_h_tot + (out_h_lo + q_h)) * 128;
  const bool ok_r0 = (m0 + r0) < valid;
  const bool ok_r1 = (m0 + r1) < valid;

#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int idx = 2 * dt + t;
      const int col = dt * 16 + t * 8 + 2 * tid_in_group;
      const float vs0 = __ldg(vs_ptr + col);
      const float vs1 = __ldg(vs_ptr + col + 1);
      const float vm0 = __ldg(vm_ptr + col);
      const float vm1 = __ldg(vm_ptr + col + 1);
      if (ok_r0) {
        *reinterpret_cast<uint32_t*>(Out_shd + out_base0 + col) = pack_bf16x2_rn(
            fmaf(o_acc[idx][0] * inv_l0, vs0, w_vm0 * vm0),
            fmaf(o_acc[idx][1] * inv_l0, vs1, w_vm0 * vm1));
      }
      if (ok_r1) {
        *reinterpret_cast<uint32_t*>(Out_shd + out_base1 + col) = pack_bf16x2_rn(
            fmaf(o_acc[idx][2] * inv_l1, vs0, w_vm1 * vm0),
            fmaf(o_acc[idx][3] * inv_l1, vs1, w_vm1 * vm1));
      }
    }
  }
}

// =========================================================================
// 2-CTA/SM BM=64, BN=128, Q-in-Registers Dense Sage-2 v4 Core (64 KiB SMEM, 0 spill!)
// 128 threads (4 warps), 2 CTAs/SM = 8 warps/SM, <=255 regs/thread:
//   - Q [16, 128] stays permanently in q_reg[4][4] (16 regs) -> 0 ldsm(Q) in K-loop!
//   - BN=128 halves __syncthreads(), o_acc I2F+FMA updates, and alpha rescalings vs BN=64!
//   - Keeps exact per-64-key K_scale accuracy & SageV4WsLayout compatibility!
// =========================================================================
template <bool kCheckMask>
__device__ __forceinline__ float sage2_bn128_p_ex2(int32_t s, int32_t imx, float sc, float off,
                                                   int col, int valid) {
  return (!kCheckMask || (col < valid))
             ? ex2_approx_f32(fmaf(static_cast<float>(s - imx), sc, off))
             : 0.0f;
}

__device__ __forceinline__ void sage2_bn128_load_stage_pair(
    uint8_t* __restrict__ smem, int st_off,
    const int8_t* __restrict__ K_i8, const int8_t* __restrict__ V_i8_t,
    int kv_h, int kb0, int kb1, bool ok1, int n_kblk, int tid) {
  int8_t* sk_stage = reinterpret_cast<int8_t*>(smem + st_off);
  int8_t* sv_stage = reinterpret_cast<int8_t*>(smem + 32768 + st_off);
  const int64_t blk_off0 = (static_cast<int64_t>(kv_h) * n_kblk + kb0) * 8192;
  const int64_t blk_off1 = ok1 ? ((static_cast<int64_t>(kv_h) * n_kblk + kb1) * 8192) : 0;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int chunk = c * 128 + tid;
    const int row = chunk >> 3;      // 0..63
    const int c16 = chunk & 7;       // 0..7
    const int sw8 = swizzle_c16_8(row, c16) * 16;
    cp_async16(sk_stage + row * 128 + sw8,
               K_i8 + blk_off0 + row * 128 + c16 * 16, true);
    cp_async16(sk_stage + 8192 + row * 128 + sw8,
               ok1 ? (K_i8 + blk_off1 + row * 128 + c16 * 16) : K_i8, ok1);
    const int d_row = chunk >> 2;    // 0..127
    const int vc16 = chunk & 3;      // 0..3
    const int sw4 = swizzle_c16_4(d_row, vc16) * 16;
    cp_async16(sv_stage + d_row * 64 + sw4,
               V_i8_t + blk_off0 + d_row * 64 + vc16 * 16, true);
    cp_async16(sv_stage + 8192 + d_row * 64 + sw4,
               ok1 ? (V_i8_t + blk_off1 + d_row * 64 + vc16 * 16) : V_i8_t, ok1);
  }
  cp_commit();
}

// Helper to compute one word of p_i8[kp][word_idx] (4 EX2 + magic FADD pack)
template <bool kCheckMask>
__device__ __forceinline__ uint32_t sage2_bn128_pack_word(
    const int32_t (&s_i32)[16][4], int b_idx, int row_hi,
    int32_t imx, float sc, float off, int col_base, int valid, float& rs) {
  const int j0 = row_hi ? 2 : 0;
  const float q0 = sage2_bn128_p_ex2<kCheckMask>(s_i32[b_idx + 0][j0 + 0], imx, sc, off, col_base + 0, valid);
  const float q1 = sage2_bn128_p_ex2<kCheckMask>(s_i32[b_idx + 0][j0 + 1], imx, sc, off, col_base + 1, valid);
  const float q2 = sage2_bn128_p_ex2<kCheckMask>(s_i32[b_idx + 1][j0 + 0], imx, sc, off, col_base + 8, valid);
  const float q3 = sage2_bn128_p_ex2<kCheckMask>(s_i32[b_idx + 1][j0 + 1], imx, sc, off, col_base + 9, valid);
  rs += (q0 + q1) + (q2 + q3);
  return pack_u255_u8x4_magic(q0, q1, q2, q3);
}

template <bool kCheckMask>
__device__ __forceinline__ void sage2_bn128_block_compute(
    const uint32_t (&q_reg)[4][4],
    const uint8_t* __restrict__ smem, int st_off,
    const float* __restrict__ K_scale,
    int kv_h, int n_kblk, int kb0, int kb1, bool ok1, int valid,
    float q_sc0, float q_sc1,
    float& m_i0, float& m_i1, float& l_i0, float& l_i1,
    float (&o_acc)[16][4]) {
  const int8_t* sk_cur = reinterpret_cast<const int8_t*>(smem + st_off);
  const int8_t* sv_cur = reinterpret_cast<const int8_t*>(smem + 32768 + st_off);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tid_in_group = lane & 3;
  const int b_base0 = ((lane >> 4) * 8) + (lane & 7);

  // Stage 1: QK^T [16, 128] using register-resident q_reg[4][4] (ZERO ldsm(Q)!)
  int32_t s_i32[16][4];
#pragma unroll
  for (int ti = 0; ti < 16; ++ti) {
    s_i32[ti][0] = 0; s_i32[ti][1] = 0; s_i32[ti][2] = 0; s_i32[ti][3] = 0;
  }
#pragma unroll
  for (int kd = 0; kd < 4; ++kd) {
    const int b_c16 = ((lane >> 3) & 1) + 2 * kd;
    uint32_t b_cur[4], b_nxt[4];
    ldsm_x4(b_cur, sk_cur + b_base0 * 128 + swizzle_c16_8(b_base0, b_c16) * 16);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      if (nt < 7) {
        const int brn = b_base0 + (nt + 1) * 16;
        ldsm_x4(b_nxt, sk_cur + brn * 128 + swizzle_c16_8(brn, b_c16) * 16);
      }
      mma_s8(s_i32[2 * nt], q_reg[kd], b_cur[0], b_cur[1]);
      mma_s8(s_i32[2 * nt + 1], q_reg[kd], b_cur[2], b_cur[3]);
      if (nt < 7) {
        b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
        b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
      }
    }
  }

  // Stage 2a: Dual-scale (per-64-key K_scale) row-max & o_acc rescale
  const bool has_hi = (!kCheckMask) || ok1;
  const int64_t ks_base = static_cast<int64_t>(kv_h) * n_kblk;
  const float k_sc_lo = __ldg(K_scale + ks_base + kb0);
  const float k_sc_hi = has_hi ? __ldg(K_scale + ks_base + kb1) : 0.0f;
  const float sc0_lo = q_sc0 * k_sc_lo;
  const float sc1_lo = q_sc1 * k_sc_lo;
  const float sc0_hi = q_sc0 * k_sc_hi;
  const float sc1_hi = q_sc1 * k_sc_hi;

  int32_t imx0_lo = -1000000000, imx1_lo = -1000000000;
  int32_t imx0_hi = -1000000000, imx1_hi = -1000000000;
#pragma unroll
  for (int ti = 0; ti < 16; ++ti) {
    if (kCheckMask) {
      if (ti < 8) {
        const int col = kb0 * 64 + ti * 8 + 2 * tid_in_group;
        if (col >= valid) {
          s_i32[ti][0] = -1000000000;
          s_i32[ti][2] = -1000000000;
        }
        if (col + 1 >= valid) {
          s_i32[ti][1] = -1000000000;
          s_i32[ti][3] = -1000000000;
        }
      } else if (!ok1) {
        s_i32[ti][0] = -1000000000;
        s_i32[ti][1] = -1000000000;
        s_i32[ti][2] = -1000000000;
        s_i32[ti][3] = -1000000000;
      } else {
        const int col = kb1 * 64 + (ti - 8) * 8 + 2 * tid_in_group;
        if (col >= valid) {
          s_i32[ti][0] = -1000000000;
          s_i32[ti][2] = -1000000000;
        }
        if (col + 1 >= valid) {
          s_i32[ti][1] = -1000000000;
          s_i32[ti][3] = -1000000000;
        }
      }
    }
    if (ti < 8) {
      imx0_lo = max(imx0_lo, max(s_i32[ti][0], s_i32[ti][1]));
      imx1_lo = max(imx1_lo, max(s_i32[ti][2], s_i32[ti][3]));
    } else {
      imx0_hi = max(imx0_hi, max(s_i32[ti][0], s_i32[ti][1]));
      imx1_hi = max(imx1_hi, max(s_i32[ti][2], s_i32[ti][3]));
    }
  }
  imx0_lo = max(imx0_lo, __shfl_xor_sync(0xffffffffu, imx0_lo, 1));
  imx0_lo = max(imx0_lo, __shfl_xor_sync(0xffffffffu, imx0_lo, 2));
  imx1_lo = max(imx1_lo, __shfl_xor_sync(0xffffffffu, imx1_lo, 1));
  imx1_lo = max(imx1_lo, __shfl_xor_sync(0xffffffffu, imx1_lo, 2));
  imx0_hi = max(imx0_hi, __shfl_xor_sync(0xffffffffu, imx0_hi, 1));
  imx0_hi = max(imx0_hi, __shfl_xor_sync(0xffffffffu, imx0_hi, 2));
  imx1_hi = max(imx1_hi, __shfl_xor_sync(0xffffffffu, imx1_hi, 1));
  imx1_hi = max(imx1_hi, __shfl_xor_sync(0xffffffffu, imx1_hi, 2));

  const float mx0_lo = (imx0_lo > -1000000000) ? (static_cast<float>(imx0_lo) * sc0_lo) : -1e30f;
  const float mx1_lo = (imx1_lo > -1000000000) ? (static_cast<float>(imx1_lo) * sc1_lo) : -1e30f;
  const float mx0_hi = (has_hi && imx0_hi > -1000000000) ? (static_cast<float>(imx0_hi) * sc0_hi) : -1e30f;
  const float mx1_hi = (has_hi && imx1_hi > -1000000000) ? (static_cast<float>(imx1_hi) * sc1_hi) : -1e30f;
  const float mx0 = fmaxf(mx0_lo, mx0_hi);
  const float mx1 = fmaxf(mx1_lo, mx1_hi);
  const float m_new0 = fmaxf(m_i0, mx0);
  const float m_new1 = fmaxf(m_i1, mx1);
  if (__any_sync(0xffffffffu, (m_new0 > m_i0) || (m_new1 > m_i1))) {
    const float alpha0 = ex2_approx_f32(m_i0 - m_new0);
    const float alpha1 = ex2_approx_f32(m_i1 - m_new1);
    l_i0 *= alpha0;
    l_i1 *= alpha1;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
      o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
    }
  }
  const float pv_sc0 = ex2_approx_f32(mx0 - m_new0) * kInvP254;
  const float pv_sc1 = ex2_approx_f32(mx1 - m_new1) * kInvP254;
  m_i0 = m_new0;
  m_i1 = m_new1;

  const float off0_lo = kLog2_254 + (mx0_lo - mx0);
  const float off1_lo = kLog2_254 + (mx1_lo - mx1);
  const float off0_hi = kLog2_254 + (mx0_hi - mx0);
  const float off1_hi = kLog2_254 + (mx1_hi - mx1);

  // Stage 2b + Stage 3 SOFTWARE-PIPELINED:
  //   - Precompute p_cur for kp=0;
  //   - Inside nt=0..7 of kp=0..2: interleave 4 EX2+FADD (p_nxt[nt>>1]) right between PV mma_u8s8!
  //   - Inside nt=0..7 of kp=3: interleave I2F(pv_i32)+FMA(o_acc) immediately after each pair of mma_u8s8!
  int32_t pv_i32[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    pv_i32[nt][0] = 0; pv_i32[nt][1] = 0; pv_i32[nt][2] = 0; pv_i32[nt][3] = 0;
  }
  float rs0 = 0.0f, rs1 = 0.0f;
  uint32_t p_cur[4];
  {
    const int col0 = kb0 * 64 + 2 * tid_in_group;
    p_cur[0] = sage2_bn128_pack_word<kCheckMask>(s_i32, 0, 0, imx0_lo, sc0_lo, off0_lo, col0 + 0, valid, rs0);
    p_cur[1] = sage2_bn128_pack_word<kCheckMask>(s_i32, 0, 1, imx1_lo, sc1_lo, off1_lo, col0 + 0, valid, rs1);
    p_cur[2] = sage2_bn128_pack_word<kCheckMask>(s_i32, 2, 0, imx0_lo, sc0_lo, off0_lo, col0 + 16, valid, rs0);
    p_cur[3] = sage2_bn128_pack_word<kCheckMask>(s_i32, 2, 1, imx1_lo, sc1_lo, off1_lo, col0 + 16, valid, rs1);
  }

#pragma unroll
  for (int kp = 0; kp < 4; ++kp) {
    const int8_t* sv_half = sv_cur + (kp >> 1) * 8192;
    const int b_c16 = ((lane >> 3) & 1) + 2 * (kp & 1);
    const int nkp = kp + 1;
    const int nb0 = nkp * 4;
    const int ncol0 = (nkp < 2)
                          ? (kb0 * 64 + nb0 * 8 + 2 * tid_in_group)
                          : (ok1 ? (kb1 * 64 + (nb0 - 8) * 8 + 2 * tid_in_group) : valid);
    const int32_t nim0 = (nkp < 2) ? imx0_lo : imx0_hi;
    const int32_t nim1 = (nkp < 2) ? imx1_lo : imx1_hi;
    const float nsc0 = (nkp < 2) ? sc0_lo : sc0_hi;
    const float nsc1 = (nkp < 2) ? sc1_lo : sc1_hi;
    const float nof0 = (nkp < 2) ? off0_lo : off0_hi;
    const float nof1 = (nkp < 2) ? off1_lo : off1_hi;
    uint32_t p_nxt[4];
    uint32_t b_cur[4], b_nxt[4];
    ldsm_x4(b_cur, sv_half + b_base0 * 64 + swizzle_c16_4(b_base0, b_c16) * 16);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      if (nt < 7) {
        const int brn = b_base0 + (nt + 1) * 16;
        ldsm_x4(b_nxt, sv_half + brn * 64 + swizzle_c16_4(brn, b_c16) * 16);
      }
      mma_u8s8(pv_i32[2 * nt], p_cur, b_cur[0], b_cur[1]);
      mma_u8s8(pv_i32[2 * nt + 1], p_cur, b_cur[2], b_cur[3]);
      if (kp < 3) {
        if (nt == 1) {
          p_nxt[0] = sage2_bn128_pack_word<kCheckMask>(s_i32, nb0 + 0, 0, nim0, nsc0, nof0, ncol0 + 0, valid, rs0);
        } else if (nt == 3) {
          p_nxt[1] = sage2_bn128_pack_word<kCheckMask>(s_i32, nb0 + 0, 1, nim1, nsc1, nof1, ncol0 + 0, valid, rs1);
        } else if (nt == 5) {
          p_nxt[2] = sage2_bn128_pack_word<kCheckMask>(s_i32, nb0 + 2, 0, nim0, nsc0, nof0, ncol0 + 16, valid, rs0);
        } else if (nt == 7) {
          p_nxt[3] = sage2_bn128_pack_word<kCheckMask>(s_i32, nb0 + 2, 1, nim1, nsc1, nof1, ncol0 + 16, valid, rs1);
        }
      } else {
        // Final kp==3: pv_i32[2*nt] and pv_i32[2*nt+1] are DONE -> overlap I2F+FMA directly with PV MMA!
        const int i0 = 2 * nt;
        const int i1 = i0 + 1;
        o_acc[i0][0] = fmaf(static_cast<float>(pv_i32[i0][0]), pv_sc0, o_acc[i0][0]);
        o_acc[i0][1] = fmaf(static_cast<float>(pv_i32[i0][1]), pv_sc0, o_acc[i0][1]);
        o_acc[i0][2] = fmaf(static_cast<float>(pv_i32[i0][2]), pv_sc1, o_acc[i0][2]);
        o_acc[i0][3] = fmaf(static_cast<float>(pv_i32[i0][3]), pv_sc1, o_acc[i0][3]);
        o_acc[i1][0] = fmaf(static_cast<float>(pv_i32[i1][0]), pv_sc0, o_acc[i1][0]);
        o_acc[i1][1] = fmaf(static_cast<float>(pv_i32[i1][1]), pv_sc0, o_acc[i1][1]);
        o_acc[i1][2] = fmaf(static_cast<float>(pv_i32[i1][2]), pv_sc1, o_acc[i1][2]);
        o_acc[i1][3] = fmaf(static_cast<float>(pv_i32[i1][3]), pv_sc1, o_acc[i1][3]);
      }
      if (nt < 7) {
        b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
        b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
      }
    }
    if (kp < 3) {
      p_cur[0] = p_nxt[0]; p_cur[1] = p_nxt[1]; p_cur[2] = p_nxt[2]; p_cur[3] = p_nxt[3];
    }
  }
  rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
  rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
  rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
  rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
  l_i0 = fmaf(rs0, pv_sc0, l_i0);
  l_i1 = fmaf(rs1, pv_sc1, l_i1);
}

template <bool kSparse>
__global__ void __launch_bounds__(128, 2) k_sm80_sage2_flash_attn_bn128_2cta_d128(
    const int8_t* __restrict__ Q_i8,
    const float* __restrict__ Q_scale,
    const float* __restrict__ Sink_eff,
    const int8_t* __restrict__ K_i8,
    const float* __restrict__ K_scale,
    const int8_t* __restrict__ V_i8_t,
    const float* __restrict__ V_mean,
    const float* __restrict__ V_scale,
    const int32_t* __restrict__ ActiveKIdx,
    const int32_t* __restrict__ ActiveKCount,
    uint16_t* __restrict__ Out_shd,
    int valid, int valid_pad_q, int n_kblk, int repeat,
    int out_h_lo, int out_h_tot, float sm_scale) {
  extern __shared__ uint8_t smem[];  // 65536 B (64 KiB): sK[2][16K] + sV[2][16K] -> 2 CTAs/SM = 128 KiB!

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int q_h = static_cast<int>(blockIdx.y);
  const int kv_h = q_h / repeat;

  // Load Q [64, 128] into smem[0..8191], then permanently into q_reg[4][4] (16 regs/thread)
  int8_t* sQ_tmp = reinterpret_cast<int8_t*>(smem);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int chunk = c * 128 + tid;
    const int row = chunk >> 3;
    const int c16 = chunk & 7;
    const bool ok = (m0 + row) < valid;
    cp_async16(sQ_tmp + row * 128 + swizzle_c16_8(row, c16) * 16,
               ok ? (Q_i8 + (static_cast<int64_t>(q_h) * valid_pad_q + m0 + row) * 128 + c16 * 16) : Q_i8,
               ok);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t q_reg[4][4];
  {
    const int a_row = warp * 16 + (lane & 15);
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
      const int a_c16 = (lane >> 4) + 2 * kd;
      ldsm_x4(q_reg[kd], sQ_tmp + a_row * 128 + swizzle_c16_8(a_row, a_c16) * 16);
    }
  }
  __syncthreads();  // sQ_tmp is now dead; full 64 KiB belongs to sK[2] + sV[2]

  float o_acc[16][4];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }
  const int r0 = warp * 16 + (lane >> 2);
  const int r1 = r0 + 8;
  const int64_t q_row0 = static_cast<int64_t>(q_h) * valid_pad_q + m0 + r0;
  const int64_t q_row1 = static_cast<int64_t>(q_h) * valid_pad_q + m0 + r1;
  float m_i0 = (m0 + r0 < valid) ? (__ldg(Sink_eff + q_row0) * kLog2e) : 0.0f;
  float m_i1 = (m0 + r1 < valid) ? (__ldg(Sink_eff + q_row1) * kLog2e) : 0.0f;
  const float q_sc0 = (m0 + r0 < valid) ? (__ldg(Q_scale + q_row0) * sm_scale * kLog2e) : 0.0f;
  const float q_sc1 = (m0 + r1 < valid) ? (__ldg(Q_scale + q_row1) * sm_scale * kLog2e) : 0.0f;
  float l_i0 = 1.0f;
  float l_i1 = 1.0f;

  int st_off = 0;
  if (!kSparse) {
    const int n_kblk128 = (n_kblk + 1) >> 1;
    if (n_kblk128 > 0) {
      sage2_bn128_load_stage_pair(smem, 0, K_i8, V_i8_t, kv_h, 0, 1, (1 < n_kblk), n_kblk, tid);
#pragma unroll 1
      for (int kb128 = 0; kb128 < n_kblk128; ++kb128) {
        cp_wait<0>();
        __syncthreads();
        const int kb0 = kb128 * 2;
        const int kb1 = kb0 + 1;
        const bool ok1 = (kb1 < n_kblk);
        if (kb128 + 1 < n_kblk128) {
          const int nb0 = (kb128 + 1) * 2;
          sage2_bn128_load_stage_pair(smem, st_off ^ 16384, K_i8, V_i8_t, kv_h,
                                      nb0, nb0 + 1, (nb0 + 1 < n_kblk), n_kblk, tid);
        }
        if (kb128 + 1 < n_kblk128) {
          sage2_bn128_block_compute<false>(q_reg, smem, st_off, K_scale, kv_h, n_kblk,
                                           kb0, kb1, ok1, valid,
                                           q_sc0, q_sc1, m_i0, m_i1, l_i0, l_i1, o_acc);
        } else {
          sage2_bn128_block_compute<true>(q_reg, smem, st_off, K_scale, kv_h, n_kblk,
                                          kb0, kb1, ok1, valid,
                                          q_sc0, q_sc1, m_i0, m_i1, l_i0, l_i1, o_acc);
        }
        st_off ^= 16384;
      }
    }
  } else {
    const int64_t qb = static_cast<int64_t>(q_h) * (valid_pad_q >> 7) + (blockIdx.x >> 1);
    const int n_act = ActiveKCount[qb];
    const int32_t* act_idx = ActiveKIdx + qb * n_kblk;
    const int n_pairs = (n_act + 1) >> 1;
    if (n_pairs > 0) {
      const bool ok1 = (1 < n_act);
      sage2_bn128_load_stage_pair(smem, 0, K_i8, V_i8_t, kv_h,
                                  act_idx[0], ok1 ? act_idx[1] : 0, ok1, n_kblk, tid);
    }
#pragma unroll 1
    for (int p = 0; p < n_pairs; ++p) {
      cp_wait<0>();
      __syncthreads();
      if (p + 1 < n_pairs) {
        const int np = 2 * (p + 1);
        const bool nok1 = (np + 1) < n_act;
        sage2_bn128_load_stage_pair(smem, st_off ^ 16384, K_i8, V_i8_t, kv_h,
                                    act_idx[np], nok1 ? act_idx[np + 1] : 0, nok1, n_kblk, tid);
      }
      const int kb0 = act_idx[2 * p];
      const bool ok1 = (2 * p + 1) < n_act;
      const int kb1 = ok1 ? act_idx[2 * p + 1] : 0;
      const bool need_mask = (!ok1) || (kb0 == n_kblk - 1) || (kb1 == n_kblk - 1);
      if (!need_mask) {
        sage2_bn128_block_compute<false>(q_reg, smem, st_off, K_scale, kv_h, n_kblk,
                                         kb0, kb1, true, valid,
                                         q_sc0, q_sc1, m_i0, m_i1, l_i0, l_i1, o_acc);
      } else {
        sage2_bn128_block_compute<true>(q_reg, smem, st_off, K_scale, kv_h, n_kblk,
                                        kb0, kb1, ok1, valid,
                                        q_sc0, q_sc1, m_i0, m_i1, l_i0, l_i1, o_acc);
      }
      st_off ^= 16384;
    }
  }

  // Epilogue: normalize by l_i, apply per-channel V_scale, add exact (1 - p_sink)*V_mean
  const int tid_in_group = lane & 3;
  const float inv_l0 = 1.0f / l_i0;
  const float inv_l1 = 1.0f / l_i1;
  const float sink0_log2 = (m0 + r0 < valid) ? (__ldg(Sink_eff + q_row0) * kLog2e) : 0.0f;
  const float sink1_log2 = (m0 + r1 < valid) ? (__ldg(Sink_eff + q_row1) * kLog2e) : 0.0f;
  const float w_vm0 = 1.0f - exp2f(sink0_log2 - m_i0) * inv_l0;
  const float w_vm1 = 1.0f - exp2f(sink1_log2 - m_i1) * inv_l1;
  const float* vm_ptr = V_mean + kv_h * 128;
  const float* vs_ptr = V_scale + kv_h * 128;
  const int64_t out_base0 = (static_cast<int64_t>(m0 + r0) * out_h_tot + (out_h_lo + q_h)) * 128;
  const int64_t out_base1 = (static_cast<int64_t>(m0 + r1) * out_h_tot + (out_h_lo + q_h)) * 128;
  const bool ok_r0 = (m0 + r0) < valid;
  const bool ok_r1 = (m0 + r1) < valid;

#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int idx = 2 * dt + t;
      const int col = dt * 16 + t * 8 + 2 * tid_in_group;
      const float vs0 = __ldg(vs_ptr + col);
      const float vs1 = __ldg(vs_ptr + col + 1);
      const float vm0 = __ldg(vm_ptr + col);
      const float vm1 = __ldg(vm_ptr + col + 1);
      if (ok_r0) {
        *reinterpret_cast<uint32_t*>(Out_shd + out_base0 + col) = pack_bf16x2_rn(
            fmaf(o_acc[idx][0] * inv_l0, vs0, w_vm0 * vm0),
            fmaf(o_acc[idx][1] * inv_l0, vs1, w_vm0 * vm1));
      }
      if (ok_r1) {
        *reinterpret_cast<uint32_t*>(Out_shd + out_base1 + col) = pack_bf16x2_rn(
            fmaf(o_acc[idx][2] * inv_l1, vs0, w_vm1 * vm0),
            fmaf(o_acc[idx][3] * inv_l1, vs1, w_vm1 * vm1));
      }
    }
  }
}

}  // namespace

extern "C" {

size_t magi2_sage_attn_ws_bytes(int valid, int hq, int hkv) {
  if (valid <= 0 || hq <= 0 || hkv <= 0) return 0;
  const int valid_pad = ((valid + 127) / 128) * 128;
  return sage_ws_layout(valid_pad, hq, hkv).total;
}

void magi2_sage_attn_d128(const void* Q_hnd, const void* K_hnd, const void* V_hnd,
                          const void* Sinks_f32, void* Out_shd,
                          void* Workspace, size_t ws_bytes,
                          int valid, int hq, int hkv,
                          int out_h_lo, int out_h_tot, float sm_scale, void* stream) {
  if (valid <= 0 || hq <= 0 || hkv <= 0) return;
  if (hq < hkv || (hq % hkv) != 0 || out_h_lo < 0 || out_h_lo + hq > out_h_tot ||
      (reinterpret_cast<uintptr_t>(Workspace) & 15u) != 0) {
    fprintf(stderr,
            "[magi2_sage_attn] invalid config: hq=%d hkv=%d out_h_lo=%d out_h_tot=%d ws_aligned=%d\n",
            hq, hkv, out_h_lo, out_h_tot,
            static_cast<int>((reinterpret_cast<uintptr_t>(Workspace) & 15u) == 0));
    std::abort();
  }
  const int valid_pad = ((valid + 127) / 128) * 128;
  const int n_kblk = valid_pad >> 7;
  const int repeat = hq / hkv;
  const SageWsLayout L = sage_ws_layout(valid_pad, hq, hkv);
  if (ws_bytes < L.total) {
    fprintf(stderr, "[magi2_sage_attn] workspace too small: %zu < %zu\n", ws_bytes, L.total);
    std::abort();
  }

  uint8_t* ws = static_cast<uint8_t*>(Workspace);
  float* K_mean = reinterpret_cast<float*>(ws + L.k_mean);
  float* V_mean = reinterpret_cast<float*>(ws + L.v_mean);
  float* V_scale = reinterpret_cast<float*>(ws + L.v_scale);
  float* Kv_part = reinterpret_cast<float*>(ws + L.kv_part);
  int8_t* Q_i8 = reinterpret_cast<int8_t*>(ws + L.q_i8);
  float* Q_scale = reinterpret_cast<float*>(ws + L.q_scale);
  float* Sink_eff = reinterpret_cast<float*>(ws + L.sink_eff);
  int8_t* K_i8 = reinterpret_cast<int8_t*>(ws + L.k_i8);
  float* K_scale = reinterpret_cast<float*>(ws + L.k_scale);
  int8_t* V_i8_t = reinterpret_cast<int8_t*>(ws + L.v_i8_t);

  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const uint16_t* qp = static_cast<const uint16_t*>(Q_hnd);
  const uint16_t* kp = static_cast<const uint16_t*>(K_hnd);
  const uint16_t* vp = static_cast<const uint16_t*>(V_hnd);
  const float* sinks = static_cast<const float*>(Sinks_f32);
  uint16_t* outp = static_cast<uint16_t*>(Out_shd);

  k_sm80_sage_kv_sum_part_d128<<<dim3(kStatSplits, hkv), 256, 0, st>>>(kp, vp, Kv_part, valid);
  CK_CUDA(cudaGetLastError());
  k_sm80_sage_kv_mean_reduce_d128<<<hkv, 128, 0, st>>>(Kv_part, K_mean, V_mean, valid);
  CK_CUDA(cudaGetLastError());
  k_sm80_sage_v_amax_part_d128<<<dim3(kStatSplits, hkv), 256, 0, st>>>(vp, V_mean, Kv_part, valid);
  CK_CUDA(cudaGetLastError());
  k_sm80_sage_v_scale_reduce_d128<<<hkv, 128, 0, st>>>(Kv_part, V_scale);
  CK_CUDA(cudaGetLastError());
  k_sm80_sage_quant_q_d128<<<(hq * valid_pad + 7) / 8, 256, 0, st>>>(
      qp, K_mean, sinks, Q_i8, Q_scale, Sink_eff, valid, valid_pad, hq, repeat, sm_scale);
  CK_CUDA(cudaGetLastError());
  k_sm80_sage_quant_k_blk128_d128<<<dim3(n_kblk, hkv), 256, 0, st>>>(
      kp, K_mean, K_i8, K_scale, valid, valid_pad, n_kblk);
  CK_CUDA(cudaGetLastError());
  k_sm80_sage_quant_v_trans_blk128_d128<<<dim3(n_kblk, hkv), 256, 0, st>>>(
      vp, V_mean, V_scale, V_i8_t, valid, n_kblk);
  CK_CUDA(cudaGetLastError());

  static std::atomic<uint32_t> attr_set_mask{0u};
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  if (!track || !(attr_set_mask.load(std::memory_order_acquire) & (1u << dev))) {
    CK_CUDA(cudaFuncSetAttribute(k_sm80_sage2_flash_attn_d128,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 114688));
    if (track) attr_set_mask.fetch_or(1u << dev, std::memory_order_release);
  }
  k_sm80_sage2_flash_attn_d128<<<dim3((valid + 127) / 128, hq), 256, 114688, st>>>(
      Q_i8, Q_scale, Sink_eff, K_i8, K_scale, V_i8_t, V_mean, V_scale, outp,
      valid, valid_pad, n_kblk, repeat, out_h_lo, out_h_tot, sm_scale);
  CK_CUDA(cudaGetLastError());
}

// Shared v4 tail: Q quant (+ optional block mask) + 2-CTA BM=64, BN=128 paired-block dense/sparse flash attention
// (sparse BN=64 fallback via MAGI2_SAGE_SPARSE_BN64=1).
static void sage_v4_run_q_and_flash(
    const uint16_t* Q_base, const float* K_mean, const float* Sinks_f32,
    const int8_t* K_i8, const float* K_scale, const int8_t* V_i8_t,
    const float* V_mean, const float* V_scale,
    int8_t* Q_i8, float* Q_scale, float* Sink_eff,
    float* Q_blk_mean, const float* K_blk_mean,
    int32_t* ActiveKIdx, int32_t* ActiveKCount,
    uint16_t* Out_shd,
    int valid, int valid_pad_q, int valid_pad_k, int n_qblk, int n_kblk,
    int hq, int repeat, int out_h_lo, int out_h_tot, float sm_scale,
    bool sparse, float sparse_top_p, int sparse_local_radius, int sparse_protected_tail,
    int64_t h_stride, int64_t t_stride, cudaStream_t st,
    uint32_t* ExtMaskBits = nullptr, int mask_mode = 0) {
  const bool reuse_mask = sparse && (mask_mode == 2);
  const bool save_mask = sparse && (mask_mode == 1);
  const int n_kwords = (n_kblk + 31) / 32;
  k_sm80_sage_v4_quant_q_blk128_d128<<<dim3(n_qblk, hq), 256, 0, st>>>(
      Q_base, K_mean, Sinks_f32, Q_i8, Q_scale, Sink_eff,
      (sparse && !reuse_mask) ? Q_blk_mean : nullptr,
      valid, valid_pad_q, repeat, sm_scale, h_stride, t_stride);
  CK_LAUNCH();

  if (sparse) {
    if (reuse_mask) {
      k_sm80_sage_v4_unpack_block_mask<<<dim3(n_qblk, hq), 32, 0, st>>>(
          ExtMaskBits, ActiveKIdx, ActiveKCount, n_qblk, n_kblk, n_kwords);
      CK_LAUNCH();
    } else {
      k_sm80_sage_v4_build_block_mask<<<dim3(n_qblk, hq), 256, 0, st>>>(
          Q_blk_mean, K_blk_mean, ActiveKIdx, ActiveKCount,
          valid, n_qblk, n_kblk, repeat, sm_scale,
          sparse_top_p, sparse_local_radius, sparse_protected_tail);
      CK_LAUNCH();
      if (save_mask) {
        k_sm80_sage_v4_pack_block_mask<<<dim3(n_qblk, hq), 32, 0, st>>>(
            ActiveKIdx, ActiveKCount, ExtMaskBits, n_qblk, n_kblk, n_kwords);
        CK_LAUNCH();
      }
    }
  }

  const char* env_bn64 = std::getenv("MAGI2_SAGE_SPARSE_BN64");
  const bool use_sparse_bn64 = (env_bn64 != nullptr && env_bn64[0] == '1' && env_bn64[1] == '\0');
  static std::atomic<uint32_t> attr_bn128_dense_mask{0u};
  static std::atomic<uint32_t> attr_bn128_sparse_mask{0u};
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  const bool track = (dev >= 0 && dev < 32);
  const int n_qcta = (valid + 63) / 64;
  if (sparse) {
    if (use_sparse_bn64) {
      k_sm80_sage2_flash_attn_bn64_d128<true><<<dim3(n_qcta, hq), 128, 41216, st>>>(
          Q_i8, Q_scale, Sink_eff, K_i8, K_scale, V_i8_t, V_mean, V_scale,
          ActiveKIdx, ActiveKCount, Out_shd,
          valid, valid_pad_q, valid_pad_k, n_kblk, repeat,
          out_h_lo, out_h_tot, sm_scale);
    } else {
      if (!track || !(attr_bn128_sparse_mask.load(std::memory_order_acquire) & (1u << dev))) {
        CK_CUDA(cudaFuncSetAttribute(k_sm80_sage2_flash_attn_bn128_2cta_d128<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        if (track) attr_bn128_sparse_mask.fetch_or(1u << dev, std::memory_order_release);
      }
      k_sm80_sage2_flash_attn_bn128_2cta_d128<true><<<dim3(n_qcta, hq), 128, 65536, st>>>(
          Q_i8, Q_scale, Sink_eff, K_i8, K_scale, V_i8_t, V_mean, V_scale,
          ActiveKIdx, ActiveKCount, Out_shd,
          valid, valid_pad_q, n_kblk, repeat, out_h_lo, out_h_tot, sm_scale);
    }
  } else {
    if (!track || !(attr_bn128_dense_mask.load(std::memory_order_acquire) & (1u << dev))) {
      CK_CUDA(cudaFuncSetAttribute(k_sm80_sage2_flash_attn_bn128_2cta_d128<false>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
      if (track) attr_bn128_dense_mask.fetch_or(1u << dev, std::memory_order_release);
    }
    k_sm80_sage2_flash_attn_bn128_2cta_d128<false><<<dim3(n_qcta, hq), 128, 65536, st>>>(
        Q_i8, Q_scale, Sink_eff, K_i8, K_scale, V_i8_t, V_mean, V_scale,
        nullptr, nullptr, Out_shd,
        valid, valid_pad_q, n_kblk, repeat, out_h_lo, out_h_tot, sm_scale);
  }
  CK_LAUNCH();
}

size_t magi2_sage_attn_v4_ws_bytes(int valid, int hq, int hkv, int enable_sparse) {
  if (valid <= 0 || hq <= 0 || hkv <= 0) return 0;
  return sage_v4_ws_layout(valid, hq, hkv, enable_sparse != 0).total;
}

void magi2_sage_attn_v4_d128(const void* Q_hnd, const void* K_hnd, const void* V_hnd,
                             const void* Sinks_f32, void* Out_shd,
                             void* Workspace, size_t ws_bytes,
                             int valid, int hq, int hkv,
                             int out_h_lo, int out_h_tot, float sm_scale,
                             float sparse_top_p, int sparse_local_radius, int sparse_protected_tail,
                             void* stream) {
  if (valid <= 0 || hq <= 0 || hkv <= 0) return;
  if (hq < hkv || (hq % hkv) != 0 || out_h_lo < 0 || out_h_lo + hq > out_h_tot ||
      (reinterpret_cast<uintptr_t>(Workspace) & 15u) != 0) {
    fprintf(stderr,
            "[magi2_sage_attn_v4] invalid config: hq=%d hkv=%d out_h_lo=%d out_h_tot=%d ws_aligned=%d\n",
            hq, hkv, out_h_lo, out_h_tot,
            static_cast<int>((reinterpret_cast<uintptr_t>(Workspace) & 15u) == 0));
    std::abort();
  }
  if (!std::isfinite(sm_scale) || sm_scale < 0.0f) {
    fprintf(stderr, "[magi2_sage_attn_v4] invalid sm_scale=%g\n", static_cast<double>(sm_scale));
    std::abort();
  }
  const bool sparse = (sparse_top_p > 0.0f && sparse_top_p < 1.0f);
  const int valid_pad_q = ((valid + 127) / 128) * 128;
  const int valid_pad_k = ((valid + 63) / 64) * 64;
  const int n_qblk = valid_pad_q >> 7;
  const int n_kblk = valid_pad_k >> 6;
  const int repeat = hq / hkv;
  const SageV4WsLayout L = sage_v4_ws_layout(valid, hq, hkv, sparse);
  if (ws_bytes < L.total) {
    fprintf(stderr, "[magi2_sage_attn_v4] workspace too small: %zu < %zu\n", ws_bytes, L.total);
    std::abort();
  }

  uint8_t* ws = static_cast<uint8_t*>(Workspace);
  float* K_mean = reinterpret_cast<float*>(ws + L.k_mean);
  float* V_mean = reinterpret_cast<float*>(ws + L.v_mean);
  float* V_scale = reinterpret_cast<float*>(ws + L.v_scale);
  float* Kv_part = reinterpret_cast<float*>(ws + L.kv_part);
  int8_t* K_i8 = reinterpret_cast<int8_t*>(ws + L.k_i8);
  float* K_scale = reinterpret_cast<float*>(ws + L.k_scale);
  int8_t* V_i8_t = reinterpret_cast<int8_t*>(ws + L.v_i8_t);
  float* K_blk_mean = reinterpret_cast<float*>(ws + L.k_blk_mean);
  int8_t* Q_i8 = reinterpret_cast<int8_t*>(ws + L.q_i8);
  float* Q_scale = reinterpret_cast<float*>(ws + L.q_scale);
  float* Sink_eff = reinterpret_cast<float*>(ws + L.sink_eff);
  float* Q_blk_mean = reinterpret_cast<float*>(ws + L.q_blk_mean);
  int32_t* ActiveKIdx = reinterpret_cast<int32_t*>(ws + L.active_k_idx);
  int32_t* ActiveKCount = reinterpret_cast<int32_t*>(ws + L.active_k_count);

  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const uint16_t* qp = static_cast<const uint16_t*>(Q_hnd);
  const uint16_t* kp = static_cast<const uint16_t*>(K_hnd);
  const uint16_t* vp = static_cast<const uint16_t*>(V_hnd);
  const float* sinks = static_cast<const float*>(Sinks_f32);
  uint16_t* outp = static_cast<uint16_t*>(Out_shd);
  const int64_t h_stride = static_cast<int64_t>(valid) * 128;
  const int64_t t_stride = 128;

  k_sm80_sage_v4_kv_sum_minmax_part_d128<<<dim3(kStatSplits, hkv), 256, 0, st>>>(
      kp, vp, Kv_part, valid, h_stride, t_stride);
  CK_LAUNCH();
  k_sm80_sage_v4_kv_mean_scale_reduce_d128<<<hkv, 128, 0, st>>>(
      Kv_part, K_mean, V_mean, V_scale, valid);
  CK_LAUNCH();
  k_sm80_sage_v4_quant_k_blk64_d128<<<dim3(n_kblk, hkv), 256, 0, st>>>(
      kp, K_mean, K_i8, K_scale, sparse ? K_blk_mean : nullptr,
      valid, valid_pad_k, n_kblk, h_stride, t_stride);
  CK_LAUNCH();
  k_sm80_sage_v4_quant_v_trans_blk64_d128<<<dim3(n_kblk, hkv), 256, 0, st>>>(
      vp, V_mean, V_scale, V_i8_t, valid, n_kblk, h_stride, t_stride);
  CK_LAUNCH();

  sage_v4_run_q_and_flash(
      qp, K_mean, sinks, K_i8, K_scale, V_i8_t, V_mean, V_scale,
      Q_i8, Q_scale, Sink_eff, Q_blk_mean, K_blk_mean, ActiveKIdx, ActiveKCount, outp,
      valid, valid_pad_q, valid_pad_k, n_qblk, n_kblk, hq, repeat,
      out_h_lo, out_h_tot, sm_scale, sparse, sparse_top_p,
      sparse_local_radius, sparse_protected_tail, h_stride, t_stride, st);
}

void magi2_sage_attn_from_packed_qkv_d128(const void* Recv_qkv, const void* Sinks_f32, void* Out_shd,
                                          void* Workspace, size_t ws_bytes,
                                          int valid, int q_cnt, int kv_cnt, int kv_shared_reuse,
                                          int out_h_lo, int out_h_tot, float sm_scale,
                                          float sparse_top_p, int sparse_local_radius,
                                          int sparse_protected_tail, void* stream) {
  magi2_sage_attn_from_packed_qkv_d128_v2(
      Recv_qkv, Sinks_f32, Out_shd, Workspace, ws_bytes,
      nullptr, 0, 0,
      valid, q_cnt, kv_cnt, kv_shared_reuse,
      out_h_lo, out_h_tot, sm_scale, sparse_top_p, sparse_local_radius,
      sparse_protected_tail, stream);
}

size_t magi2_sage_attn_v4_mask_bytes(int valid, int hq) {
  if (valid <= 0 || hq <= 0) return 0;
  const int n_qblk = (valid + 127) / 128;
  const int n_kblk = (valid + 63) / 64;
  const int n_kwords = (n_kblk + 31) / 32;
  const size_t raw = static_cast<size_t>(hq) * static_cast<size_t>(n_qblk) *
                     static_cast<size_t>(n_kwords) * sizeof(uint32_t);
  return (raw + 15u) & ~size_t(15u);
}

void magi2_sage_attn_from_packed_qkv_d128_v2(const void* Recv_qkv, const void* Sinks_f32, void* Out_shd,
                                             void* Workspace, size_t ws_bytes,
                                             void* ExtMaskBits, size_t mask_bytes, int mask_mode,
                                             int valid, int q_cnt, int kv_cnt, int kv_shared_reuse,
                                             int out_h_lo, int out_h_tot, float sm_scale,
                                             float sparse_top_p, int sparse_local_radius,
                                             int sparse_protected_tail, void* stream) {
  if (mask_mode < 0 || mask_mode > 2) {
    fprintf(stderr, "[magi2_sage_attn_from_packed_qkv_v2] invalid mask_mode=%d (expected 0..2)\n",
            mask_mode);
    std::abort();
  }
  if (valid <= 0 || q_cnt <= 0) return;
  if (Recv_qkv == nullptr || Sinks_f32 == nullptr || Out_shd == nullptr ||
      Workspace == nullptr || out_h_lo < 0 || out_h_lo + q_cnt > out_h_tot ||
      (reinterpret_cast<uintptr_t>(Workspace) & 15u) != 0) {
    fprintf(stderr,
            "[magi2_sage_attn_from_packed_qkv] invalid config: q_cnt=%d kv_cnt=%d reuse=%d "
            "out_h_lo=%d out_h_tot=%d ws_aligned=%d Recv_qkv=%p Sinks_f32=%p Out_shd=%p "
            "Workspace=%p\n",
            q_cnt, kv_cnt, kv_shared_reuse, out_h_lo, out_h_tot,
            static_cast<int>((reinterpret_cast<uintptr_t>(Workspace) & 15u) == 0),
            Recv_qkv, Sinks_f32, Out_shd, Workspace);
    std::abort();
  }
  int hkv_eff = 0;
  if (kv_shared_reuse == 0) {
    if (kv_cnt <= 0 || q_cnt < kv_cnt || (q_cnt % kv_cnt) != 0) {
      fprintf(stderr, "[magi2_sage_attn_from_packed_qkv] invalid q_cnt=%d kv_cnt=%d\n", q_cnt, kv_cnt);
      std::abort();
    }
    hkv_eff = kv_cnt;
  } else {
    if (kv_cnt != 0) {
      fprintf(stderr, "[magi2_sage_attn_from_packed_qkv] kv_shared_reuse requires kv_cnt==0, got %d\n", kv_cnt);
      std::abort();
    }
    hkv_eff = 1;
  }
  if (!std::isfinite(sm_scale) || sm_scale < 0.0f) {
    fprintf(stderr, "[magi2_sage_attn_from_packed_qkv] invalid sm_scale=%g\n",
            static_cast<double>(sm_scale));
    std::abort();
  }
  const int stride_h = q_cnt + 2 * kv_cnt;
  const bool sparse = (sparse_top_p > 0.0f && sparse_top_p < 1.0f);
  if (sparse && mask_mode != 0) {
    const size_t need = magi2_sage_attn_v4_mask_bytes(valid, q_cnt);
    if (ExtMaskBits == nullptr || (reinterpret_cast<uintptr_t>(ExtMaskBits) & 3u) != 0 ||
        mask_bytes < need) {
      fprintf(stderr,
              "[magi2_sage_attn_from_packed_qkv_v2] invalid ExtMaskBits: ptr=%p aligned=%d "
              "mask_bytes=%zu need=%zu mask_mode=%d\n",
              ExtMaskBits,
              static_cast<int>((reinterpret_cast<uintptr_t>(ExtMaskBits) & 3u) == 0),
              mask_bytes, need, mask_mode);
      std::abort();
    }
  }
  const int valid_pad_q = ((valid + 127) / 128) * 128;
  const int valid_pad_k = ((valid + 63) / 64) * 64;
  const int n_qblk = valid_pad_q >> 7;
  const int n_kblk = valid_pad_k >> 6;
  const int repeat = q_cnt / hkv_eff;
  const SageV4WsLayout L = sage_v4_ws_layout(valid, q_cnt, hkv_eff, sparse);
  if (ws_bytes < L.total) {
    fprintf(stderr, "[magi2_sage_attn_from_packed_qkv] workspace too small: %zu < %zu\n",
            ws_bytes, L.total);
    std::abort();
  }

  uint8_t* ws = static_cast<uint8_t*>(Workspace);
  float* K_mean = reinterpret_cast<float*>(ws + L.k_mean);
  float* V_mean = reinterpret_cast<float*>(ws + L.v_mean);
  float* V_scale = reinterpret_cast<float*>(ws + L.v_scale);
  float* Kv_part = reinterpret_cast<float*>(ws + L.kv_part);
  int8_t* K_i8 = reinterpret_cast<int8_t*>(ws + L.k_i8);
  float* K_scale = reinterpret_cast<float*>(ws + L.k_scale);
  int8_t* V_i8_t = reinterpret_cast<int8_t*>(ws + L.v_i8_t);
  float* K_blk_mean = reinterpret_cast<float*>(ws + L.k_blk_mean);
  int8_t* Q_i8 = reinterpret_cast<int8_t*>(ws + L.q_i8);
  float* Q_scale = reinterpret_cast<float*>(ws + L.q_scale);
  float* Sink_eff = reinterpret_cast<float*>(ws + L.sink_eff);
  float* Q_blk_mean = reinterpret_cast<float*>(ws + L.q_blk_mean);
  int32_t* ActiveKIdx = reinterpret_cast<int32_t*>(ws + L.active_k_idx);
  int32_t* ActiveKCount = reinterpret_cast<int32_t*>(ws + L.active_k_count);

  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const uint16_t* qkv = static_cast<const uint16_t*>(Recv_qkv);
  const uint16_t* qp = qkv;
  const uint16_t* kp = qkv + static_cast<int64_t>(q_cnt) * 128;
  const uint16_t* vp = qkv + static_cast<int64_t>(q_cnt + kv_cnt) * 128;
  const float* sinks = static_cast<const float*>(Sinks_f32);
  uint16_t* outp = static_cast<uint16_t*>(Out_shd);
  const int64_t h_stride = 128;
  const int64_t t_stride = static_cast<int64_t>(stride_h) * 128;

  if (kv_shared_reuse == 0) {
    k_sm80_sage_v4_kv_sum_minmax_part_d128<<<dim3(kStatSplits, hkv_eff), 256, 0, st>>>(
        kp, vp, Kv_part, valid, h_stride, t_stride);
    CK_LAUNCH();
    k_sm80_sage_v4_kv_mean_scale_reduce_d128<<<hkv_eff, 128, 0, st>>>(
        Kv_part, K_mean, V_mean, V_scale, valid);
    CK_LAUNCH();
    k_sm80_sage_v4_quant_k_blk64_d128<<<dim3(n_kblk, hkv_eff), 256, 0, st>>>(
        kp, K_mean, K_i8, K_scale, sparse ? K_blk_mean : nullptr,
        valid, valid_pad_k, n_kblk, h_stride, t_stride);
    CK_LAUNCH();
    k_sm80_sage_v4_quant_v_trans_blk64_d128<<<dim3(n_kblk, hkv_eff), 256, 0, st>>>(
        vp, V_mean, V_scale, V_i8_t, valid, n_kblk, h_stride, t_stride);
    CK_LAUNCH();
  }

  sage_v4_run_q_and_flash(
      qp, K_mean, sinks, K_i8, K_scale, V_i8_t, V_mean, V_scale,
      Q_i8, Q_scale, Sink_eff, Q_blk_mean, K_blk_mean, ActiveKIdx, ActiveKCount, outp,
      valid, valid_pad_q, valid_pad_k, n_qblk, n_kblk, q_cnt, repeat,
      out_h_lo, out_h_tot, sm_scale, sparse, sparse_top_p,
      sparse_local_radius, sparse_protected_tail, h_stride, t_stride, st,
      reinterpret_cast<uint32_t*>(ExtMaskBits), mask_mode);
}

}  // extern "C"
