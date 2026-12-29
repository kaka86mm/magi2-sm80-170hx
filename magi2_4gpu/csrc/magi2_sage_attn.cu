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

// SM80 INT8 Tensor Core MMA: D[16,8] (s32) += A[16,32] (u8) * B[32,8] (s8, B_row[8,32])
__device__ __forceinline__ void mma_u8s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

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

}  // extern "C"
