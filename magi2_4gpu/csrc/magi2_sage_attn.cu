// Track B2: Zero-spill SM80 SageAttention with exact sink & native GQA (GA100 / CMP 170HX).
// INT8 QK^T (m16n8k32) + K-smooth + algebraically exact sink + BF16 PV (m16n8k16).
#include "sm80_common.cuh"
#include "magi2_sm80_abi.h"

using namespace magi2_sm80;

namespace {

constexpr float kLog2e = 1.4426950408889634f;

__host__ __device__ __forceinline__ size_t align256(size_t x) {
  return (x + 255u) & ~static_cast<size_t>(255u);
}

struct SageWsLayout {
  size_t k_mean;
  size_t q_i8;
  size_t q_scale;
  size_t sink_eff;
  size_t k_i8;
  size_t k_scale;
  size_t total;
};

__host__ __device__ __forceinline__ SageWsLayout sage_ws_layout(int valid_pad, int hq, int hkv) {
  SageWsLayout L;
  const int n_kblk = valid_pad >> 6;
  size_t off = 0;
  L.k_mean = off;   off = align256(off + static_cast<size_t>(hkv) * 128 * sizeof(float));
  L.q_i8 = off;     off = align256(off + static_cast<size_t>(hq) * valid_pad * 128);
  L.q_scale = off;  off = align256(off + static_cast<size_t>(hq) * valid_pad * sizeof(float));
  L.sink_eff = off; off = align256(off + static_cast<size_t>(hq) * valid_pad * sizeof(float));
  L.k_i8 = off;     off = align256(off + static_cast<size_t>(hkv) * valid_pad * 128);
  L.k_scale = off;  off = align256(off + static_cast<size_t>(hkv) * n_kblk * sizeof(float));
  L.total = align256(off);
  return L;
}

// =========================================================================
// 1. K_mean [hkv, 128] = mean over valid rows of K_hnd [hkv, valid, 128]
// =========================================================================
__global__ void __launch_bounds__(256, 4) k_sm80_sage_k_mean_d128(
    const uint16_t* __restrict__ K_hnd,
    float* __restrict__ K_mean,
    int valid) {
  __shared__ float s_sum[2][128];
  const int kv_h = blockIdx.x;
  const int tid = threadIdx.x;
  const int half = tid >> 7;  // 0 or 1
  const int d = tid & 127;

  float sum = 0.0f;
  const uint16_t* kp = K_hnd + static_cast<int64_t>(kv_h) * valid * 128 + d;
  for (int r = half; r < valid; r += 2) {
    sum += __uint_as_float(static_cast<uint32_t>(__ldg(kp + static_cast<int64_t>(r) * 128)) << 16);
  }
  s_sum[half][d] = sum;
  __syncthreads();

  if (tid < 128) {
    K_mean[static_cast<int64_t>(kv_h) * 128 + tid] =
        (s_sum[0][tid] + s_sum[1][tid]) / static_cast<float>(valid);
  }
}

// =========================================================================
// 2. Quantize Q with K-smoothing + exact sink shift (1 warp per row)
// =========================================================================
__global__ void __launch_bounds__(256, 4) k_sm80_sage_quant_q_d128(
    const uint16_t* __restrict__ Q_hnd,
    const float* __restrict__ K_mean,
    const float* __restrict__ Sinks,
    int8_t* __restrict__ Q_i8,
    float* __restrict__ Q_scale,
    float* __restrict__ Sink_eff,
    int valid, int valid_pad, int hq, int repeat, float sm_scale) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int total_warps = hq * valid_pad;
  if (warp_global >= total_warps) return;
  const int q_h = warp_global / valid_pad;
  const int row = warp_global - q_h * valid_pad;
  const int lane = threadIdx.x & 31;
  const int64_t dst = static_cast<int64_t>(q_h) * valid_pad + row;

  if (row >= valid) {
    *reinterpret_cast<uint32_t*>(Q_i8 + dst * 128 + lane * 4) = 0u;
    if (lane == 0) {
      Q_scale[dst] = 0.0f;
      Sink_eff[dst] = -1e30f;
    }
    return;
  }

  const uint2 qv = *reinterpret_cast<const uint2*>(
      Q_hnd + (static_cast<int64_t>(q_h) * valid + row) * 128 + lane * 4);
  const float4 kmv = *reinterpret_cast<const float4*>(
      K_mean + static_cast<int64_t>(q_h / repeat) * 128 + lane * 4);
  const float q[4] = {__uint_as_float(qv.x << 16), __uint_as_float(qv.x & 0xFFFF0000u),
                      __uint_as_float(qv.y << 16), __uint_as_float(qv.y & 0xFFFF0000u)};
  const float km[4] = {kmv.x, kmv.y, kmv.z, kmv.w};

  float dot = 0.0f;
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    dot = fmaf(q[j], km[j], dot);
    amax = fmaxf(amax, fabsf(q[j]));
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    dot += __shfl_xor_sync(0xffffffffu, dot, off);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float denom = fmaxf(amax, 1e-12f);
  const float sc = denom * (1.0f / 127.0f);
  const float inv_sc = 127.0f / denom;

  *reinterpret_cast<uint32_t*>(Q_i8 + dst * 128 + lane * 4) =
      pack_s8x4(float_to_s8_rn(q[0] * inv_sc), float_to_s8_rn(q[1] * inv_sc),
                float_to_s8_rn(q[2] * inv_sc), float_to_s8_rn(q[3] * inv_sc));
  if (lane == 0) {
    Q_scale[dst] = sc;
    Sink_eff[dst] = __ldg(Sinks + q_h) - dot * sm_scale;
  }
}

// =========================================================================
// 3. Block-64 K-smoothed INT8 quantization (2 passes over 64 rows)
// =========================================================================
__global__ void __launch_bounds__(256, 4) k_sm80_sage_quant_k_blk64_d128(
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

  if (tid < 128) s_km[tid] = __ldg(K_mean + static_cast<int64_t>(kv_h) * 128 + tid);
  __syncthreads();

  const float km0 = s_km[d + 0], km1 = s_km[d + 1], km2 = s_km[d + 2], km3 = s_km[d + 3];
  const int k_base = blk * 64;
  const uint16_t* k_hnd_base = K_hnd + static_cast<int64_t>(kv_h) * valid * 128;

  // Pass 1: exact block absmax of |K - K_mean|.
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_blk = warp * 8 + i;
    const int k_row = k_base + r_blk;
    if (k_row < valid) {
      const uint2 kv = *reinterpret_cast<const uint2*>(k_hnd_base + static_cast<int64_t>(k_row) * 128 + d);
      const float v0 = __uint_as_float(kv.x << 16) - km0;
      const float v1 = __uint_as_float(kv.x & 0xFFFF0000u) - km1;
      const float v2 = __uint_as_float(kv.y << 16) - km2;
      const float v3 = __uint_as_float(kv.y & 0xFFFF0000u) - km3;
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                        fmaxf(fabsf(v2), fabsf(v3))));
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
  const float blk_scale = denom / 127.0f;
  const float inv_sc = 127.0f / denom;

  // Pass 2: quantize and store coalesced uint32_t per lane.
  int8_t* k_i8_base = K_i8 + static_cast<int64_t>(kv_h) * valid_pad * 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_blk = warp * 8 + i;
    const int k_row = k_base + r_blk;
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
  if (tid == 0) K_scale[static_cast<int64_t>(kv_h) * n_kblk + blk] = blk_scale;
}

// =========================================================================
// 4. FlashAttention: INT8 QK^T + exact sink + BF16 PV (56 KiB dynamic SMEM)
// =========================================================================
__global__ void __launch_bounds__(128, 2) k_sm80_sage_flash_attn_d128(
    const int8_t* __restrict__ Q_i8,
    const float* __restrict__ Q_scale,
    const float* __restrict__ Sink_eff,
    const int8_t* __restrict__ K_i8,
    const float* __restrict__ K_scale,
    const uint16_t* __restrict__ V_hnd,
    uint16_t* __restrict__ Out_shd,
    int valid, int valid_pad, int n_kblk, int repeat,
    int out_h_lo, int out_h_tot, float sm_scale) {
  extern __shared__ uint8_t smem[];
  int8_t* sQ = reinterpret_cast<int8_t*>(smem);                 // 8192 B
  int8_t* sK0 = reinterpret_cast<int8_t*>(smem + 8192);         // 8192 B
  int8_t* sK1 = reinterpret_cast<int8_t*>(smem + 16384);        // 8192 B
  uint16_t* sV0 = reinterpret_cast<uint16_t*>(smem + 24576);    // 16384 B
  uint16_t* sV1 = reinterpret_cast<uint16_t*>(smem + 40960);    // 16384 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int q_h = blockIdx.y;
  const int kv_h = q_h / repeat;
  const int r0 = warp * 16 + groupID;
  const int r1 = r0 + 8;
  const int64_t q_row0 = static_cast<int64_t>(q_h) * valid_pad + m0 + r0;
  const int64_t q_row1 = static_cast<int64_t>(q_h) * valid_pad + m0 + r1;

  // Load sQ [64, 128] (512 chunks of 16B = 4/thread), swizzle_c16_8.
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int chunk = c * 128 + tid;
    const int row = chunk >> 3;  // 0..63
    const int c16 = chunk & 7;   // 0..7
    const int swz = swizzle_c16_8(row, c16);
    const bool ok = (m0 + row) < valid;
    cp_async16(sQ + row * 128 + swz * 16,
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
  float m_i[2], l_i[2], q_sc[2];
  m_i[0] = (m0 + r0 < valid) ? (__ldg(Sink_eff + q_row0) * kLog2e) : 0.0f;
  m_i[1] = (m0 + r1 < valid) ? (__ldg(Sink_eff + q_row1) * kLog2e) : 0.0f;
  l_i[0] = 1.0f;
  l_i[1] = 1.0f;
  q_sc[0] = __ldg(Q_scale + q_row0) * sm_scale * kLog2e;
  q_sc[1] = __ldg(Q_scale + q_row1) * sm_scale * kLog2e;

  // Prefetch kb=0 into stage 0.
  {
    int8_t* sK = sK0;
    uint16_t* sV = sV0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int chunk = c * 128 + tid;
      const int row = chunk >> 3;
      const int c16 = chunk & 7;
      const int swz = swizzle_c16_8(row, c16);
      const bool ok = row < valid;
      cp_async16(sK + row * 128 + swz * 16,
                 ok ? (K_i8 + (static_cast<int64_t>(kv_h) * valid_pad + row) * 128 + c16 * 16) : K_i8,
                 ok);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int chunk = c * 128 + tid;
      const int row = chunk >> 4;  // 0..63
      const int c16 = chunk & 15;  // 0..15
      const int swz = swizzle_c16_8(row, c16);
      const bool ok = row < valid;
      cp_async16(sV + row * 128 + swz * 8,
                 ok ? (V_hnd + (static_cast<int64_t>(kv_h) * valid + row) * 128 + c16 * 8) : V_hnd,
                 ok);
    }
    cp_commit();
  }

  for (int kb = 0; kb < n_kblk; ++kb) {
    const int st = kb & 1;
    int8_t* sK = (st == 0) ? sK0 : sK1;
    uint16_t* sV = (st == 0) ? sV0 : sV1;
    int8_t* sK_next = (st == 0) ? sK1 : sK0;
    uint16_t* sV_next = (st == 0) ? sV1 : sV0;

    if (kb + 1 < n_kblk) {
      const int nb = kb + 1;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int chunk = c * 128 + tid;
        const int row = chunk >> 3;
        const int c16 = chunk & 7;
        const int swz = swizzle_c16_8(row, c16);
        const bool ok = (nb * 64 + row) < valid;
        cp_async16(sK_next + row * 128 + swz * 16,
                   ok ? (K_i8 + (static_cast<int64_t>(kv_h) * valid_pad + nb * 64 + row) * 128 + c16 * 16) : K_i8,
                   ok);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int chunk = c * 128 + tid;
        const int row = chunk >> 4;
        const int c16 = chunk & 15;
        const int swz = swizzle_c16_8(row, c16);
        const bool ok = (nb * 64 + row) < valid;
        cp_async16(sV_next + row * 128 + swz * 8,
                   ok ? (V_hnd + (static_cast<int64_t>(kv_h) * valid + nb * 64 + row) * 128 + c16 * 8) : V_hnd,
                   ok);
      }
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    // Stage 1: S = Q_i8 @ K_i8^T via mma_s8 (4 x k=32 = 128).
    int32_t s_i32[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) s_i32[nt][j] = 0;
    }
#pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
      const int a_row = warp * 16 + (lane & 15);
      const int a_c16 = (lane >> 4) + 2 * kd;
      const int a_swz = swizzle_c16_8(a_row, a_c16);
      uint32_t a[4];
      ldsm_x4(a, sQ + a_row * 128 + a_swz * 16);

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int b_row = nt * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int b_c16 = ((lane >> 3) & 1) + 2 * kd;
        const int b_swz = swizzle_c16_8(b_row, b_c16);
        uint32_t b[4];
        ldsm_x4(b, sK + b_row * 128 + b_swz * 16);
        mma_s8(s_i32[2 * nt], a, b[0], b[1]);
        mma_s8(s_i32[2 * nt + 1], a, b[2], b[3]);
      }
    }

    // Stage 2: FP32 online softmax with native sink & valid mask.
    const float k_sc = __ldg(K_scale + static_cast<int64_t>(kv_h) * n_kblk + kb);
    const float sc0 = q_sc[0] * k_sc;
    const float sc1 = q_sc[1] * k_sc;
    float mx0 = -1e30f, mx1 = -1e30f;
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
      const int col = kb * 64 + ti * 8 + 2 * tid_in_group;
      const float v0 = (col < valid) ? (static_cast<float>(s_i32[ti][0]) * sc0) : -1e30f;
      const float v1 = (col + 1 < valid) ? (static_cast<float>(s_i32[ti][1]) * sc0) : -1e30f;
      const float v2 = (col < valid) ? (static_cast<float>(s_i32[ti][2]) * sc1) : -1e30f;
      const float v3 = (col + 1 < valid) ? (static_cast<float>(s_i32[ti][3]) * sc1) : -1e30f;
      mx0 = fmaxf(mx0, fmaxf(v0, v1));
      mx1 = fmaxf(mx1, fmaxf(v2, v3));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float m_new0 = fmaxf(m_i[0], mx0);
    const float m_new1 = fmaxf(m_i[1], mx1);
    const float alpha0 = exp2f(m_i[0] - m_new0);
    const float alpha1 = exp2f(m_i[1] - m_new1);
    l_i[0] *= alpha0;
    l_i[1] *= alpha1;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o_acc[dt][0] *= alpha0;
      o_acc[dt][1] *= alpha0;
      o_acc[dt][2] *= alpha1;
      o_acc[dt][3] *= alpha1;
    }

    uint32_t p_bf16[4][4];
    float rs0 = 0.0f, rs1 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int idx0 = 2 * kt;      // cols kt*16 + 0..7
      const int idx1 = 2 * kt + 1;  // cols kt*16 + 8..15
      const int col0 = kb * 64 + kt * 16 + 2 * tid_in_group;
      const int col1 = col0 + 8;
      const bool m0a = (col0 < valid), m1a = (col0 + 1 < valid);
      const bool m0b = (col1 < valid), m1b = (col1 + 1 < valid);
      const float p00 = m0a ? exp2f(static_cast<float>(s_i32[idx0][0]) * sc0 - m_new0) : 0.0f;
      const float p01 = m1a ? exp2f(static_cast<float>(s_i32[idx0][1]) * sc0 - m_new0) : 0.0f;
      const float p02 = m0a ? exp2f(static_cast<float>(s_i32[idx0][2]) * sc1 - m_new1) : 0.0f;
      const float p03 = m1a ? exp2f(static_cast<float>(s_i32[idx0][3]) * sc1 - m_new1) : 0.0f;
      const float p10 = m0b ? exp2f(static_cast<float>(s_i32[idx1][0]) * sc0 - m_new0) : 0.0f;
      const float p11 = m1b ? exp2f(static_cast<float>(s_i32[idx1][1]) * sc0 - m_new0) : 0.0f;
      const float p12 = m0b ? exp2f(static_cast<float>(s_i32[idx1][2]) * sc1 - m_new1) : 0.0f;
      const float p13 = m1b ? exp2f(static_cast<float>(s_i32[idx1][3]) * sc1 - m_new1) : 0.0f;
      p_bf16[kt][0] = pack_bf16x2_rn(p00, p01);
      p_bf16[kt][1] = pack_bf16x2_rn(p02, p03);
      p_bf16[kt][2] = pack_bf16x2_rn(p10, p11);
      p_bf16[kt][3] = pack_bf16x2_rn(p12, p13);
      rs0 += (p00 + p01) + (p10 + p11);
      rs1 += (p02 + p03) + (p12 + p13);
    }
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
    rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
    rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
    l_i[0] += rs0;
    l_i[1] += rs1;
    m_i[0] = m_new0;
    m_i[1] = m_new1;

    // Stage 3: O += P_bf16 @ V_bf16 via mma_bf16 + ldsm_x4_trans.
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const int k_row = kt * 16 + (lane & 15);
        const int c16 = swizzle_c16_8(k_row, dt * 2 + (lane >> 4));
        uint32_t v_b[4];
        ldsm_x4_trans(v_b, sV + k_row * 128 + c16 * 8);
        mma_bf16(o_acc[2 * dt], p_bf16[kt], v_b[0], v_b[1]);
        mma_bf16(o_acc[2 * dt + 1], p_bf16[kt], v_b[2], v_b[3]);
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize by l_i and write packed BF16 pairs to Out_shd.
  const float inv_l0 = 1.0f / l_i[0];
  const float inv_l1 = 1.0f / l_i[1];
  const int64_t out_base0 = (static_cast<int64_t>(m0 + r0) * out_h_tot + (out_h_lo + q_h)) * 128;
  const int64_t out_base1 = (static_cast<int64_t>(m0 + r1) * out_h_tot + (out_h_lo + q_h)) * 128;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int idx = 2 * dt + t;
      const int col = dt * 16 + t * 8 + 2 * tid_in_group;
      const uint32_t p0 = pack_bf16x2_rn(o_acc[idx][0] * inv_l0, o_acc[idx][1] * inv_l0);
      const uint32_t p1 = pack_bf16x2_rn(o_acc[idx][2] * inv_l1, o_acc[idx][3] * inv_l1);
      if (m0 + r0 < valid) *reinterpret_cast<uint32_t*>(Out_shd + out_base0 + col) = p0;
      if (m0 + r1 < valid) *reinterpret_cast<uint32_t*>(Out_shd + out_base1 + col) = p1;
    }
  }
}

}  // namespace

extern "C" {

size_t magi2_sage_attn_ws_bytes(int valid, int hq, int hkv) {
  if (valid <= 0 || hq <= 0 || hkv <= 0) return 0;
  const int valid_pad = ((valid + 63) / 64) * 64;
  return sage_ws_layout(valid_pad, hq, hkv).total;
}

void magi2_sage_attn_d128(const void* Q_hnd, const void* K_hnd, const void* V_hnd,
                          const void* Sinks_f32, void* Out_shd,
                          void* Workspace, size_t ws_bytes,
                          int valid, int hq, int hkv,
                          int out_h_lo, int out_h_tot, float sm_scale, void* stream) {
  if (valid <= 0 || hq <= 0 || hkv <= 0) return;
  const int valid_pad = ((valid + 63) / 64) * 64;
  const int n_kblk = valid_pad >> 6;
  const int repeat = hq / hkv;
  const SageWsLayout L = sage_ws_layout(valid_pad, hq, hkv);
  if (ws_bytes < L.total) {
    fprintf(stderr, "[magi2_sage_attn] workspace too small: %zu < %zu\n", ws_bytes, L.total);
    std::abort();
  }

  uint8_t* ws = static_cast<uint8_t*>(Workspace);
  float* K_mean = reinterpret_cast<float*>(ws + L.k_mean);
  int8_t* Q_i8 = reinterpret_cast<int8_t*>(ws + L.q_i8);
  float* Q_scale = reinterpret_cast<float*>(ws + L.q_scale);
  float* Sink_eff = reinterpret_cast<float*>(ws + L.sink_eff);
  int8_t* K_i8 = reinterpret_cast<int8_t*>(ws + L.k_i8);
  float* K_scale = reinterpret_cast<float*>(ws + L.k_scale);

  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const uint16_t* qp = static_cast<const uint16_t*>(Q_hnd);
  const uint16_t* kp = static_cast<const uint16_t*>(K_hnd);
  const uint16_t* vp = static_cast<const uint16_t*>(V_hnd);
  const float* sinks = static_cast<const float*>(Sinks_f32);
  uint16_t* outp = static_cast<uint16_t*>(Out_shd);

  k_sm80_sage_k_mean_d128<<<hkv, 256, 0, st>>>(kp, K_mean, valid);
  k_sm80_sage_quant_q_d128<<<(hq * valid_pad + 7) / 8, 256, 0, st>>>(
      qp, K_mean, sinks, Q_i8, Q_scale, Sink_eff, valid, valid_pad, hq, repeat, sm_scale);
  k_sm80_sage_quant_k_blk64_d128<<<dim3(n_kblk, hkv), 256, 0, st>>>(
      kp, K_mean, K_i8, K_scale, valid, valid_pad, n_kblk);

  static uint32_t attr_set_mask = 0u;
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 32 && !(attr_set_mask & (1u << dev))) {
    CK_CUDA(cudaFuncSetAttribute(k_sm80_sage_flash_attn_d128,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
    attr_set_mask |= (1u << dev);
  }
  k_sm80_sage_flash_attn_d128<<<dim3((valid + 63) / 64, hq), 128, 57344, st>>>(
      Q_i8, Q_scale, Sink_eff, K_i8, K_scale, vp, outp,
      valid, valid_pad, n_kblk, repeat, out_h_lo, out_h_tot, sm_scale);
}

}  // extern "C"
