// Shared SM80 (GA100 / CMP 170HX) zero-spill PTX & warp-math primitives for libmagi2_sm80.so.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK_CUDA(x)                                                                          \
  do {                                                                                      \
    cudaError_t e__ = (x);                                                                  \
    if (e__ != cudaSuccess) {                                                               \
      fprintf(stderr, "[magi2_sm80] CUDA ERR %s at %s:%d\n", cudaGetErrorString(e__),       \
              __FILE__, __LINE__);                                                          \
      std::abort();                                                                         \
    }                                                                                       \
  } while (0)

#define CK_CUBLAS(x)                                                                        \
  do {                                                                                      \
    cublasStatus_t s__ = (x);                                                               \
    if (s__ != CUBLAS_STATUS_SUCCESS) {                                                     \
      fprintf(stderr, "[magi2_sm80] cuBLAS ERR %d at %s:%d\n", (int)s__, __FILE__,          \
              __LINE__);                                                                    \
      std::abort();                                                                         \
    }                                                                                       \
  } while (0)

#define CK_LAUNCH() CK_CUDA(cudaGetLastError())

namespace magi2_sm80 {

// RAII device guard: switches to `dev` when needed and restores the caller's device on scope exit.
struct DeviceGuard {
  int prev_ = -1;
  bool changed_ = false;
  explicit DeviceGuard(int dev) {
    if (cudaGetDevice(&prev_) != cudaSuccess) {
      (void)cudaGetLastError();
      prev_ = -1;
    }
    if (dev >= 0 && dev != prev_) {
      CK_CUDA(cudaSetDevice(dev));
      changed_ = true;
    }
  }
  ~DeviceGuard() {
    if (changed_ && prev_ >= 0) (void)cudaSetDevice(prev_);
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
};

inline void fill_e4m3_lut_host(float h_lut[256]) {
  for (int b = 0; b < 256; ++b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    float v = 0.0f;
    if (e == 15 && m == 7) {
      v = 0.0f;
    } else if (e == 0) {
      v = ldexpf(static_cast<float>(m) / 8.0f, -6);
    } else {
      v = ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    }
    h_lut[b] = s ? -v : v;
  }
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// NOTE: cp_commit() and cp_wait<N>() carry "memory" clobbers around every cp_async16 batch;
// omitting "memory" on per-element cp_async16 keeps register pressure <=126 (0 spill) in 2-CTA MoE kernels.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// NOTE: ldsm_x2/x4/x4_trans intentionally omit the "memory" clobber: __syncthreads() already
// separates SMEM writes from ldsm reads, and omitting the clobber prevents nvcc from serializing
// LDSM and IMMA instructions in SASS.
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

// SM80 BF16 Tensor Core MMA: D[16,8] += A[16,16] * B[16,8] (B col-major = B_row[8,16])
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// SM80 INT8 Tensor Core MMA (2x BF16 rate): D[16,8] (s32) += A[16,32] (s8) * B[32,8] (s8, B_row[8,32])
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// SM80 INT8 unsigned*signed Tensor Core MMA: D[16,8] (s32) += A[16,32] (u8) * B[32,8] (s8, B_row[8,32])
__device__ __forceinline__ void mma_u8s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ int8_t float_to_s8_rn(float x) {
  // PTX cvt.rni.s32.f32 maps NaN -> 0 and saturates +/-Inf, then clamp to symmetric int8 range.
  int v;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(v) : "f"(x));
  if (v > 127) v = 127;
  if (v < -127) v = -127;
  return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
  return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

// v0.6 Track F3/F4: Zero-XU IEEE-754 magic-FADD round-to-nearest-even -> signed int8 byte in [-127, 127].
// Bit-exact with float_to_s8_rn(x) for all finite inputs while executing 100% on GA100's 64-wide FP32 pipe
// (zero 4-wide XU F2I instructions!). Caller guarantees finite inputs (e.g., codebook * E4M3).
__device__ __forceinline__ uint32_t float_to_s8_magic_bits(float x) {
  const float c = fminf(fmaxf(x, -127.0f), 127.0f);
  return __float_as_uint(__fadd_rn(c, 12582912.0f));
}

__device__ __forceinline__ uint32_t float_to_s8_byte_fadd(float x) {
  return float_to_s8_magic_bits(x) & 0xFFu;
}

__device__ __forceinline__ uint32_t pack_s8x4_fadd(float a, float b, float c, float d) {
  const uint32_t u0 = float_to_s8_magic_bits(a);
  const uint32_t u1 = float_to_s8_magic_bits(b);
  const uint32_t u2 = float_to_s8_magic_bits(c);
  const uint32_t u3 = float_to_s8_magic_bits(d);
  const uint32_t ab = __byte_perm(u0, u1, 0x0040u);
  const uint32_t cd = __byte_perm(u2, u3, 0x0040u);
  return __byte_perm(ab, cd, 0x5410u);
}

// 5-instruction pure-ALU E4M3FN -> FP32 (0 __constant__ cache serialization, bit-exact with fill_e4m3_lut_host for all 0..255!)
__device__ __forceinline__ float e4m3_to_f32_alu(uint32_t b) {
  const uint32_t s = (b & 0x80u) << 24;
  const uint32_t u = b & 0x7Fu;
  const float norm = __uint_as_float(s | ((u << 20) + 0x3C000000u));
  const float sub = __uint_as_float(s | __float_as_uint(static_cast<float>(u) * 0.001953125f));
  return (u == 0x7Fu) ? 0.0f : ((u < 8u) ? sub : norm);
}

// Software round-to-nearest-even FP32 -> FP8 E4M3FN (matching torch.float8_e4m3fn & fill_e4m3_lut_host).
// Saturates +/-Inf and |x| >= 448 to +/-448 (0x7E/0xFE), maps NaN to 0.0 (0x00). Zero spill.
__device__ __forceinline__ uint8_t float_to_fp8_e4m3_rn(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const float ax = fabsf(x);
  if (!(ax == ax)) return 0u;  // NaN -> 0
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.015625f) {
    // Subnormal (2^-9 step); rounds up to 0x08 (min normal 2^-6) when m == 8.
    int m = __float2int_rn(ax * 512.0f);
    if (m < 0) m = 0;
    if (m > 8) m = 8;
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
  }
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  const uint32_t mant = bits & 0x7FFFFFu;
  const uint32_t lsb = (mant >> 20) & 1u;
  const uint32_t rounded = mant + 0x7FFFFu + lsb;
  uint32_t m3 = rounded >> 20;
  int e4 = exp + 7;
  if (m3 >= 8u) {
    m3 = 0u;
    ++e4;
  }
  if (e4 > 15 || (e4 == 15 && m3 > 6u)) {
    e4 = 15;
    m3 = 6u;
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | m3);
}

__device__ __forceinline__ uint32_t pack_u8x4(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 8) |
         (static_cast<uint32_t>(c) << 16) | (static_cast<uint32_t>(d) << 24);
}

// Fast 1-instruction SM80 hardware ex2.approx.ftz.f32 (avoids ~15-instr IEEE software wrapper!)
__device__ __forceinline__ float ex2_approx_f32(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_approx_f32(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint64_t ld_acq_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// Bank-conflict-free XOR swizzle for 16-byte chunks within 64-byte or 128-byte SMEM rows:
// 64-byte row = 16 banks (half cycle): rows 0&1 already differ by 16 banks -> XOR with (row >> 1) & 3!
// 128-byte row = 32 banks (full cycle): rows 0..7 all start at bank 0 -> XOR with (row & 7)!
__device__ __forceinline__ int swizzle_c16_4(int row, int c16) {
  return c16 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int swizzle_c16_8(int row, int c16) {
  return c16 ^ (row & 7);
}

// MAGI-2 clamped SwiGLU7 scalar helper (fast hardware ex2 + rcp: branchless & -Inf-safe!)
__device__ __forceinline__ float swiglu7_f32(float g, float u) {
  const float gc = fmaxf(fminf(g, 7.0f), -60.0f);
  const float uc = fminf(fmaxf(u, -7.0f), 7.0f);
  const float sig = rcp_approx_f32(1.0f + ex2_approx_f32(-2.4554669596f * gc));  // -1.702 * log2(e)
  return (gc * sig) * (uc + 1.0f);
}

// Kronecker H4^4 warp-butterfly FWHT-256 (0 SMEM, 0 matrix loads)
__device__ __forceinline__ void h4_inplace(float& x0, float& x1, float& x2, float& x3) {
  const float s = (x0 + x1) + (x2 + x3);
  const float y0 = fmaf(-2.0f, x3, s);
  const float y1 = fmaf(-2.0f, x2, s);
  const float y2 = fmaf(-2.0f, x1, s);
  const float y3 = fmaf(-2.0f, x0, s);
  x0 = y0;
  x1 = y1;
  x2 = y2;
  x3 = y3;
}

__device__ __forceinline__ void fwht256_warp_inplace(float (&x)[8], int lane) {
  h4_inplace(x[0], x[1], x[2], x[3]);
  h4_inplace(x[4], x[5], x[6], x[7]);

  const int d1_is_odd = lane & 1;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float o0 = __shfl_xor_sync(0xffffffffu, x[k], 1);
    const float o1 = __shfl_xor_sync(0xffffffffu, x[k + 4], 1);
    float a0 = d1_is_odd ? o0 : x[k];
    float a1 = d1_is_odd ? o1 : x[k + 4];
    float a2 = d1_is_odd ? x[k] : o0;
    float a3 = d1_is_odd ? x[k + 4] : o1;
    h4_inplace(a0, a1, a2, a3);
    x[k] = d1_is_odd ? a2 : a0;
    x[k + 4] = d1_is_odd ? a3 : a1;
  }

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float v = x[k];
    const float opp = __shfl_xor_sync(0xffffffffu, v, 6);
    float s = v + __shfl_xor_sync(0xffffffffu, v, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    x[k] = fmaf(-2.0f, opp, s);
  }

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float v = x[k];
    const float opp = __shfl_xor_sync(0xffffffffu, v, 24);
    float s = v + __shfl_xor_sync(0xffffffffu, v, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    x[k] = fmaf(-2.0f, opp, s) * 0.0625f;
  }
}

}  // namespace magi2_sm80
