// MAGI-2 SM80 (GA100 / CMP 170HX) Zero-Spill CUDA C++ Kernel & Dual-Island Collective Library.
// Built with: nvcc -O3 -std=c++20 -arch=sm_80 -shared -Xcompiler -fPIC -Xptxas=-v -lcublas -lrt
// Enforces 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads across all kernels.
//
// Directly incorporates battle-tested SM80 & Dual-Island NV12/DMA patterns from dsv41-tp4-nvlink-170hx:
//   1. DualIslandA2A: Auto-topology NV12 P2P + 4-slot full-duplex Copy-Engine DMA all_to_all
//   2. k_sm80_unpack_w4a8_indexed: 128-bit uint4 stores + __constant__ E4M3 LUT
//   3. k_sm80_swiglu7_fwht256 & k_sm80_fwht256: Zero-SMEM Kronecker H4^4 warp-butterfly
//   4. MoeCublasPool: 4-stream persistent cuBLAS BF16-TC with LPT balancing & zero host sync
//   5. k_sm80_gather_rows_u4 & k_sm80_weighted_scatter_add_u4: Zero-alloc MoE gather/scatter
//   6. k_sm80_mhc_rmsnorm_proj: 1-pass cp.async + 2-part BF16-TC mma.sync.m16n8k16 + sum_sq
//   7. k_sm80_rms_norm_modality, k_sm80_qk_norm_invperm_rope, k_sm80_pack_qkv_s2h,
//      k_sm80_unpack_qkv_s2h_hnd, k_sm80_unpack_qkv_s2h_shd, k_sm80_flash_sink_rescale,
//      k_sm80_h2s_perm_sigmoid_gate
//   8. sm80_moe_route_exact: 3-part BF16-TC exact FP32 router + 1-warp top-8 epilogue
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <linux/mempolicy.h>
#include <new>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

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

namespace {

// =========================================================================
// Constant LUT & SM80 inline PTX helpers
// =========================================================================

__constant__ float c_e4m3_lut[256];

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p))
               : "memory");
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
  return out;
}
__device__ __forceinline__ uint64_t ld_acq_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void h4_inplace(float& x0, float& x1, float& x2, float& x3) {
  const float s = (x0 + x1) + (x2 + x3);
  const float y0 = fmaf(-2.0f, x3, s);
  const float y1 = fmaf(-2.0f, x2, s);
  const float y2 = fmaf(-2.0f, x1, s);
  const float y3 = fmaf(-2.0f, x0, s);
  x0 = y0; x1 = y1; x2 = y2; x3 = y3;
}

// =========================================================================
// 1. Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA all_to_all
// =========================================================================

constexpr uint32_t kCtrlMagic = 0x4D474132u;  // "MGA2"
constexpr int kDmaSlots = 4;
constexpr int kP2pSlots = 2;
constexpr size_t kMaxDmaChunk = 4u << 20;   // 4 MiB per quarter-chunk (64 MiB/island SHM)
constexpr size_t kP2pChunk = 16u << 20;     // 16 MiB per slot (32 MiB VRAM total)

struct alignas(64) Flag64 {
  uint64_t seq;
  uint64_t pad[7];
};

struct HostCtrl {
  std::atomic<uint32_t> magic;
  std::atomic<uint32_t> ready;
  std::atomic<uint32_t> bar_count;
  std::atomic<uint32_t> bar_sense;
  int rank_dev[4];
  int rank_numa[4];
  int rank_peer[4];
  cudaIpcMemHandle_t ipc_handle[4];
};

__global__ void __launch_bounds__(32) k_a2a_barrier4(
    Flag64* my_flag, const Flag64* f0, const Flag64* f1, const Flag64* f2, const Flag64* f3,
    uint64_t seq) {
  if (threadIdx.x == 0) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    st_rel_sys(&my_flag->seq, seq);
  }
  const int lane = static_cast<int>(threadIdx.x);
  bool ok = (lane >= 4);
  const uint64_t* fp = (lane == 0)   ? &f0->seq
                       : (lane == 1) ? &f1->seq
                       : (lane == 2) ? &f2->seq
                                     : &f3->seq;
  while (!__all_sync(0xffffffffu, ok)) {
    if (!ok) {
      ok = ld_acq_sys(fp) == seq;
      if (!ok) __nanosleep(16);
    }
  }
}

__global__ void __launch_bounds__(32) k_p2p_barrier2(
    Flag64* my_flag, const Flag64* peer_flag, uint64_t seq) {
  if (threadIdx.x == 0) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    st_rel_sys(&my_flag->seq, seq);
  }
  const int lane = static_cast<int>(threadIdx.x);
  bool ok = (lane >= 2);
  const uint64_t* fp = (lane == 0) ? &my_flag->seq : &peer_flag->seq;
  while (!__all_sync(0xffffffffu, ok)) {
    if (!ok) {
      ok = ld_acq_sys(fp) == seq;
      if (!ok) __nanosleep(16);
    }
  }
}

int read_numa_node_for_dev(int dev) {
  char bdf[64]{};
  if (cudaDeviceGetPCIBusId(bdf, static_cast<int>(sizeof(bdf)), dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  std::string s(bdf);
  for (char& c : s) c = static_cast<char>(tolower(static_cast<unsigned char>(c)));
  const size_t colon = s.find(':');
  if (colon != std::string::npos && colon > 4) s = s.substr(colon - 4);
  std::ifstream f("/sys/bus/pci/devices/" + s + "/numa_node");
  int node = -1;
  if (f && (f >> node)) return node;
  return -1;
}

void numa_prefer_node(void* addr, size_t len, int node) {
#if defined(__linux__) && defined(__NR_mbind) && defined(MPOL_PREFERRED)
  if (node < 0 || node >= 64) return;
  unsigned long nodemask = 1ul << node;
  (void)syscall(__NR_mbind, addr, len, MPOL_PREFERRED, &nodemask, 64ul, 0);
#else
  (void)addr; (void)len; (void)node;
#endif
}

size_t round_up_4k(size_t x) { return (x + 4095u) & ~4095u; }

int shm_open_create(const std::string& name, size_t size, uint8_t** out_base) {
  int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0 && errno == EEXIST) {
    shm_unlink(name.c_str());
    fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  }
  if (fd < 0) {
    fprintf(stderr, "[magi2_sm80] shm_open create %s failed: %s\n", name.c_str(), strerror(errno));
    std::abort();
  }
  if (ftruncate(fd, static_cast<off_t>(size)) != 0) {
    fprintf(stderr, "[magi2_sm80] ftruncate %s failed\n", name.c_str());
    std::abort();
  }
  void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) {
    fprintf(stderr, "[magi2_sm80] mmap %s failed\n", name.c_str());
    std::abort();
  }
  *out_base = static_cast<uint8_t*>(p);
  return fd;
}

int shm_open_existing(const std::string& name, size_t size, uint8_t** out_base) {
  for (int tries = 0; tries < 30000; ++tries) {
    int fd = shm_open(name.c_str(), O_RDWR, 0);
    if (fd >= 0) {
      struct stat st{};
      if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= size) {
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) {
          *out_base = static_cast<uint8_t*>(p);
          return fd;
        }
      }
      close(fd);
    }
    usleep(1000);
  }
  fprintf(stderr, "[magi2_sm80] timeout opening shm %s\n", name.c_str());
  std::abort();
}

struct DualIslandA2A {
  int rank = 0;
  int dev = 0;
  int my_isl = 0;
  int my_pos = 0;
  int peer = 1;
  int other_isl = 1;
  int rem0 = 2;
  int rem1 = 3;
  int isl_members[2][2]{{0, 1}, {2, 3}};
  int isl_numa[2]{0, 1};
  bool ready_ok = false;

  std::string ctrl_name;
  std::string isl_name[2];
  HostCtrl* ctrl = nullptr;
  int ctrl_fd = -1;
  uint32_t bar_sense_local = 0;

  size_t isl_size = 0;
  uint8_t* isl_base[2]{nullptr, nullptr};
  int isl_fd[2]{-1, -1};
  Flag64* shm_flags[kDmaSlots][4]{};

  uint8_t* own_p2p = nullptr;
  uint8_t* peer_p2p = nullptr;
  size_t p2p_data_bytes = 0;
  Flag64* p2p_my_flag[kP2pSlots]{};
  Flag64* p2p_peer_flag[kP2pSlots]{};

  cudaStream_t s_h2d = nullptr;
  cudaStream_t s_nvlink = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_nvlink_done = nullptr;
  cudaEvent_t ev_d2h[kDmaSlots]{};
  cudaEvent_t ev_h2d[kDmaSlots]{};
  bool h2d_used[kDmaSlots]{false, false, false, false};
  uint64_t dma_seq = 0;
  uint64_t p2p_seq = 0;

  void host_barrier() {
    bar_sense_local ^= 1u;
    const uint32_t sense = bar_sense_local;
    const uint32_t prev = ctrl->bar_count.fetch_add(1u, std::memory_order_acq_rel);
    if (prev == 3u) {
      ctrl->bar_count.store(0u, std::memory_order_relaxed);
      ctrl->bar_sense.store(sense, std::memory_order_release);
    } else {
      while (ctrl->bar_sense.load(std::memory_order_acquire) != sense) {
        __builtin_ia32_pause();
      }
    }
  }

  uint8_t* shm_buf(int isl, int slot, int src_pos, int dst_pos) const {
    const size_t idx = ((static_cast<size_t>(slot) * 2u + static_cast<size_t>(src_pos)) * 2u +
                        static_cast<size_t>(dst_pos));
    return isl_base[isl] + idx * kMaxDmaChunk;
  }

  bool init(int r, int device_id, const char* session_id) {
    rank = r;
    dev = device_id;
    CK_CUDA(cudaSetDevice(dev));

    ctrl_name = std::string("/magi2_a2a_ctrl_") + session_id;
    isl_name[0] = std::string("/magi2_a2a_i0_") + session_id;
    isl_name[1] = std::string("/magi2_a2a_i1_") + session_id;

    if (rank == 0) {
      uint8_t* p = nullptr;
      ctrl_fd = shm_open_create(ctrl_name, sizeof(HostCtrl), &p);
      ctrl = reinterpret_cast<HostCtrl*>(p);
      std::memset(ctrl, 0, sizeof(HostCtrl));
      new (&ctrl->magic) std::atomic<uint32_t>(0);
      new (&ctrl->ready) std::atomic<uint32_t>(0);
      new (&ctrl->bar_count) std::atomic<uint32_t>(0);
      new (&ctrl->bar_sense) std::atomic<uint32_t>(0);
      ctrl->magic.store(kCtrlMagic, std::memory_order_release);
      ctrl->ready.store(1u, std::memory_order_release);
    } else {
      uint8_t* p = nullptr;
      ctrl_fd = shm_open_existing(ctrl_name, sizeof(HostCtrl), &p);
      ctrl = reinterpret_cast<HostCtrl*>(p);
      while (!(ctrl->magic.load(std::memory_order_acquire) == kCtrlMagic &&
               ctrl->ready.load(std::memory_order_acquire) == 1u)) {
        usleep(500);
      }
    }

    // Dynamic topology discovery: exchange device_id + NUMA node, then probe P2P pairs!
    ctrl->rank_dev[rank] = dev;
    ctrl->rank_numa[rank] = read_numa_node_for_dev(dev);
    ctrl->rank_peer[rank] = -1;
    host_barrier();

    int found_peer = -1;
    for (int other = 0; other < 4; ++other) {
      if (other == rank) continue;
      int c1 = 0, c2 = 0;
      cudaDeviceCanAccessPeer(&c1, dev, ctrl->rank_dev[other]);
      cudaDeviceCanAccessPeer(&c2, ctrl->rank_dev[other], dev);
      if (c1 && c2) {
        if (found_peer >= 0) {
          // More than 1 peer (full mesh) — still only pair deterministically, or bail
          found_peer = -2;
          break;
        }
        found_peer = other;
      }
    }
    ctrl->rank_peer[rank] = found_peer;
    host_barrier();

    // Verify exact 2x2 Dual-Island topology
    for (int i = 0; i < 4; ++i) {
      int p = ctrl->rank_peer[i];
      if (p < 0 || p >= 4 || ctrl->rank_peer[p] != i) {
        return false;
      }
    }
    // Assign island 0 = {0, peer(0)}, island 1 = remaining pair (ordered ascending)
    int r0a = 0, r0b = ctrl->rank_peer[0];
    if (r0a > r0b) std::swap(r0a, r0b);
    int r1a = -1, r1b = -1;
    for (int i = 0; i < 4; ++i) {
      if (i == r0a || i == r0b) continue;
      if (r1a < 0) r1a = i; else r1b = i;
    }
    if (r1a > r1b) std::swap(r1a, r1b);
    isl_members[0][0] = r0a; isl_members[0][1] = r0b;
    isl_members[1][0] = r1a; isl_members[1][1] = r1b;
    isl_numa[0] = ctrl->rank_numa[r0a];
    isl_numa[1] = ctrl->rank_numa[r1a];

    my_isl = (rank == r0a || rank == r0b) ? 0 : 1;
    my_pos = (rank == isl_members[my_isl][0]) ? 0 : 1;
    peer = ctrl->rank_peer[rank];
    other_isl = 1 - my_isl;
    rem0 = isl_members[other_isl][0];
    rem1 = isl_members[other_isl][1];

    // Enable P2P to NV12 peer
    cudaError_t pe = cudaDeviceEnablePeerAccess(ctrl->rank_dev[peer], 0);
    if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK_CUDA(pe);
    (void)cudaGetLastError();

    // 1. NV12 P2P HBM buffer + IPC exchange
    p2p_data_bytes = static_cast<size_t>(kP2pSlots) * kP2pChunk;
    const size_t p2p_total = round_up_4k(p2p_data_bytes + static_cast<size_t>(kP2pSlots) * sizeof(Flag64));
    CK_CUDA(cudaMalloc(&own_p2p, p2p_total));
    CK_CUDA(cudaMemset(own_p2p, 0, p2p_total));
    CK_CUDA(cudaDeviceSynchronize());
    cudaIpcMemHandle_t h{};
    CK_CUDA(cudaIpcGetMemHandle(&h, own_p2p));
    ctrl->ipc_handle[rank] = h;
    host_barrier();

    void* peer_ptr = nullptr;
    CK_CUDA(cudaIpcOpenMemHandle(&peer_ptr, ctrl->ipc_handle[peer], cudaIpcMemLazyEnablePeerAccess));
    peer_p2p = static_cast<uint8_t*>(peer_ptr);
    for (int s = 0; s < kP2pSlots; ++s) {
      p2p_my_flag[s] = reinterpret_cast<Flag64*>(own_p2p + p2p_data_bytes + s * sizeof(Flag64));
      p2p_peer_flag[s] = reinterpret_cast<Flag64*>(peer_p2p + p2p_data_bytes + s * sizeof(Flag64));
    }

    // 2. Two NUMA-local /dev/shm island buffers (leader of each island creates & first-touches on local NUMA)
    const size_t data_bytes = static_cast<size_t>(kDmaSlots) * 4u * kMaxDmaChunk;
    const size_t flag_off = round_up_4k(data_bytes);
    isl_size = round_up_4k(flag_off + static_cast<size_t>(kDmaSlots) * 2u * sizeof(Flag64));

    for (int isl = 0; isl < 2; ++isl) {
      if (rank == isl_members[isl][0]) {
        isl_fd[isl] = shm_open_create(isl_name[isl], isl_size, &isl_base[isl]);
        numa_prefer_node(isl_base[isl], isl_size, isl_numa[isl]);
        std::memset(isl_base[isl], 0, isl_size);
      }
    }
    host_barrier();
    for (int isl = 0; isl < 2; ++isl) {
      if (!isl_base[isl]) {
        isl_fd[isl] = shm_open_existing(isl_name[isl], isl_size, &isl_base[isl]);
      }
    }
    host_barrier();

    for (int k = 0; k < 4; ++k) {
      if (rank == k) {
        for (int isl = 0; isl < 2; ++isl) {
          CK_CUDA(cudaHostRegister(isl_base[isl], isl_size,
                                   cudaHostRegisterMapped | cudaHostRegisterPortable));
        }
      }
      host_barrier();
    }

    for (int s = 0; s < kDmaSlots; ++s) {
      for (int r_i = 0; r_i < 4; ++r_i) {
        const int isl = (r_i == isl_members[0][0] || r_i == isl_members[0][1]) ? 0 : 1;
        const int pos = (r_i == isl_members[isl][0]) ? 0 : 1;
        shm_flags[s][r_i] = reinterpret_cast<Flag64*>(
            isl_base[isl] + flag_off + static_cast<size_t>(s * 2 + pos) * sizeof(Flag64));
      }
    }

    CK_CUDA(cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking));
    CK_CUDA(cudaStreamCreateWithFlags(&s_nvlink, cudaStreamNonBlocking));
    CK_CUDA(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
    CK_CUDA(cudaEventCreateWithFlags(&ev_nvlink_done, cudaEventDisableTiming));
    for (int s = 0; s < kDmaSlots; ++s) {
      CK_CUDA(cudaEventCreateWithFlags(&ev_d2h[s], cudaEventDisableTiming));
      CK_CUDA(cudaEventCreateWithFlags(&ev_h2d[s], cudaEventDisableTiming));
    }
    host_barrier();
    ready_ok = true;
    return true;
  }

  void run(const uint8_t* send, uint8_t* recv, size_t q_bytes, cudaStream_t st) {
    // Auto-select optimal full-duplex chunk size (measured on CMP 170HX Dual-Island):
    //   Q >= 8 MiB -> 2 MiB (9.35-9.53 GB/s/GPU, 1.41-1.43x vs NCCL)
    //   Q <  8 MiB -> 1 MiB (1.19x vs NCCL)
    const size_t chunk_bytes = (q_bytes >= (8u << 20)) ? (2u << 20) : (1u << 20);

    CK_CUDA(cudaEventRecord(ev_start, st));
    CK_CUDA(cudaStreamWaitEvent(s_nvlink, ev_start, 0));

    // (1) Self quarter: local HBM D2D
    const uint8_t* send_self = send + static_cast<size_t>(rank) * q_bytes;
    uint8_t* recv_self = recv + static_cast<size_t>(rank) * q_bytes;
    if (send_self != recv_self) {
      CK_CUDA(cudaMemcpyAsync(recv_self, send_self, q_bytes, cudaMemcpyDeviceToDevice, st));
    }

    // (2) Intra-island NV12 P2P on dedicated s_nvlink stream (100% overlapped with PCIe DMA)
    const uint8_t* send_peer = send + static_cast<size_t>(peer) * q_bytes;
    uint8_t* recv_peer = recv + static_cast<size_t>(peer) * q_bytes;
    for (size_t off = 0; off < q_bytes; off += kP2pChunk) {
      const size_t len = (q_bytes - off < kP2pChunk) ? (q_bytes - off) : kP2pChunk;
      const uint64_t ps = ++p2p_seq;
      const int sp = static_cast<int>(ps % kP2pSlots);
      CK_CUDA(cudaMemcpyAsync(peer_p2p + static_cast<size_t>(sp) * kP2pChunk, send_peer + off, len,
                              cudaMemcpyDeviceToDevice, s_nvlink));
      k_p2p_barrier2<<<1, 32, 0, s_nvlink>>>(p2p_my_flag[sp], p2p_peer_flag[sp], ps * 2u - 1u);
      CK_CUDA(cudaMemcpyAsync(recv_peer + off, own_p2p + static_cast<size_t>(sp) * kP2pChunk, len,
                              cudaMemcpyDeviceToDevice, s_nvlink));
      k_p2p_barrier2<<<1, 32, 0, s_nvlink>>>(p2p_my_flag[sp], p2p_peer_flag[sp], ps * 2u);
    }
    CK_CUDA(cudaEventRecord(ev_nvlink_done, s_nvlink));

    // (3) Cross-island 2 quarters: 4-slot full-duplex Copy-Engine DMA (local NUMA write + remote NUMA read)
    const uint8_t* send_r0 = send + static_cast<size_t>(rem0) * q_bytes;
    const uint8_t* send_r1 = send + static_cast<size_t>(rem1) * q_bytes;
    uint8_t* recv_r0 = recv + static_cast<size_t>(rem0) * q_bytes;
    uint8_t* recv_r1 = recv + static_cast<size_t>(rem1) * q_bytes;

    int last_dp = -1;
    for (size_t off = 0; off < q_bytes; off += chunk_bytes) {
      const size_t len = (q_bytes - off < chunk_bytes) ? (q_bytes - off) : chunk_bytes;
      const uint64_t ds = ++dma_seq;
      const int dp = static_cast<int>(ds % kDmaSlots);
      const int next_dp = static_cast<int>((ds + 1u) % kDmaSlots);

      CK_CUDA(cudaMemcpyAsync(shm_buf(my_isl, dp, my_pos, 0), send_r0 + off, len,
                              cudaMemcpyDeviceToHost, st));
      CK_CUDA(cudaMemcpyAsync(shm_buf(my_isl, dp, my_pos, 1), send_r1 + off, len,
                              cudaMemcpyDeviceToHost, st));

      if (h2d_used[next_dp]) {
        CK_CUDA(cudaStreamWaitEvent(st, ev_h2d[next_dp], 0));
      }
      k_a2a_barrier4<<<1, 32, 0, st>>>(shm_flags[dp][rank], shm_flags[dp][0], shm_flags[dp][1],
                                       shm_flags[dp][2], shm_flags[dp][3], ds);
      CK_CUDA(cudaEventRecord(ev_d2h[dp], st));

      CK_CUDA(cudaStreamWaitEvent(s_h2d, ev_d2h[dp], 0));
      CK_CUDA(cudaMemcpyAsync(recv_r0 + off, shm_buf(other_isl, dp, 0, my_pos), len,
                              cudaMemcpyHostToDevice, s_h2d));
      CK_CUDA(cudaMemcpyAsync(recv_r1 + off, shm_buf(other_isl, dp, 1, my_pos), len,
                              cudaMemcpyHostToDevice, s_h2d));
      CK_CUDA(cudaEventRecord(ev_h2d[dp], s_h2d));
      h2d_used[dp] = true;
      last_dp = dp;
    }

    if (last_dp >= 0) {
      CK_CUDA(cudaStreamWaitEvent(st, ev_h2d[last_dp], 0));
    }
    CK_CUDA(cudaStreamWaitEvent(st, ev_nvlink_done, 0));
  }

  void destroy() {
    CK_CUDA(cudaSetDevice(dev));
    CK_CUDA(cudaDeviceSynchronize());
    if (ctrl) host_barrier();
    if (s_h2d) { cudaStreamDestroy(s_h2d); s_h2d = nullptr; }
    if (s_nvlink) { cudaStreamDestroy(s_nvlink); s_nvlink = nullptr; }
    if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
    if (ev_nvlink_done) { cudaEventDestroy(ev_nvlink_done); ev_nvlink_done = nullptr; }
    for (int s = 0; s < kDmaSlots; ++s) {
      if (ev_d2h[s]) { cudaEventDestroy(ev_d2h[s]); ev_d2h[s] = nullptr; }
      if (ev_h2d[s]) { cudaEventDestroy(ev_h2d[s]); ev_h2d[s] = nullptr; }
    }
    if (peer_p2p) { cudaIpcCloseMemHandle(peer_p2p); peer_p2p = nullptr; }
    if (own_p2p) { cudaFree(own_p2p); own_p2p = nullptr; }
    for (int isl = 0; isl < 2; ++isl) {
      if (isl_base[isl]) {
        cudaHostUnregister(isl_base[isl]);
        munmap(isl_base[isl], isl_size);
        isl_base[isl] = nullptr;
      }
      if (isl_fd[isl] >= 0) { close(isl_fd[isl]); isl_fd[isl] = -1; }
    }
    if (ctrl) { munmap(ctrl, sizeof(HostCtrl)); ctrl = nullptr; }
    if (ctrl_fd >= 0) { close(ctrl_fd); ctrl_fd = -1; }
    if (rank == 0) {
      if (!ctrl_name.empty()) shm_unlink(ctrl_name.c_str());
      if (!isl_name[0].empty()) shm_unlink(isl_name[0].c_str());
      if (!isl_name[1].empty()) shm_unlink(isl_name[1].c_str());
    }
  }
};

// =========================================================================
// 2. Zero-spill W4A8 indexed unpack (uint4 stores + __constant__ E4M3 LUT)
// =========================================================================

__global__ void __launch_bounds__(256, 2) k_sm80_unpack_w4a8_indexed(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SR,
    const float* __restrict__ SC,
    const float* __restrict__ CB,
    const int32_t* __restrict__ Ids,
    uint16_t* __restrict__ Out,
    int N, int K_half, int N_groups) {
  __shared__ float s_cb[16];
  if (threadIdx.x < 16) s_cb[threadIdx.x] = CB[threadIdx.x];
  __syncthreads();

  const int e_idx = blockIdx.y;
  const int64_t src_e = Ids[e_idx];
  const int packs_per_row = K_half >> 2;  // K / 8
  const int total_packs = N * packs_per_row;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total_packs) return;

  const int row = tid / packs_per_row;
  const int pk = tid - row * packs_per_row;
  const int64_t src_row = src_e * N + row;
  const int64_t dst_row = static_cast<int64_t>(e_idx) * N + row;

  const uint32_t b4 = reinterpret_cast<const uint32_t*>(Q + src_row * K_half)[pk];
  const int g_idx = pk >> 1;  // group_size=16 -> 2 packs of 8 elems per group
  const float sr = c_e4m3_lut[__ldg(SR + src_row * N_groups + g_idx)];
  const float sc = __ldg(SC + src_row);

  uint32_t out_w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t byte = (b4 >> (i * 8)) & 0xFFu;
    const float v0 = fminf(fmaxf(rintf(s_cb[byte & 15u] * sr), -127.0f), 127.0f) * sc;
    const float v1 = fminf(fmaxf(rintf(s_cb[byte >> 4] * sr), -127.0f), 127.0f) * sc;
    out_w[i] = pack_bf16x2_rn(v0, v1);
  }
  reinterpret_cast<uint4*>(Out + dst_row * (K_half * 2))[pk] =
      make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
}

// =========================================================================
// 3. Zero-SMEM Kronecker H4^4 Warp-Butterfly FWHT-256 (+ fused SwiGLU7)
// =========================================================================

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

__global__ void __launch_bounds__(256, 4) k_sm80_swiglu7_fwht256(
    const uint16_t* __restrict__ GU,
    uint16_t* __restrict__ Out,
    int M, int D) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int num_groups = D >> 8;
  const int total_warps = M * num_groups;
  if (warp_global >= total_warps) return;

  const int row = warp_global / num_groups;
  const int g = warp_global - row * num_groups;
  const int lane = threadIdx.x & 31;
  const int col0 = (g << 8) + (lane << 3);

  const uint16_t* row_ptr = GU + static_cast<int64_t>(row) * (D * 2) + col0;
  const uint4 vg = *reinterpret_cast<const uint4*>(row_ptr);
  const uint4 vu = *reinterpret_cast<const uint4*>(row_ptr + D);
  const uint32_t gw[4] = {vg.x, vg.y, vg.z, vg.w};
  const uint32_t uw[4] = {vu.x, vu.y, vu.z, vu.w};

  float x[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g0 = fminf(__uint_as_float(gw[j] << 16), 7.0f);
    const float g1 = fminf(__uint_as_float(gw[j] & 0xFFFF0000u), 7.0f);
    const float u0 = fminf(fmaxf(__uint_as_float(uw[j] << 16), -7.0f), 7.0f);
    const float u1 = fminf(fmaxf(__uint_as_float(uw[j] & 0xFFFF0000u), -7.0f), 7.0f);
    const uint32_t hb = pack_bf16x2_rn((g0 / (1.0f + __expf(-1.702f * g0))) * (u0 + 1.0f),
                                       (g1 / (1.0f + __expf(-1.702f * g1))) * (u1 + 1.0f));
    x[2 * j + 0] = __uint_as_float(hb << 16);
    x[2 * j + 1] = __uint_as_float(hb & 0xFFFF0000u);
  }

  fwht256_warp_inplace(x, lane);

  uint32_t ow[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ow[j] = pack_bf16x2_rn(x[2 * j + 0], x[2 * j + 1]);
  *reinterpret_cast<uint4*>(Out + static_cast<int64_t>(row) * D + col0) =
      make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

__global__ void __launch_bounds__(256, 4) k_sm80_fwht256_strided(
    const uint16_t* __restrict__ In,
    uint16_t* __restrict__ Out,
    int M, int D, int64_t in_row_stride) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int num_groups = D >> 8;
  const int total_warps = M * num_groups;
  if (warp_global >= total_warps) return;

  const int row = warp_global / num_groups;
  const int g = warp_global - row * num_groups;
  const int lane = threadIdx.x & 31;
  const int col0 = (g << 8) + (lane << 3);

  const uint4 v = *reinterpret_cast<const uint4*>(In + static_cast<int64_t>(row) * in_row_stride + col0);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  float x[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[2 * j + 0] = __uint_as_float(w[j] << 16);
    x[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }

  fwht256_warp_inplace(x, lane);

  uint32_t ow[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ow[j] = pack_bf16x2_rn(x[2 * j + 0], x[2 * j + 1]);
  *reinterpret_cast<uint4*>(Out + static_cast<int64_t>(row) * D + col0) =
      make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// =========================================================================
// 4. Persistent 4-Stream cuBLAS Pool (LPT-balanced MoE GEMM + 3-part Router)
// =========================================================================

struct MoeCublasPool {
  static constexpr int kStreams = 4;
  static constexpr size_t kWsPerStream = 4u << 20;  // 4 MiB/stream = 16 MiB total
  int dev = 0;
  cudaStream_t st[kStreams]{};
  cublasHandle_t handle[kStreams]{};
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_done[kStreams]{};
  uint8_t* workspace = nullptr;

  void init(int device_id) {
    dev = device_id;
    CK_CUDA(cudaSetDevice(dev));
    CK_CUDA(cudaMalloc(&workspace, kStreams * kWsPerStream));
    CK_CUDA(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
    for (int s = 0; s < kStreams; ++s) {
      CK_CUDA(cudaStreamCreateWithFlags(&st[s], cudaStreamNonBlocking));
      CK_CUDA(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));
      CK_CUBLAS(cublasCreate(&handle[s]));
      CK_CUBLAS(cublasSetStream(handle[s], st[s]));
      CK_CUBLAS(cublasSetWorkspace(handle[s], workspace + static_cast<size_t>(s) * kWsPerStream,
                                   kWsPerStream));
    }
  }

  void run_grouped(const uint16_t* X, const uint16_t* W, uint16_t* Y,
                   const int32_t* h_counts, int num_experts, int N, int K,
                   cudaStream_t main_stream) {
    if (num_experts <= 0) return;
    // Compute exact row offsets, then LPT-sort active experts descending by m_e so largest experts
    // launch first and all 4 streams finish simultaneously (eliminates tail straggler!).
    struct Job { int e; int m; int64_t off; };
    Job jobs[256];
    int njobs = 0;
    int64_t row_off = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int m_e = h_counts[e];
      if (m_e > 0) {
        jobs[njobs++] = {e, m_e, row_off};
        row_off += m_e;
      }
    }
    if (njobs == 0) return;
    std::sort(jobs, jobs + njobs, [](const Job& a, const Job& b) { return a.m > b.m; });

    int64_t stream_load[kStreams] = {0, 0, 0, 0};
    bool stream_used[kStreams] = {false, false, false, false};

    CK_CUDA(cudaEventRecord(ev_start, main_stream));
    for (int s = 0; s < kStreams; ++s) {
      CK_CUDA(cudaStreamWaitEvent(st[s], ev_start, 0));
    }

    const float alpha = 1.0f, beta = 0.0f;
    for (int j = 0; j < njobs; ++j) {
      const int e = jobs[j].e;
      const int m_e = jobs[j].m;
      const int64_t off = jobs[j].off;
      int best_s = 0;
      for (int s = 1; s < kStreams; ++s) {
        if (stream_load[s] < stream_load[best_s]) best_s = s;
      }
      stream_load[best_s] += m_e;
      stream_used[best_s] = true;
      const uint16_t* w_e = W + static_cast<int64_t>(e) * N * K;
      const uint16_t* x_e = X + off * K;
      uint16_t* y_e = Y + off * N;
      CK_CUBLAS(cublasGemmEx(handle[best_s], CUBLAS_OP_T, CUBLAS_OP_N,
                             N, m_e, K, &alpha,
                             w_e, CUDA_R_16BF, K,
                             x_e, CUDA_R_16BF, K, &beta,
                             y_e, CUDA_R_16BF, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    for (int s = 0; s < kStreams; ++s) {
      if (stream_used[s]) {
        CK_CUDA(cudaEventRecord(ev_done[s], st[s]));
        CK_CUDA(cudaStreamWaitEvent(main_stream, ev_done[s], 0));
      }
    }
  }

  void destroy() {
    CK_CUDA(cudaSetDevice(dev));
    for (int s = 0; s < kStreams; ++s) {
      if (handle[s]) { cublasDestroy(handle[s]); handle[s] = nullptr; }
      if (ev_done[s]) { cudaEventDestroy(ev_done[s]); ev_done[s] = nullptr; }
      if (st[s]) { cudaStreamDestroy(st[s]); st[s] = nullptr; }
    }
    if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
    if (workspace) { cudaFree(workspace); workspace = nullptr; }
  }
};

// =========================================================================
// 5. Zero-alloc MoE Gather & Weighted Scatter-Add (uint4 vectorized)
// =========================================================================

__global__ void __launch_bounds__(256, 4) k_sm80_gather_rows_u4(
    const uint16_t* __restrict__ Src,
    const int64_t* __restrict__ Idx,
    uint16_t* __restrict__ Dst,
    int M, int D) {
  const int packs = D >> 3;
  // Each block of 256 threads processes (256 / packs) rows when D==512 (packs==64 -> 4 rows/block),
  // or 1 row per block for general D!
  if (packs == 64) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= M) return;
    const int pk = threadIdx.x & 63;
    const int64_t src_row = __ldg(Idx + row);
    reinterpret_cast<uint4*>(Dst + static_cast<int64_t>(row) * 512)[pk] =
        reinterpret_cast<const uint4*>(Src + src_row * 512)[pk];
    return;
  }
  const int row = blockIdx.x;
  if (row >= M) return;
  const int64_t src_row = __ldg(Idx + row);
  const uint4* s = reinterpret_cast<const uint4*>(Src + src_row * D);
  uint4* d = reinterpret_cast<uint4*>(Dst + static_cast<int64_t>(row) * D);
  for (int pk = threadIdx.x; pk < packs; pk += 256) d[pk] = s[pk];
}

// 100% coalesced warp-contiguous FP32 atomicAdd: 1 block of 256 threads processes 1 row (for D=512:
// threads 0..255 hit contiguous cols 0..255 then 256..511 -> full 128-byte coalesced L2 atomic bursts!)
__global__ void __launch_bounds__(256, 4) k_sm80_weighted_scatter_add_u4(
    const uint16_t* __restrict__ Src,
    const int64_t* __restrict__ Toks,
    const float* __restrict__ Wts,
    float* __restrict__ Dst,
    int M, int D, int64_t dst_row_stride) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int64_t tok = __ldg(Toks + row);
  const float wt = __ldg(Wts + row);
  const uint16_t* sptr = Src + static_cast<int64_t>(row) * D;
  float* dptr = Dst + tok * dst_row_stride;
  for (int c = threadIdx.x; c < D; c += 256) {
    const float v = __uint_as_float(static_cast<uint32_t>(sptr[c]) << 16) * wt;
    atomicAdd(dptr + c, v);
  }
}

// =========================================================================
// 6. Zero-spill 1-pass mHC RMSNorm + 2-part BF16-TC proj (K -> 24) + bias
// =========================================================================

__global__ void __launch_bounds__(256, 2) k_sm80_mhc_rmsnorm_proj(
    const uint16_t* __restrict__ S,     // [T, K] bf16
    const uint16_t* __restrict__ W_hi,  // [24, K] bf16
    const uint16_t* __restrict__ W_lo,  // [24, K] bf16
    const float* __restrict__ Bias,     // [24] fp32
    float* __restrict__ H_out,          // [T, 24] fp32
    int T, int K) {
  constexpr int BM = 32;
  constexpr int BK = 64;
  constexpr int SA_LD = 72;
  constexpr int SW_LD = 72;

  union SmemUnion {
    struct {
      uint16_t sA[2][BM * SA_LD];
      uint16_t sWhi[2][24 * SW_LD];
      uint16_t sWlo[2][24 * SW_LD];
    } pipe;
    float sRed[8][BM][24];  // 24.6 KiB, aliases pipe after main K loop!
  };
  __shared__ __align__(16) SmemUnion sm;
  __shared__ float sSsq[BM];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_k = warp & 3;
  const int m0 = blockIdx.x * BM;
  const int num_k = K / BK;

  auto issue_k = [&](int kb, int st) {
    const int k0 = kb * BK;
    {
      const int r = tid >> 3;
      const int c = (tid & 7) * 8;
      const bool ok = (m0 + r) < T;
      cp_async16(sm.pipe.sA[st] + r * SA_LD + c,
                 ok ? (S + static_cast<int64_t>(m0 + r) * K + k0 + c) : S, ok);
    }
    if (tid < 192) {
      const int r = tid >> 3;
      const int c = (tid & 7) * 8;
      cp_async16(sm.pipe.sWhi[st] + r * SW_LD + c, W_hi + static_cast<int64_t>(r) * K + k0 + c, true);
      cp_async16(sm.pipe.sWlo[st] + r * SW_LD + c, W_lo + static_cast<int64_t>(r) * K + k0 + c, true);
    }
  };

  issue_k(0, 0);
  cp_commit();

  float acc[3][4];
#pragma unroll
  for (int nt = 0; nt < 3; ++nt)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;

  const int sq_r = tid >> 3;
  const int sq_c = (tid & 7) * 8;
  float my_ssq = 0.0f;

  for (int kb = 0; kb < num_k; ++kb) {
    const int st = kb & 1;
    cp_wait<0>();
    __syncthreads();
    if (kb + 1 < num_k) {
      issue_k(kb + 1, st ^ 1);
      cp_commit();
    }
    {
      const uint4 v = *reinterpret_cast<const uint4*>(sm.pipe.sA[st] + sq_r * SA_LD + sq_c);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x0 = __uint_as_float(w[j] << 16);
        const float x1 = __uint_as_float(w[j] & 0xFFFF0000u);
        my_ssq = fmaf(x0, x0, my_ssq);
        my_ssq = fmaf(x1, x1, my_ssq);
      }
    }
    uint32_t af[4];
    ldsm_x4(af, sm.pipe.sA[st] + (warp_m * 16 + (lane & 15)) * SA_LD + warp_k * 16 + (lane >> 4) * 8);
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      const int br = nt * 8 + (lane & 7);
      const int bc = warp_k * 16 + ((lane >> 3) & 1) * 8;
      uint32_t b_hi0, b_hi1, b_lo0, b_lo1;
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(b_hi0), "=r"(b_hi1)
                   : "r"(smem_u32(sm.pipe.sWhi[st] + br * SW_LD + bc))
                   : "memory");
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(b_lo0), "=r"(b_lo1)
                   : "r"(smem_u32(sm.pipe.sWlo[st] + br * SW_LD + bc))
                   : "memory");
      mma_bf16(acc[nt], af, b_hi0, b_hi1);
      mma_bf16(acc[nt], af, b_lo0, b_lo1);
    }
  }
  __syncthreads();  // ensure all threads done reading sm.pipe before writing sm.sRed!

  my_ssq += __shfl_xor_sync(0xffffffffu, my_ssq, 4);
  my_ssq += __shfl_xor_sync(0xffffffffu, my_ssq, 2);
  my_ssq += __shfl_xor_sync(0xffffffffu, my_ssq, 1);
  if ((tid & 7) == 0) sSsq[sq_r] = rsqrtf(my_ssq / static_cast<float>(K) + 1e-6f);

  const int g_l = lane >> 2;
  const int t_l = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 3; ++nt) {
    sm.sRed[warp][warp_m * 16 + g_l][nt * 8 + 2 * t_l] = acc[nt][0];
    sm.sRed[warp][warp_m * 16 + g_l][nt * 8 + 2 * t_l + 1] = acc[nt][1];
    sm.sRed[warp][warp_m * 16 + g_l + 8][nt * 8 + 2 * t_l] = acc[nt][2];
    sm.sRed[warp][warp_m * 16 + g_l + 8][nt * 8 + 2 * t_l + 1] = acc[nt][3];
  }
  __syncthreads();

  for (int idx = tid; idx < BM * 24; idx += 256) {
    const int r = idx / 24;
    const int o = idx - r * 24;
    if (m0 + r < T) {
      const int wb = (r < 16) ? 0 : 4;
      const float dot = sm.sRed[wb + 0][r][o] + sm.sRed[wb + 1][r][o] +
                        sm.sRed[wb + 2][r][o] + sm.sRed[wb + 3][r][o];
      H_out[static_cast<int64_t>(m0 + r) * 24 + o] = dot * sSsq[r] + Bias[o];
    }
  }
}

// =========================================================================
// 7. Attention & Modality RMSNorm Zero-Spill Kernels
// =========================================================================

// (7a) 1-pass modality-aware RMSNorm for D == 6144 (register-cached, 0 spill, 1 read + 1 write!)
__global__ void __launch_bounds__(256, 4) k_sm80_rms_norm_6144_mod(
    const uint16_t* __restrict__ X,
    const float* __restrict__ W,   // [num_mod, 6144] fp32
    uint16_t* __restrict__ Out,
    int T, int s0, int s1, int num_mod, float eps) {
  constexpr int D = 6144;
  const int row = blockIdx.x;
  if (row >= T) return;
  const int tid = threadIdx.x;
  const int mod = (num_mod <= 1) ? 0 : ((row < s0) ? 0 : ((row < s0 + s1) ? 1 : 2));

  const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * D);
  uint4 vx[3];
  float ssq = 0.0f;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int pk = tid + i * 256;
    vx[i] = x_row[pk];
    const uint32_t w[4] = {vx[i].x, vx[i].y, vx[i].z, vx[i].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = __uint_as_float(w[j] << 16);
      const float b = __uint_as_float(w[j] & 0xFFFF0000u);
      ssq = fmaf(a, a, ssq);
      ssq = fmaf(b, b, ssq);
    }
  }
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 16);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 8);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 4);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);

  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ssq;
  __syncthreads();
  float tot = 0.0f;
  if (tid < 8) tot = s_w[tid];
  tot += __shfl_xor_sync(0xffffffffu, tot, 4);
  tot += __shfl_xor_sync(0xffffffffu, tot, 2);
  tot += __shfl_xor_sync(0xffffffffu, tot, 1);
  if (tid == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float rstd = s_w[0];

  const float* w_mod = W + static_cast<int64_t>(mod) * D;
  uint4* o_row = reinterpret_cast<uint4*>(Out + static_cast<int64_t>(row) * D);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int pk = tid + i * 256;
    const int col = pk << 3;
    const float4 wf0 = __ldg(reinterpret_cast<const float4*>(w_mod + col));
    const float4 wf1 = __ldg(reinterpret_cast<const float4*>(w_mod + col + 4));
    const uint32_t w[4] = {vx[i].x, vx[i].y, vx[i].z, vx[i].w};
    const uint32_t o0 = pack_bf16x2_rn(__uint_as_float(w[0] << 16) * rstd * wf0.x,
                                       __uint_as_float(w[0] & 0xFFFF0000u) * rstd * wf0.y);
    const uint32_t o1 = pack_bf16x2_rn(__uint_as_float(w[1] << 16) * rstd * wf0.z,
                                       __uint_as_float(w[1] & 0xFFFF0000u) * rstd * wf0.w);
    const uint32_t o2 = pack_bf16x2_rn(__uint_as_float(w[2] << 16) * rstd * wf1.x,
                                       __uint_as_float(w[2] & 0xFFFF0000u) * rstd * wf1.y);
    const uint32_t o3 = pack_bf16x2_rn(__uint_as_float(w[3] << 16) * rstd * wf1.z,
                                       __uint_as_float(w[3] & 0xFFFF0000u) * rstd * wf1.w);
    o_row[pk] = make_uint4(o0, o1, o2, o3);
  }
}

// (7b) Generic 1-block-per-row modality RMSNorm (handles any D % 8 == 0, bf16 -> bf16)
__global__ void __launch_bounds__(256, 4) k_sm80_rms_norm_generic_mod(
    const uint16_t* __restrict__ X,
    const float* __restrict__ W,
    uint16_t* __restrict__ Out,
    int T, int D, int s0, int s1, int num_mod, float eps) {
  const int row = blockIdx.x;
  if (row >= T) return;
  const int tid = threadIdx.x;
  const int mod = (num_mod <= 1) ? 0 : ((row < s0) ? 0 : ((row < s0 + s1) ? 1 : 2));
  const int packs = D >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * D);

  float ssq = 0.0f;
  for (int pk = tid; pk < packs; pk += 256) {
    const uint4 v = x_row[pk];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = __uint_as_float(w[j] << 16);
      const float b = __uint_as_float(w[j] & 0xFFFF0000u);
      ssq = fmaf(a, a, ssq);
      ssq = fmaf(b, b, ssq);
    }
  }
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 16);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 8);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 4);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);

  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ssq;
  __syncthreads();
  float tot = (tid < 8) ? s_w[tid] : 0.0f;
  tot += __shfl_xor_sync(0xffffffffu, tot, 4);
  tot += __shfl_xor_sync(0xffffffffu, tot, 2);
  tot += __shfl_xor_sync(0xffffffffu, tot, 1);
  if (tid == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float rstd = s_w[0];

  const float* w_mod = W + static_cast<int64_t>(mod) * D;
  uint4* o_row = reinterpret_cast<uint4*>(Out + static_cast<int64_t>(row) * D);
  for (int pk = tid; pk < packs; pk += 256) {
    const uint4 v = x_row[pk];
    const int col = pk << 3;
    const float4 wf0 = __ldg(reinterpret_cast<const float4*>(w_mod + col));
    const float4 wf1 = __ldg(reinterpret_cast<const float4*>(w_mod + col + 4));
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    const uint32_t o0 = pack_bf16x2_rn(__uint_as_float(w[0] << 16) * rstd * wf0.x,
                                       __uint_as_float(w[0] & 0xFFFF0000u) * rstd * wf0.y);
    const uint32_t o1 = pack_bf16x2_rn(__uint_as_float(w[1] << 16) * rstd * wf0.z,
                                       __uint_as_float(w[1] & 0xFFFF0000u) * rstd * wf0.w);
    const uint32_t o2 = pack_bf16x2_rn(__uint_as_float(w[2] << 16) * rstd * wf1.x,
                                       __uint_as_float(w[2] & 0xFFFF0000u) * rstd * wf1.y);
    const uint32_t o3 = pack_bf16x2_rn(__uint_as_float(w[3] << 16) * rstd * wf1.z,
                                       __uint_as_float(w[3] & 0xFFFF0000u) * rstd * wf1.w);
    o_row[pk] = make_uint4(o0, o1, o2, o3);
  }
}

// (7c) Fused Q/K Modality RMSNorm + inv_perm + RoPE (D == 128, 1 warp per (out_row, head)!)
// Computes: out[out_row, h] = apply_rope(rms_norm(X[inv_perm[out_row], h], W[mod_of(inv_perm[out_row])]), rope[out_row])
// Also supports fused writing directly into s2h layout if pack_s2h_out != nullptr!
__global__ void __launch_bounds__(256, 4) k_sm80_qk_norm_invperm_rope_d128(
    const uint16_t* __restrict__ X,       // [rows, H, 128] bf16 (modality order)
    const float* __restrict__ W,          // [num_mod, 128] fp32
    const int64_t* __restrict__ InvPerm,  // [rows] int64
    const float* __restrict__ Rope,       // [rows, rope_dim] fp32 ([sin | cos])
    uint16_t* __restrict__ Out,           // [rows, H, 128] bf16 (sequence order)
    int rows, int H, int rope_dim, int s0, int s1, int num_mod, float eps) {
  __shared__ float s_v[8][128];  // 4 KiB total!
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_global = blockIdx.x * 8 + warp_in_blk;
  const int total_warps = rows * H;
  if (warp_global >= total_warps) return;

  const int out_row = warp_global / H;
  const int h = warp_global - out_row * H;
  const int64_t src_row = __ldg(InvPerm + out_row);
  const int mod = (num_mod <= 1) ? 0 : ((src_row < s0) ? 0 : ((src_row < s0 + s1) ? 1 : 2));

  // Coalesced load: 32 lanes x 4 bf16 = 128 bf16 (uint2 per lane!)
  const uint2 v = reinterpret_cast<const uint2*>(X + (src_row * H + h) * 128)[lane];
  const float f0 = __uint_as_float(v.x << 16);
  const float f1 = __uint_as_float(v.x & 0xFFFF0000u);
  const float f2 = __uint_as_float(v.y << 16);
  const float f3 = __uint_as_float(v.y & 0xFFFF0000u);

  float ssq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3)));
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 16);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 8);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 4);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
  const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);

  const float4 wf = __ldg(reinterpret_cast<const float4*>(W + static_cast<int64_t>(mod) * 128 + lane * 4));
  float* sv = s_v[warp_in_blk];
  sv[lane * 4 + 0] = f0 * rstd * wf.x;
  sv[lane * 4 + 1] = f1 * rstd * wf.y;
  sv[lane * 4 + 2] = f2 * rstd * wf.z;
  sv[lane * 4 + 3] = f3 * rstd * wf.w;
  __syncwarp();

  const int half = rope_dim >> 1;
  const float* rptr = Rope + static_cast<int64_t>(out_row) * rope_dim;
  for (int i = lane; i < half; i += 32) {
    const float sn = __ldg(rptr + i);
    const float cs = __ldg(rptr + half + i);
    const float x1 = sv[i];
    const float x2 = sv[i + half];
    sv[i] = x1 * cs - x2 * sn;
    sv[i + half] = x2 * cs + x1 * sn;
  }
  __syncwarp();

  // Coalesced store: 32 lanes x uint2 (4 bf16)
  const uint32_t o0 = pack_bf16x2_rn(sv[lane * 4 + 0], sv[lane * 4 + 1]);
  const uint32_t o1 = pack_bf16x2_rn(sv[lane * 4 + 2], sv[lane * 4 + 3]);
  reinterpret_cast<uint2*>(Out + (static_cast<int64_t>(out_row) * H + h) * 128)[lane] = make_uint2(o0, o1);
}

// (7d) Fused Pack QKV for 4-GPU seq_to_head:
//   Q [s, 4*hq, D], K [s, 4*hkv, D], V_mod [s, 4*hkv, D] (in modality order!) + inv_perm [s]
//   -> Send [4, s, hq + 2*hkv, D] contiguous for 1 single DualIslandA2A call!
__global__ void __launch_bounds__(256, 4) k_sm80_pack_qkv_s2h(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V_mod,
    const int64_t* __restrict__ InvPerm,
    uint16_t* __restrict__ Send,
    int s, int hq, int hkv, int D) {
  const int h_tot = hq + 2 * hkv;
  const int packs = D >> 3;  // D/8 bf16 per uint4
  const int64_t total = static_cast<int64_t>(4) * s * h_tot * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int lh = static_cast<int>(rem % h_tot); rem /= h_tot;
  const int row = static_cast<int>(rem % s);
  const int r = static_cast<int>(rem / s);

  uint4 val;
  if (lh < hq) {
    const int64_t off = (static_cast<int64_t>(row) * (4 * hq) + r * hq + lh) * D;
    val = reinterpret_cast<const uint4*>(Q + off)[pk];
  } else if (lh < hq + hkv) {
    const int kh = lh - hq;
    const int64_t off = (static_cast<int64_t>(row) * (4 * hkv) + r * hkv + kh) * D;
    val = reinterpret_cast<const uint4*>(K + off)[pk];
  } else {
    const int vh = lh - hq - hkv;
    const int64_t src_row = __ldg(InvPerm + row);
    const int64_t off = (src_row * (4 * hkv) + r * hkv + vh) * D;
    val = reinterpret_cast<const uint4*>(V_mod + off)[pk];
  }
  reinterpret_cast<uint4*>(Send)[tid] = val;
}

// (7e) Fused Unpack QKV directly into HND layout for Flash H8 (eliminates all transpose copies!)
//   Recv [S, hq + 2*hkv, D] -> Q_hnd [hq, valid, D], K_hnd [hkv, valid, D], V_hnd [hkv, valid, D]
__global__ void __launch_bounds__(256, 4) k_sm80_unpack_qkv_hnd(
    const uint16_t* __restrict__ Recv,
    uint16_t* __restrict__ Q_hnd,
    uint16_t* __restrict__ K_hnd,
    uint16_t* __restrict__ V_hnd,
    int valid, int hq, int hkv, int D) {
  const int h_tot = hq + 2 * hkv;
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(valid) * h_tot * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int lh = static_cast<int>(rem % h_tot);
  const int row = static_cast<int>(rem / h_tot);

  const uint4 val = reinterpret_cast<const uint4*>(Recv)[tid];
  if (lh < hq) {
    const int64_t dst = (static_cast<int64_t>(lh) * valid + row) * packs + pk;
    reinterpret_cast<uint4*>(Q_hnd)[dst] = val;
  } else if (lh < hq + hkv) {
    const int kh = lh - hq;
    const int64_t dst = (static_cast<int64_t>(kh) * valid + row) * packs + pk;
    reinterpret_cast<uint4*>(K_hnd)[dst] = val;
  } else {
    const int vh = lh - hq - hkv;
    const int64_t dst = (static_cast<int64_t>(vh) * valid + row) * packs + pk;
    reinterpret_cast<uint4*>(V_hnd)[dst] = val;
  }
}

// (7f) Fused Unpack QKV into SHD layout (for Sol Sparse / Default):
//   Recv [S, hq + 2*hkv, D] -> Q [S, hq, D], K [S, hkv, D], V [S, hkv, D]
__global__ void __launch_bounds__(256, 4) k_sm80_unpack_qkv_shd(
    const uint16_t* __restrict__ Recv,
    uint16_t* __restrict__ Q_shd,
    uint16_t* __restrict__ K_shd,
    uint16_t* __restrict__ V_shd,
    int S, int hq, int hkv, int D) {
  const int h_tot = hq + 2 * hkv;
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(S) * h_tot * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int lh = static_cast<int>(rem % h_tot);
  const int row = static_cast<int>(rem / h_tot);

  const uint4 val = reinterpret_cast<const uint4*>(Recv)[tid];
  if (lh < hq) {
    const int64_t dst = (static_cast<int64_t>(row) * hq + lh) * packs + pk;
    reinterpret_cast<uint4*>(Q_shd)[dst] = val;
  } else if (lh < hq + hkv) {
    const int kh = lh - hq;
    const int64_t dst = (static_cast<int64_t>(row) * hkv + kh) * packs + pk;
    reinterpret_cast<uint4*>(K_shd)[dst] = val;
  } else {
    const int vh = lh - hq - hkv;
    const int64_t dst = (static_cast<int64_t>(row) * hkv + vh) * packs + pk;
    reinterpret_cast<uint4*>(V_shd)[dst] = val;
  }
}

// (7g) Fused Flash H8 sink rescale + HND->SHD transpose (ZERO FP32 intermediate allocation!)
//   Y_hnd [h_cnt, valid, D] bf16, LSE [h_cnt, valid] fp32, Sinks [h_cnt] fp32
//   -> Out_shd [S, H_tot, D] bf16 at heads [lo .. lo + h_cnt)
__global__ void __launch_bounds__(256, 4) k_sm80_flash_sink_rescale(
    const uint16_t* __restrict__ Y_hnd,
    const float* __restrict__ LSE,
    const float* __restrict__ Sinks,
    uint16_t* __restrict__ Out_shd,
    int valid, int h_cnt, int lo, int H_tot, int D) {
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(h_cnt) * valid * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int row = static_cast<int>(rem % valid);
  const int h = static_cast<int>(rem / valid);

  const float lse = __ldg(LSE + static_cast<int64_t>(h) * valid + row);
  const float sink = __ldg(Sinks + h);
  const float scale = 1.0f / (1.0f + __expf(-(lse - sink)));

  const uint4 v = reinterpret_cast<const uint4*>(Y_hnd)[tid];
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t ow[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ow[j] = pack_bf16x2_rn(__uint_as_float(w[j] << 16) * scale,
                           __uint_as_float(w[j] & 0xFFFF0000u) * scale);
  }
  const int64_t dst = (static_cast<int64_t>(row) * H_tot + (lo + h)) * packs + pk;
  reinterpret_cast<uint4*>(Out_shd)[dst] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// (7h) Fused head_to_seq transpose + perm + sigmoid gate!
//   Recv [ws, s, h_loc, D] bf16, Perm [s] int64, Gate [s, ws*h_loc] fp32
//   -> Out [s, ws*h_loc, D] bf16: out[r, h, d] = recv[h / h_loc, perm[r], h % h_loc, d] * sigmoid(g[r, h])
__global__ void __launch_bounds__(256, 4) k_sm80_h2s_perm_sigmoid_gate(
    const uint16_t* __restrict__ Recv,
    const int64_t* __restrict__ Perm,
    const float* __restrict__ Gate,
    uint16_t* __restrict__ Out,
    int s, int ws, int h_loc, int D) {
  const int H = ws * h_loc;
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(s) * H * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int h = static_cast<int>(rem % H);
  const int r = static_cast<int>(rem / H);

  const int rk = h / h_loc;
  const int lh = h - rk * h_loc;
  const int64_t src_row = __ldg(Perm + r);
  const float g_val = __ldg(Gate + static_cast<int64_t>(r) * H + h);
  const float sc = 1.0f / (1.0f + __expf(-g_val));

  const int64_t src = ((static_cast<int64_t>(rk) * s + src_row) * h_loc + lh) * packs + pk;
  const uint4 v = reinterpret_cast<const uint4*>(Recv)[src];
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t ow[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ow[j] = pack_bf16x2_rn(__uint_as_float(w[j] << 16) * sc,
                           __uint_as_float(w[j] & 0xFFFF0000u) * sc);
  }
  reinterpret_cast<uint4*>(Out)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// =========================================================================
// 8. Exact FP32 MoE Router: 1-warp zero-spill top-8 epilogue (E == 128)
// =========================================================================

// Input: Logits [lH, S, 256] fp32, Bias [lH, 256] fp32, route_scale fp32
// Output: Probs [lH, S, 8] fp32, Ids [lH, S, 8] int64
// 1 warp (32 lanes) per (h, s): each lane owns 8 experts (e = lane + 32*j for j=0..7).
__global__ void __launch_bounds__(256, 4) k_sm80_moe_route_topk8_e256(
    const float* __restrict__ Logits,
    const float* __restrict__ Bias,
    float* __restrict__ Probs,
    int64_t* __restrict__ Ids,
    int lH, int S, float route_scale) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int total_warps = lH * S;
  if (warp_global >= total_warps) return;

  const int h = warp_global / S;
  const int lane = threadIdx.x & 31;
  const float* lptr = Logits + static_cast<int64_t>(warp_global) * 256;
  const float* bptr = Bias + static_cast<int64_t>(h) * 256;

  float sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7;
  float bi0, bi1, bi2, bi3, bi4, bi5, bi6, bi7;
  auto load_one = [&](int j, float& sc_o, float& bi_o) {
    const int e = lane + j * 32;
    const float s = 1.0f / (1.0f + expf(-lptr[e]));
    sc_o = s;
    bi_o = s + __ldg(bptr + e);
  };
  load_one(0, sc0, bi0); load_one(1, sc1, bi1); load_one(2, sc2, bi2); load_one(3, sc3, bi3);
  load_one(4, sc4, bi4); load_one(5, sc5, bi5); load_one(6, sc6, bi6); load_one(7, sc7, bi7);

  int b_id0 = 0, b_id1 = 0, b_id2 = 0, b_id3 = 0, b_id4 = 0, b_id5 = 0, b_id6 = 0, b_id7 = 0;
  float b_sc0 = 0.f, b_sc1 = 0.f, b_sc2 = 0.f, b_sc3 = 0.f, b_sc4 = 0.f, b_sc5 = 0.f, b_sc6 = 0.f, b_sc7 = 0.f;
  float score_sum = 0.0f;

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float my_v = bi0; int my_j = 0;
    if (bi1 > my_v) { my_v = bi1; my_j = 1; }
    if (bi2 > my_v) { my_v = bi2; my_j = 2; }
    if (bi3 > my_v) { my_v = bi3; my_j = 3; }
    if (bi4 > my_v) { my_v = bi4; my_j = 4; }
    if (bi5 > my_v) { my_v = bi5; my_j = 5; }
    if (bi6 > my_v) { my_v = bi6; my_j = 6; }
    if (bi7 > my_v) { my_v = bi7; my_j = 7; }
    int w_e = lane + my_j * 32;
    float w_v = my_v;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oe = __shfl_xor_sync(0xffffffffu, w_e, off);
      if (ov > w_v || (ov == w_v && oe < w_e)) {
        w_v = ov;
        w_e = oe;
      }
    }
    const int win_lane = w_e & 31;
    const int win_j = w_e >> 5;
    float win_sc = 0.0f;
    if (lane == win_lane) {
      if (win_j == 0) { win_sc = sc0; bi0 = -1e38f; }
      else if (win_j == 1) { win_sc = sc1; bi1 = -1e38f; }
      else if (win_j == 2) { win_sc = sc2; bi2 = -1e38f; }
      else if (win_j == 3) { win_sc = sc3; bi3 = -1e38f; }
      else if (win_j == 4) { win_sc = sc4; bi4 = -1e38f; }
      else if (win_j == 5) { win_sc = sc5; bi5 = -1e38f; }
      else if (win_j == 6) { win_sc = sc6; bi6 = -1e38f; }
      else { win_sc = sc7; bi7 = -1e38f; }
    }
    win_sc = __shfl_sync(0xffffffffu, win_sc, win_lane);
    if (k == 0) { b_id0 = w_e; b_sc0 = win_sc; }
    else if (k == 1) { b_id1 = w_e; b_sc1 = win_sc; }
    else if (k == 2) { b_id2 = w_e; b_sc2 = win_sc; }
    else if (k == 3) { b_id3 = w_e; b_sc3 = win_sc; }
    else if (k == 4) { b_id4 = w_e; b_sc4 = win_sc; }
    else if (k == 5) { b_id5 = w_e; b_sc5 = win_sc; }
    else if (k == 6) { b_id6 = w_e; b_sc6 = win_sc; }
    else { b_id7 = w_e; b_sc7 = win_sc; }
    score_sum += win_sc;
  }

  if (lane < 8) {
    const float denom = fmaxf(score_sum, 1e-12f);
    const int id = (lane == 0) ? b_id0 : (lane == 1) ? b_id1 : (lane == 2) ? b_id2
                 : (lane == 3) ? b_id3 : (lane == 4) ? b_id4 : (lane == 5) ? b_id5
                 : (lane == 6) ? b_id6 : b_id7;
    const float sv = (lane == 0) ? b_sc0 : (lane == 1) ? b_sc1 : (lane == 2) ? b_sc2
                   : (lane == 3) ? b_sc3 : (lane == 4) ? b_sc4 : (lane == 5) ? b_sc5
                   : (lane == 6) ? b_sc6 : b_sc7;
    const int64_t out_off = static_cast<int64_t>(warp_global) * 8 + lane;
    Ids[out_off] = static_cast<int64_t>(id);
    Probs[out_off] = (sv / denom) * route_scale;
  }
}

// Input: Logits [lH, S, 128] fp32, Bias [lH, 128] fp32, route_scale fp32
// Output: Probs [lH, S, 8] fp32, Ids [lH, S, 8] int64
// 1 warp (32 lanes) per (h, s): each lane owns 4 experts (e = lane + 32*j for j=0..3).
__global__ void __launch_bounds__(256, 4) k_sm80_moe_route_topk8_e128(
    const float* __restrict__ Logits,
    const float* __restrict__ Bias,
    float* __restrict__ Probs,
    int64_t* __restrict__ Ids,
    int lH, int S, float route_scale) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int total_warps = lH * S;
  if (warp_global >= total_warps) return;

  const int h = warp_global / S;
  const int lane = threadIdx.x & 31;
  const float* lptr = Logits + static_cast<int64_t>(warp_global) * 128;
  const float* bptr = Bias + static_cast<int64_t>(h) * 128;

  float sc[4], bi[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = lane + j * 32;
    const float lg = lptr[e];
    const float s = 1.0f / (1.0f + expf(-lg));  // exact FP32 expf (not fast __expf) for 0 routing flips
    sc[j] = s;
    bi[j] = s + __ldg(bptr + e);
  }

  // 8 rounds of warp-level deterministic argmax (tie-break: smaller expert index wins, matching PyTorch topk)
  int best_ids[8];
  float best_scores[8];
  float score_sum = 0.0f;

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float my_v = bi[0];
    int my_j = 0;
    if (bi[1] > my_v) { my_v = bi[1]; my_j = 1; }
    if (bi[2] > my_v) { my_v = bi[2]; my_j = 2; }
    if (bi[3] > my_v) { my_v = bi[3]; my_j = 3; }
    int my_e = lane + my_j * 32;

    float w_v = my_v;
    int w_e = my_e;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oe = __shfl_xor_sync(0xffffffffu, w_e, off);
      if (ov > w_v || (ov == w_v && oe < w_e)) {
        w_v = ov;
        w_e = oe;
      }
    }
    const int win_lane = w_e & 31;
    const int win_j = w_e >> 5;
    float win_sc = 0.0f;
    if (lane == win_lane) {
      if (win_j == 0) { win_sc = sc[0]; bi[0] = -1e38f; }
      else if (win_j == 1) { win_sc = sc[1]; bi[1] = -1e38f; }
      else if (win_j == 2) { win_sc = sc[2]; bi[2] = -1e38f; }
      else { win_sc = sc[3]; bi[3] = -1e38f; }
    }
    win_sc = __shfl_sync(0xffffffffu, win_sc, win_lane);
    best_ids[k] = w_e;
    best_scores[k] = win_sc;
    score_sum += win_sc;
  }

  if (lane < 8) {
    const float denom = fmaxf(score_sum, 1e-12f);
    // Avoid runtime indexing into best_ids/best_scores arrays (zero local memory spill!)
    const int id = (lane == 0) ? best_ids[0] : (lane == 1) ? best_ids[1] : (lane == 2) ? best_ids[2]
                 : (lane == 3) ? best_ids[3] : (lane == 4) ? best_ids[4] : (lane == 5) ? best_ids[5]
                 : (lane == 6) ? best_ids[6] : best_ids[7];
    const float sv = (lane == 0) ? best_scores[0] : (lane == 1) ? best_scores[1] : (lane == 2) ? best_scores[2]
                   : (lane == 3) ? best_scores[3] : (lane == 4) ? best_scores[4] : (lane == 5) ? best_scores[5]
                   : (lane == 6) ? best_scores[6] : best_scores[7];
    const int64_t out_off = static_cast<int64_t>(warp_global) * 8 + lane;
    Ids[out_off] = static_cast<int64_t>(id);
    Probs[out_off] = (sv / denom) * route_scale;
  }
}

// =========================================================================
// 9. Exact 3-part BF16-TC Router GEMM (x [S, lH, D] bf16 -> logits [lH, S, E] fp32)
// =========================================================================
// Uses cuBLAS BF16-TC with 3 BF16 splits of FP32 weight (w_hi + w_mid + w_lo = exact 24-bit FP32!)
// x_h [lH, S, D] bf16 (stride_x = S*D), W_part [lH, E, D] bf16 -> Logits [lH, S, E] fp32!
// Since x comes in [S, lH, D], first fast transpose [S, lH, D] -> [lH, S, D] in 1 uint4 kernel (~0.05 ms).
__global__ void __launch_bounds__(256, 4) k_sm80_transpose_shd_hsd(
    const uint16_t* __restrict__ In,
    uint16_t* __restrict__ Out,
    int S, int lH, int D) {
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(S) * lH * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int h = static_cast<int>(rem % lH);
  const int s = static_cast<int>(rem / lH);
  const int64_t dst = (static_cast<int64_t>(h) * S + s) * packs + pk;
  reinterpret_cast<uint4*>(Out)[dst] = reinterpret_cast<const uint4*>(In)[tid];
}

}  // namespace

// =========================================================================
// C ABI Exports
// =========================================================================

extern "C" {

void magi2_sm80_init_lut(int device_id) {
  CK_CUDA(cudaSetDevice(device_id));
  float h_lut[256];
  for (int b = 0; b < 256; ++b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    float v = 0.0f;
    if (e == 15 && m == 7) v = 0.0f;
    else if (e == 0) v = ldexpf(static_cast<float>(m) / 8.0f, -6);
    else v = ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    h_lut[b] = s ? -v : v;
  }
  CK_CUDA(cudaMemcpyToSymbol(c_e4m3_lut, h_lut, sizeof(h_lut)));
}

// --- Dual-Island A2A ---
void* magi2_a2a_create(int rank, int device_id, const char* session_id) {
  auto* ctx = new DualIslandA2A();
  if (!ctx->init(rank, device_id, session_id)) {
    ctx->destroy();
    delete ctx;
    return nullptr;
  }
  return ctx;
}

void magi2_a2a_run(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes, void* stream) {
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  ctx->run(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
           q_bytes, static_cast<cudaStream_t>(stream));
}

void magi2_a2a_destroy(void* handle) {
  if (!handle) return;
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  ctx->destroy();
  delete ctx;
}

// --- 4-Stream cuBLAS MoE Pool ---
void* magi2_cublas_pool_create(int device_id) {
  auto* p = new MoeCublasPool();
  p->init(device_id);
  return p;
}

void magi2_cublas_pool_destroy(void* handle) {
  if (!handle) return;
  auto* p = static_cast<MoeCublasPool*>(handle);
  p->destroy();
  delete p;
}

void magi2_moe_gemm_4stream(void* pool_h, const void* X, const void* W, void* Y,
                            const int32_t* h_counts, int num_experts, int N, int K, void* stream) {
  auto* p = static_cast<MoeCublasPool*>(pool_h);
  p->run_grouped(static_cast<const uint16_t*>(X), static_cast<const uint16_t*>(W),
                 static_cast<uint16_t*>(Y), h_counts, num_experts, N, K,
                 static_cast<cudaStream_t>(stream));
}

// --- MoE Unpack / FWHT / Gather / Scatter ---
void magi2_unpack_w4a8_indexed(const void* Q, const void* SR, const void* SC, const void* CB,
                               const void* Ids, void* Out, int B_act, int N, int K_half,
                               int N_groups, void* stream) {
  if (B_act <= 0) return;
  const int packs = N * (K_half >> 2);
  dim3 grid((packs + 255) / 256, B_act);
  k_sm80_unpack_w4a8_indexed<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(Q), static_cast<const uint8_t*>(SR),
      static_cast<const float*>(SC), static_cast<const float*>(CB),
      static_cast<const int32_t*>(Ids), static_cast<uint16_t*>(Out),
      N, K_half, N_groups);
}

void magi2_swiglu7_fwht256(const void* GU, void* Out, int M, int D, void* stream) {
  if (M <= 0) return;
  const int total_warps = M * (D >> 8);
  const int grid = (total_warps + 7) / 8;
  k_sm80_swiglu7_fwht256<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(GU), static_cast<uint16_t*>(Out), M, D);
}

void magi2_fwht256_strided(const void* In, void* Out, int M, int D, int64_t in_row_stride, void* stream) {
  if (M <= 0) return;
  const int total_warps = M * (D >> 8);
  const int grid = (total_warps + 7) / 8;
  k_sm80_fwht256_strided<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(In), static_cast<uint16_t*>(Out), M, D, in_row_stride);
}

void magi2_gather_rows_u4(const void* Src, const void* Idx, void* Dst, int M, int D, void* stream) {
  if (M <= 0) return;
  const int grid = (D == 512) ? ((M + 3) / 4) : M;
  k_sm80_gather_rows_u4<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Src), static_cast<const int64_t*>(Idx),
      static_cast<uint16_t*>(Dst), M, D);
}

void magi2_weighted_scatter_add_u4(const void* Src, const void* Toks, const void* Wts, void* Dst,
                                   int M, int D, int64_t dst_row_stride, void* stream) {
  if (M <= 0) return;
  k_sm80_weighted_scatter_add_u4<<<M, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Src), static_cast<const int64_t*>(Toks),
      static_cast<const float*>(Wts), static_cast<float*>(Dst), M, D, dst_row_stride);
}

// --- mHC RMSNorm + 2-part BF16-TC Proj ---
void magi2_mhc_rmsnorm_proj(const void* S, const void* W_hi, const void* W_lo, const void* Bias,
                            void* H_out, int T, int K, void* stream) {
  if (T <= 0) return;
  const int grid = (T + 31) / 32;
  k_sm80_mhc_rmsnorm_proj<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(S), static_cast<const uint16_t*>(W_hi),
      static_cast<const uint16_t*>(W_lo), static_cast<const float*>(Bias),
      static_cast<float*>(H_out), T, K);
}

// --- Attention & Modality RMSNorm ---
void magi2_rms_norm_modality(const void* X, const void* W, void* Out,
                             int T, int D, int s0, int s1, int num_mod, float eps, void* stream) {
  if (T <= 0) return;
  if (D == 6144) {
    k_sm80_rms_norm_6144_mod<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(X), static_cast<const float*>(W),
        static_cast<uint16_t*>(Out), T, s0, s1, num_mod, eps);
  } else {
    k_sm80_rms_norm_generic_mod<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(X), static_cast<const float*>(W),
        static_cast<uint16_t*>(Out), T, D, s0, s1, num_mod, eps);
  }
}

void magi2_qk_norm_invperm_rope_d128(const void* X, const void* W, const void* InvPerm,
                                     const void* Rope, void* Out, int rows, int H, int rope_dim,
                                     int s0, int s1, int num_mod, float eps, void* stream) {
  if (rows <= 0) return;
  const int grid = (rows * H + 7) / 8;
  k_sm80_qk_norm_invperm_rope_d128<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(X), static_cast<const float*>(W),
      static_cast<const int64_t*>(InvPerm), static_cast<const float*>(Rope),
      static_cast<uint16_t*>(Out), rows, H, rope_dim, s0, s1, num_mod, eps);
}

void magi2_pack_qkv_s2h(const void* Q, const void* K, const void* V_mod, const void* InvPerm,
                        void* Send, int s, int hq, int hkv, int D, void* stream) {
  if (s <= 0) return;
  const int64_t total = static_cast<int64_t>(4) * s * (hq + 2 * hkv) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_pack_qkv_s2h<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Q), static_cast<const uint16_t*>(K),
      static_cast<const uint16_t*>(V_mod), static_cast<const int64_t*>(InvPerm),
      static_cast<uint16_t*>(Send), s, hq, hkv, D);
}

void magi2_unpack_qkv_hnd(const void* Recv, void* Q_hnd, void* K_hnd, void* V_hnd,
                          int valid, int hq, int hkv, int D, void* stream) {
  if (valid <= 0) return;
  const int64_t total = static_cast<int64_t>(valid) * (hq + 2 * hkv) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_unpack_qkv_hnd<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv), static_cast<uint16_t*>(Q_hnd),
      static_cast<uint16_t*>(K_hnd), static_cast<uint16_t*>(V_hnd), valid, hq, hkv, D);
}

void magi2_unpack_qkv_shd(const void* Recv, void* Q_shd, void* K_shd, void* V_shd,
                          int S, int hq, int hkv, int D, void* stream) {
  if (S <= 0) return;
  const int64_t total = static_cast<int64_t>(S) * (hq + 2 * hkv) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_unpack_qkv_shd<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv), static_cast<uint16_t*>(Q_shd),
      static_cast<uint16_t*>(K_shd), static_cast<uint16_t*>(V_shd), S, hq, hkv, D);
}

void magi2_flash_sink_rescale(const void* Y_hnd, const void* LSE, const void* Sinks, void* Out_shd,
                              int valid, int h_cnt, int lo, int H_tot, int D, void* stream) {
  if (valid <= 0 || h_cnt <= 0) return;
  const int64_t total = static_cast<int64_t>(h_cnt) * valid * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_flash_sink_rescale<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Y_hnd), static_cast<const float*>(LSE),
      static_cast<const float*>(Sinks), static_cast<uint16_t*>(Out_shd),
      valid, h_cnt, lo, H_tot, D);
}

void magi2_h2s_perm_sigmoid_gate(const void* Recv, const void* Perm, const void* Gate, void* Out,
                                 int s, int ws, int h_loc, int D, void* stream) {
  if (s <= 0) return;
  const int64_t total = static_cast<int64_t>(s) * (ws * h_loc) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_h2s_perm_sigmoid_gate<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv), static_cast<const int64_t*>(Perm),
      static_cast<const float*>(Gate), static_cast<uint16_t*>(Out), s, ws, h_loc, D);
}

// --- Exact 3-Part BF16-TC Router + 1-Warp Top-8 Epilogue ---
void magi2_moe_route_exact(void* pool_h, const void* X_shd, void* X_hsd_tmp,
                           const void* W_hi, const void* W_mid, const void* W_lo,
                           const void* Bias, void* Logits_tmp, void* Probs, void* Ids,
                           int S, int lH, int E, int D, float route_scale, void* stream) {
  if (S <= 0 || lH <= 0) return;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  auto* p = static_cast<MoeCublasPool*>(pool_h);

  // 1. Transpose X [S, lH, D] -> X_hsd [lH, S, D]
  {
    const int64_t total = static_cast<int64_t>(S) * lH * (D >> 3);
    const int grid = static_cast<int>((total + 255) / 256);
    k_sm80_transpose_shd_hsd<<<grid, 256, 0, st>>>(
        static_cast<const uint16_t*>(X_shd), static_cast<uint16_t*>(X_hsd_tmp), S, lH, D);
  }

  // 2. 3-part BF16-TC batched GEMM -> FP32 Logits [lH, S, E] (exact 24-bit FP32 mantissa!)
  // Run directly on caller stream via handle[0] (temporarily bound, then restored)
  CK_CUBLAS(cublasSetStream(p->handle[0], st));
  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
  const int64_t strideA = static_cast<int64_t>(E) * D;
  const int64_t strideB = static_cast<int64_t>(S) * D;
  const int64_t strideC = static_cast<int64_t>(S) * E;
  CK_CUBLAS(cublasGemmStridedBatchedEx(
      p->handle[0], CUBLAS_OP_T, CUBLAS_OP_N, E, S, D, &alpha,
      W_hi, CUDA_R_16BF, D, strideA,
      X_hsd_tmp, CUDA_R_16BF, D, strideB, &beta0,
      Logits_tmp, CUDA_R_32F, E, strideC, lH,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUBLAS(cublasGemmStridedBatchedEx(
      p->handle[0], CUBLAS_OP_T, CUBLAS_OP_N, E, S, D, &alpha,
      W_mid, CUDA_R_16BF, D, strideA,
      X_hsd_tmp, CUDA_R_16BF, D, strideB, &beta1,
      Logits_tmp, CUDA_R_32F, E, strideC, lH,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUBLAS(cublasGemmStridedBatchedEx(
      p->handle[0], CUBLAS_OP_T, CUBLAS_OP_N, E, S, D, &alpha,
      W_lo, CUDA_R_16BF, D, strideA,
      X_hsd_tmp, CUDA_R_16BF, D, strideB, &beta1,
      Logits_tmp, CUDA_R_32F, E, strideC, lH,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUBLAS(cublasSetStream(p->handle[0], p->st[0]));

  // 3. 1-warp zero-spill sigmoid + bias + top-8 + L1 norm epilogue
  const int grid = (lH * S + 7) / 8;
  if (E == 256) {
    k_sm80_moe_route_topk8_e256<<<grid, 256, 0, st>>>(
        static_cast<const float*>(Logits_tmp), static_cast<const float*>(Bias),
        static_cast<float*>(Probs), static_cast<int64_t*>(Ids), lH, S, route_scale);
  } else {
    k_sm80_moe_route_topk8_e128<<<grid, 256, 0, st>>>(
        static_cast<const float*>(Logits_tmp), static_cast<const float*>(Bias),
        static_cast<float*>(Probs), static_cast<int64_t*>(Ids), lH, S, route_scale);
  }
}

}  // extern "C"
