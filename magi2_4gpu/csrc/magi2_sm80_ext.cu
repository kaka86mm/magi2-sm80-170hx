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
#include <cuda_fp16.h>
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
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

#include "magi2_sm80_abi.h"
#include "sm80_common.cuh"

using namespace magi2_sm80;

namespace {

// =========================================================================
// Constant LUT (shared helpers live in sm80_common.cuh)
// =========================================================================

__constant__ float c_e4m3_lut[256];

static std::atomic<uint32_t> g_sm80_lut_init_mask{0u};

static inline void ensure_sm80_lut_on_dev(int dev) {
  if (dev >= 0 && dev < 32 &&
      (g_sm80_lut_init_mask.load(std::memory_order_acquire) & (1u << dev))) {
    return;
  }
  DeviceGuard dg(dev);
  float h_lut[256];
  fill_e4m3_lut_host(h_lut);
  CK_CUDA(cudaMemcpyToSymbol(c_e4m3_lut, h_lut, sizeof(h_lut)));
  if (dev >= 0 && dev < 32) {
    g_sm80_lut_init_mask.fetch_or(1u << dev, std::memory_order_release);
  }
}

// v0.3 Track C3a: FP8 E4M3 per-128-elem group pack/unpack (defined below, used by DualIslandA2A::run_fp8)
__global__ void __launch_bounds__(256) k_sm80_bf16_to_fp8_grp128(
    const uint16_t* __restrict__ In_bf16,
    uint8_t* __restrict__ Out_fp8,
    __half* __restrict__ Scales_f16,
    int64_t n_groups);
__global__ void __launch_bounds__(256) k_sm80_fp8_to_bf16_grp128(
    const uint8_t* __restrict__ In_fp8,
    const __half* __restrict__ Scales_f16,
    uint16_t* __restrict__ Out_bf16,
    int64_t n_groups);

// v0.5 Track E1: INT8 grp128 per-128-elem group pack/unpack (defined below, used by DualIslandA2A::run_i8)
__global__ void __launch_bounds__(256) k_sm80_bf16_to_i8_grp128(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    __half* __restrict__ Scales_f16,
    int64_t n_groups);
__global__ void __launch_bounds__(256) k_sm80_i8_to_bf16_grp128(
    const int8_t* __restrict__ In_i8,
    const __half* __restrict__ Scales_f16,
    uint16_t* __restrict__ Out_bf16,
    int64_t n_groups);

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
      // Monotonic comparison: tolerate a peer that already advanced past `seq`.
      ok = static_cast<int64_t>(ld_acq_sys(fp) - seq) >= 0;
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
      // Monotonic comparison: tolerate a peer that already advanced past `seq`.
      ok = static_cast<int64_t>(ld_acq_sys(fp) - seq) >= 0;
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

// v0.6 Track F1: layout helper for modality-aware mixed-precision cross-island wire payload.
// [0, fp8_data): FP8 E4M3 data, [fp8_data, fp8_data+fp8_sc): FP16 scales,
// [fp8_data+fp8_sc, +head_bytes): exact BF16 prefix, then exact BF16 suffix.
static inline void calc_mixed_layout(size_t q_bytes, size_t v_off, size_t v_len,
                                     int64_t& n_grp, size_t& fp8_data, size_t& fp8_sc,
                                     size_t& head_bytes, size_t& tail_bytes,
                                     size_t& wire_bytes) {
  n_grp = static_cast<int64_t>(v_len >> 8);
  fp8_data = static_cast<size_t>(n_grp) * 128u;
  fp8_sc = ((static_cast<size_t>(n_grp) * sizeof(__half)) + 255u) & ~size_t(255u);
  head_bytes = v_off;
  tail_bytes = q_bytes - v_off - v_len;
  wire_bytes = fp8_data + fp8_sc + head_bytes + tail_bytes;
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

  cudaStream_t s_comm = nullptr;
  cudaStream_t s_h2d = nullptr;
  cudaStream_t s_nvlink = nullptr;
  static constexpr int kAsyncSlots = 8;
  cudaEvent_t ev_in[kAsyncSlots]{};
  cudaEvent_t ev_done[kAsyncSlots]{};
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_nvlink_done = nullptr;
  cudaEvent_t ev_sync_in = nullptr;
  cudaEvent_t ev_sync_done = nullptr;
  cudaEvent_t ev_d2h[kDmaSlots]{};
  cudaEvent_t ev_h2d[kDmaSlots]{};
  bool h2d_used[kDmaSlots]{false, false, false, false};
  uint64_t dma_seq = 0;
  uint64_t p2p_seq = 0;

  // v0.3 Track C3a: cross-island FP8 E4M3 compressed staging buffers (2 send + 2 recv).
  uint8_t* comp_tx[2]{nullptr, nullptr};
  uint8_t* comp_rx[2]{nullptr, nullptr};
  size_t comp_cap = 0;

  void ensure_comp_bufs(size_t need_bytes) {
    if (need_bytes <= comp_cap) return;
    DeviceGuard dg(dev);
    CK_CUDA(cudaStreamSynchronize(s_comm));
    CK_CUDA(cudaStreamSynchronize(s_h2d));
    for (int i = 0; i < 2; ++i) {
      if (comp_tx[i]) { CK_CUDA(cudaFree(comp_tx[i])); comp_tx[i] = nullptr; }
      if (comp_rx[i]) { CK_CUDA(cudaFree(comp_rx[i])); comp_rx[i] = nullptr; }
    }
    const size_t cap = round_up_4k(need_bytes);
    for (int i = 0; i < 2; ++i) {
      CK_CUDA(cudaMalloc(&comp_tx[i], cap));
      CK_CUDA(cudaMalloc(&comp_rx[i], cap));
    }
    comp_cap = cap;
  }

  void host_barrier() {
    bar_sense_local ^= 1u;
    const uint32_t sense = bar_sense_local;
    const uint32_t prev = ctrl->bar_count.fetch_add(1u, std::memory_order_acq_rel);
    if (prev == 3u) {
      ctrl->bar_count.store(0u, std::memory_order_relaxed);
      ctrl->bar_sense.store(sense, std::memory_order_release);
    } else {
      while (ctrl->bar_sense.load(std::memory_order_acquire) != sense) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        sched_yield();
#endif
      }
    }
  }

  uint8_t* shm_buf(int isl, int slot, int src_pos, int dst_pos) const {
    const size_t idx = ((static_cast<size_t>(slot) * 2u + static_cast<size_t>(src_pos)) * 2u +
                        static_cast<size_t>(dst_pos));
    return isl_base[isl] + idx * kMaxDmaChunk;
  }

  bool init(int r, int device_id, const char* session_id) {
    if (r < 0 || r >= 4 || session_id == nullptr) return false;
    rank = r;
    dev = device_id;
    DeviceGuard dg(dev);
    ensure_sm80_lut_on_dev(dev);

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

    // All 4 ranks have created/opened and mmapped every /dev/shm object: unlink names now so
    // SIGKILL/OOM never leaks 128 MiB in /dev/shm. Clear names so destroy() does not double-unlink.
    if (rank == 0) {
      (void)shm_unlink(ctrl_name.c_str());
      (void)shm_unlink(isl_name[0].c_str());
      (void)shm_unlink(isl_name[1].c_str());
      ctrl_name.clear();
      isl_name[0].clear();
      isl_name[1].clear();
    }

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

    // High-priority streams so barrier warps preempt heavy FlashAttention/MoE GEMM waves
    // with <0.1 ms scheduling latency!
    int least_prio = 0, greatest_prio = 0;
    CK_CUDA(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    (void)least_prio;
    CK_CUDA(cudaStreamCreateWithPriority(&s_comm, cudaStreamNonBlocking, greatest_prio));
    CK_CUDA(cudaStreamCreateWithPriority(&s_h2d, cudaStreamNonBlocking, greatest_prio));
    CK_CUDA(cudaStreamCreateWithPriority(&s_nvlink, cudaStreamNonBlocking, greatest_prio));
    CK_CUDA(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
    CK_CUDA(cudaEventCreateWithFlags(&ev_nvlink_done, cudaEventDisableTiming));
    CK_CUDA(cudaEventCreateWithFlags(&ev_sync_in, cudaEventDisableTiming));
    CK_CUDA(cudaEventCreateWithFlags(&ev_sync_done, cudaEventDisableTiming));
    for (int s = 0; s < kDmaSlots; ++s) {
      CK_CUDA(cudaEventCreateWithFlags(&ev_d2h[s], cudaEventDisableTiming));
      CK_CUDA(cudaEventCreateWithFlags(&ev_h2d[s], cudaEventDisableTiming));
    }
    for (int s = 0; s < kAsyncSlots; ++s) {
      CK_CUDA(cudaEventCreateWithFlags(&ev_in[s], cudaEventDisableTiming));
      CK_CUDA(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));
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
      CK_LAUNCH();
      CK_CUDA(cudaMemcpyAsync(recv_peer + off, own_p2p + static_cast<size_t>(sp) * kP2pChunk, len,
                              cudaMemcpyDeviceToDevice, s_nvlink));
      k_p2p_barrier2<<<1, 32, 0, s_nvlink>>>(p2p_my_flag[sp], p2p_peer_flag[sp], ps * 2u);
      CK_LAUNCH();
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
      CK_LAUNCH();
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

  void run_sync(const uint8_t* send, uint8_t* recv, size_t q_bytes, cudaStream_t caller_st) {
    if (q_bytes == 0) return;
    CK_CUDA(cudaEventRecord(ev_sync_in, caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_sync_in, 0));
    run(send, recv, q_bytes, s_comm);
    CK_CUDA(cudaEventRecord(ev_sync_done, s_comm));
    CK_CUDA(cudaStreamWaitEvent(caller_st, ev_sync_done, 0));
  }

  void run_async(const uint8_t* send, uint8_t* recv, size_t q_bytes,
                 cudaStream_t caller_st, int slot_id) {
    const int slot = slot_id & 7;
    if (q_bytes == 0) {
      CK_CUDA(cudaEventRecord(ev_done[slot], caller_st));
      return;
    }
    CK_CUDA(cudaEventRecord(ev_in[slot], caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_in[slot], 0));
    run(send, recv, q_bytes, s_comm);
    CK_CUDA(cudaEventRecord(ev_done[slot], s_comm));
  }

  // v0.3 Track C3a / v0.5 Track E1: cross-island compressed A2A.
  // Intra-island NV12 P2P stays exact BF16; cross-island 2 quarters are packed per-128-elem
  // group to FP8 E4M3 (kInt8=false) or INT8 (kInt8=true) + fp16 scale (~1.97x fewer PCIe
  // bytes) before the 4-slot DMA loop.
  template <bool kInt8>
  void run_compressed(const uint8_t* send, uint8_t* recv, size_t q_bytes, cudaStream_t st) {
    if (q_bytes == 0) return;
    if ((q_bytes & 255u) != 0 ||
        (reinterpret_cast<uintptr_t>(send) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(recv) & 7u) != 0) {
      run(send, recv, q_bytes, st);
      return;
    }
    const int64_t n_grp = static_cast<int64_t>(q_bytes >> 8);
    const size_t data_bytes = static_cast<size_t>(n_grp) * 128u;
    const size_t sc_bytes = ((static_cast<size_t>(n_grp) * sizeof(__half)) + 255u) & ~size_t(255u);
    const size_t comp_bytes = data_bytes + sc_bytes;
    ensure_comp_bufs(comp_bytes);
    const int pack_grid = static_cast<int>(std::min<int64_t>((n_grp + 7) / 8, 65535));
    const size_t chunk_bytes = (comp_bytes >= (8u << 20)) ? (2u << 20) : (1u << 20);

    CK_CUDA(cudaEventRecord(ev_start, st));
    CK_CUDA(cudaStreamWaitEvent(s_nvlink, ev_start, 0));

    // (1) Self quarter: local HBM D2D
    const uint8_t* send_self = send + static_cast<size_t>(rank) * q_bytes;
    uint8_t* recv_self = recv + static_cast<size_t>(rank) * q_bytes;
    if (send_self != recv_self) {
      CK_CUDA(cudaMemcpyAsync(recv_self, send_self, q_bytes, cudaMemcpyDeviceToDevice, st));
    }

    // (2) Intra-island NV12 P2P on dedicated s_nvlink stream (exact BF16, identical to run())
    const uint8_t* send_peer = send + static_cast<size_t>(peer) * q_bytes;
    uint8_t* recv_peer = recv + static_cast<size_t>(peer) * q_bytes;
    for (size_t off = 0; off < q_bytes; off += kP2pChunk) {
      const size_t len = (q_bytes - off < kP2pChunk) ? (q_bytes - off) : kP2pChunk;
      const uint64_t ps = ++p2p_seq;
      const int sp = static_cast<int>(ps % kP2pSlots);
      CK_CUDA(cudaMemcpyAsync(peer_p2p + static_cast<size_t>(sp) * kP2pChunk, send_peer + off, len,
                              cudaMemcpyDeviceToDevice, s_nvlink));
      k_p2p_barrier2<<<1, 32, 0, s_nvlink>>>(p2p_my_flag[sp], p2p_peer_flag[sp], ps * 2u - 1u);
      CK_LAUNCH();
      CK_CUDA(cudaMemcpyAsync(recv_peer + off, own_p2p + static_cast<size_t>(sp) * kP2pChunk, len,
                              cudaMemcpyDeviceToDevice, s_nvlink));
      k_p2p_barrier2<<<1, 32, 0, s_nvlink>>>(p2p_my_flag[sp], p2p_peer_flag[sp], ps * 2u);
      CK_LAUNCH();
    }
    CK_CUDA(cudaEventRecord(ev_nvlink_done, s_nvlink));

    // (3) Pack cross-island send quarters into FP8/INT8 + fp16 scales on st
    const uint8_t* send_r0 = send + static_cast<size_t>(rem0) * q_bytes;
    const uint8_t* send_r1 = send + static_cast<size_t>(rem1) * q_bytes;
    uint8_t* recv_r0 = recv + static_cast<size_t>(rem0) * q_bytes;
    uint8_t* recv_r1 = recv + static_cast<size_t>(rem1) * q_bytes;
    if constexpr (kInt8) {
      k_sm80_bf16_to_i8_grp128<<<pack_grid, 256, 0, st>>>(
          reinterpret_cast<const uint16_t*>(send_r0), reinterpret_cast<int8_t*>(comp_tx[0]),
          reinterpret_cast<__half*>(comp_tx[0] + data_bytes), n_grp);
      CK_LAUNCH();
      k_sm80_bf16_to_i8_grp128<<<pack_grid, 256, 0, st>>>(
          reinterpret_cast<const uint16_t*>(send_r1), reinterpret_cast<int8_t*>(comp_tx[1]),
          reinterpret_cast<__half*>(comp_tx[1] + data_bytes), n_grp);
      CK_LAUNCH();
    } else {
      k_sm80_bf16_to_fp8_grp128<<<pack_grid, 256, 0, st>>>(
          reinterpret_cast<const uint16_t*>(send_r0), comp_tx[0],
          reinterpret_cast<__half*>(comp_tx[0] + data_bytes), n_grp);
      CK_LAUNCH();
      k_sm80_bf16_to_fp8_grp128<<<pack_grid, 256, 0, st>>>(
          reinterpret_cast<const uint16_t*>(send_r1), comp_tx[1],
          reinterpret_cast<__half*>(comp_tx[1] + data_bytes), n_grp);
      CK_LAUNCH();
    }

    // (4) Exact same 4-slot full-duplex Copy-Engine DMA loop over comp_bytes
    int last_dp = -1;
    for (size_t off = 0; off < comp_bytes; off += chunk_bytes) {
      const size_t len = (comp_bytes - off < chunk_bytes) ? (comp_bytes - off) : chunk_bytes;
      const uint64_t ds = ++dma_seq;
      const int dp = static_cast<int>(ds % kDmaSlots);
      const int next_dp = static_cast<int>((ds + 1u) % kDmaSlots);

      CK_CUDA(cudaMemcpyAsync(shm_buf(my_isl, dp, my_pos, 0), comp_tx[0] + off, len,
                              cudaMemcpyDeviceToHost, st));
      CK_CUDA(cudaMemcpyAsync(shm_buf(my_isl, dp, my_pos, 1), comp_tx[1] + off, len,
                              cudaMemcpyDeviceToHost, st));

      if (h2d_used[next_dp]) {
        CK_CUDA(cudaStreamWaitEvent(st, ev_h2d[next_dp], 0));
      }
      k_a2a_barrier4<<<1, 32, 0, st>>>(shm_flags[dp][rank], shm_flags[dp][0], shm_flags[dp][1],
                                       shm_flags[dp][2], shm_flags[dp][3], ds);
      CK_LAUNCH();
      CK_CUDA(cudaEventRecord(ev_d2h[dp], st));

      CK_CUDA(cudaStreamWaitEvent(s_h2d, ev_d2h[dp], 0));
      CK_CUDA(cudaMemcpyAsync(comp_rx[0] + off, shm_buf(other_isl, dp, 0, my_pos), len,
                              cudaMemcpyHostToDevice, s_h2d));
      CK_CUDA(cudaMemcpyAsync(comp_rx[1] + off, shm_buf(other_isl, dp, 1, my_pos), len,
                              cudaMemcpyHostToDevice, s_h2d));
      CK_CUDA(cudaEventRecord(ev_h2d[dp], s_h2d));
      h2d_used[dp] = true;
      last_dp = dp;
    }

    // (5) Unpack received FP8/INT8 quarters back to exact BF16 on st
    if (last_dp >= 0) {
      CK_CUDA(cudaStreamWaitEvent(st, ev_h2d[last_dp], 0));
    }
    if constexpr (kInt8) {
      k_sm80_i8_to_bf16_grp128<<<pack_grid, 256, 0, st>>>(
          reinterpret_cast<const int8_t*>(comp_rx[0]),
          reinterpret_cast<const __half*>(comp_rx[0] + data_bytes),
          reinterpret_cast<uint16_t*>(recv_r0), n_grp);
      CK_LAUNCH();
      k_sm80_i8_to_bf16_grp128<<<pack_grid, 256, 0, st>>>(
          reinterpret_cast<const int8_t*>(comp_rx[1]),
          reinterpret_cast<const __half*>(comp_rx[1] + data_bytes),
          reinterpret_cast<uint16_t*>(recv_r1), n_grp);
      CK_LAUNCH();
    } else {
      k_sm80_fp8_to_bf16_grp128<<<pack_grid, 256, 0, st>>>(
          comp_rx[0], reinterpret_cast<const __half*>(comp_rx[0] + data_bytes),
          reinterpret_cast<uint16_t*>(recv_r0), n_grp);
      CK_LAUNCH();
      k_sm80_fp8_to_bf16_grp128<<<pack_grid, 256, 0, st>>>(
          comp_rx[1], reinterpret_cast<const __half*>(comp_rx[1] + data_bytes),
          reinterpret_cast<uint16_t*>(recv_r1), n_grp);
      CK_LAUNCH();
    }

    // (6) Join intra-island NV12 P2P
    CK_CUDA(cudaStreamWaitEvent(st, ev_nvlink_done, 0));
  }

  void run_fp8(const uint8_t* send, uint8_t* recv, size_t q_bytes, cudaStream_t st) {
    run_compressed<false>(send, recv, q_bytes, st);
  }

  void run_i8(const uint8_t* send, uint8_t* recv, size_t q_bytes, cudaStream_t st) {
    run_compressed<true>(send, recv, q_bytes, st);
  }

  void run_sync_fp8(const uint8_t* send, uint8_t* recv, size_t q_bytes, cudaStream_t caller_st) {
    if (!ready_ok) {
      fprintf(stderr, "[magi2_sm80] run_sync_fp8 called on unready A2A handle\n");
      std::abort();
    }
    if (q_bytes == 0) return;
    if ((q_bytes & 255u) == 0) {
      const int64_t n_grp = static_cast<int64_t>(q_bytes >> 8);
      const size_t data_bytes = static_cast<size_t>(n_grp) * 128u;
      const size_t sc_bytes = ((static_cast<size_t>(n_grp) * sizeof(__half)) + 255u) & ~size_t(255u);
      ensure_comp_bufs(data_bytes + sc_bytes);
    }
    CK_CUDA(cudaEventRecord(ev_sync_in, caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_sync_in, 0));
    run_fp8(send, recv, q_bytes, s_comm);
    CK_CUDA(cudaEventRecord(ev_sync_done, s_comm));
    CK_CUDA(cudaStreamWaitEvent(caller_st, ev_sync_done, 0));
  }

  void run_async_fp8(const uint8_t* send, uint8_t* recv, size_t q_bytes,
                     cudaStream_t caller_st, int slot_id) {
    if (!ready_ok || slot_id < 0 || slot_id >= kAsyncSlots) {
      fprintf(stderr, "[magi2_sm80] run_async_fp8 invalid slot=%d ready=%d\n", slot_id,
              static_cast<int>(ready_ok));
      std::abort();
    }
    const int slot = slot_id & 7;
    if (q_bytes == 0) {
      CK_CUDA(cudaEventRecord(ev_done[slot], caller_st));
      return;
    }
    if ((q_bytes & 255u) == 0) {
      const int64_t n_grp = static_cast<int64_t>(q_bytes >> 8);
      const size_t data_bytes = static_cast<size_t>(n_grp) * 128u;
      const size_t sc_bytes = ((static_cast<size_t>(n_grp) * sizeof(__half)) + 255u) & ~size_t(255u);
      ensure_comp_bufs(data_bytes + sc_bytes);
    }
    CK_CUDA(cudaEventRecord(ev_in[slot], caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_in[slot], 0));
    run_fp8(send, recv, q_bytes, s_comm);
    CK_CUDA(cudaEventRecord(ev_done[slot], s_comm));
  }

  // v0.6 Track F1: symmetric validation for mixed-precision A2A (identical on all 4 ranks).
  static bool mixed_args_valid(size_t q_bytes, const size_t rank_off[4],
                               const size_t rank_len[4]) {
    if (q_bytes == 0 || (q_bytes & 15u) != 0) return false;
    bool any_len = false;
    for (int k = 0; k < 4; ++k) {
      if ((rank_off[k] & 15u) != 0) return false;
      if ((rank_len[k] & 255u) != 0) return false;
      if (rank_off[k] > q_bytes || rank_len[k] > q_bytes - rank_off[k]) return false;
      if (rank_len[k] > 0) any_len = true;
    }
    return any_len;
  }

  static size_t mixed_global_max_wire(size_t q_bytes, const size_t rank_off[4],
                                      const size_t rank_len[4]) {
    size_t global_max_wire = 0;
    for (int k = 0; k < 4; ++k) {
      int64_t n_grp = 0;
      size_t fp8_data = 0, fp8_sc = 0, head_bytes = 0, tail_bytes = 0, wire_bytes = 0;
      calc_mixed_layout(q_bytes, rank_off[k], rank_len[k], n_grp, fp8_data, fp8_sc,
                        head_bytes, tail_bytes, wire_bytes);
      if (wire_bytes > global_max_wire) global_max_wire = wire_bytes;
    }
    return global_max_wire;
  }

  void run_fp8_mixed(const uint8_t* send, uint8_t* recv, size_t q_bytes,
                     const size_t rank_off[4], const size_t rank_len[4], int is_h2s,
                     cudaStream_t st) {
    if (q_bytes == 0) return;
    if (!mixed_args_valid(q_bytes, rank_off, rank_len)) {
      run(send, recv, q_bytes, st);
      return;
    }
    if ((reinterpret_cast<uintptr_t>(send) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(recv) & 15u) != 0) {
      fprintf(stderr,
              "[magi2_sm80] run_fp8_mixed unaligned send/recv: send=%p recv=%p q_bytes=%zu\n",
              static_cast<const void*>(send), static_cast<void*>(recv), q_bytes);
      std::abort();
    }

    int64_t all_n_grp[4];
    size_t all_fp8_data[4], all_fp8_sc[4], all_head[4], all_tail[4], all_wire[4];
    size_t global_max_wire = 0;
    for (int k = 0; k < 4; ++k) {
      calc_mixed_layout(q_bytes, rank_off[k], rank_len[k], all_n_grp[k], all_fp8_data[k],
                        all_fp8_sc[k], all_head[k], all_tail[k], all_wire[k]);
      if (all_wire[k] > global_max_wire) global_max_wire = all_wire[k];
    }
    ensure_comp_bufs(global_max_wire);

    int tx_r[2], rx_r[2];
    if (is_h2s == 0) {
      tx_r[0] = rank; tx_r[1] = rank;
      rx_r[0] = rem0; rx_r[1] = rem1;
    } else {
      tx_r[0] = rem0; tx_r[1] = rem1;
      rx_r[0] = rank; rx_r[1] = rank;
    }
    int64_t tx_n_grp[2], rx_n_grp[2];
    size_t tx_fp8_data[2], tx_fp8_sc[2], tx_head[2], tx_tail[2], tx_wire[2];
    size_t rx_fp8_data[2], rx_fp8_sc[2], rx_head[2], rx_tail[2], rx_wire[2];
    for (int i = 0; i < 2; ++i) {
      const int tk = tx_r[i];
      tx_n_grp[i] = all_n_grp[tk];
      tx_fp8_data[i] = all_fp8_data[tk];
      tx_fp8_sc[i] = all_fp8_sc[tk];
      tx_head[i] = all_head[tk];
      tx_tail[i] = all_tail[tk];
      tx_wire[i] = all_wire[tk];
      const int rk = rx_r[i];
      rx_n_grp[i] = all_n_grp[rk];
      rx_fp8_data[i] = all_fp8_data[rk];
      rx_fp8_sc[i] = all_fp8_sc[rk];
      rx_head[i] = all_head[rk];
      rx_tail[i] = all_tail[rk];
      rx_wire[i] = all_wire[rk];
    }

    // Cross-island send/recv quarter buffers ALWAYS address rem0/rem1; tx_r/rx_r index
    // which rank's video span (rank_off/rank_len) describes the tokens inside each quarter.
    const uint8_t* send_r[2] = {send + static_cast<size_t>(rem0) * q_bytes,
                                send + static_cast<size_t>(rem1) * q_bytes};
    uint8_t* recv_r[2] = {recv + static_cast<size_t>(rem0) * q_bytes,
                          recv + static_cast<size_t>(rem1) * q_bytes};

    CK_CUDA(cudaEventRecord(ev_start, st));
    CK_CUDA(cudaStreamWaitEvent(s_nvlink, ev_start, 0));

    // (1) Self quarter: local HBM D2D
    const uint8_t* send_self = send + static_cast<size_t>(rank) * q_bytes;
    uint8_t* recv_self = recv + static_cast<size_t>(rank) * q_bytes;
    if (send_self != recv_self) {
      CK_CUDA(cudaMemcpyAsync(recv_self, send_self, q_bytes, cudaMemcpyDeviceToDevice, st));
    }

    // (2) Intra-island NV12 P2P on dedicated s_nvlink stream (exact BF16, identical to run())
    const uint8_t* send_peer = send + static_cast<size_t>(peer) * q_bytes;
    uint8_t* recv_peer = recv + static_cast<size_t>(peer) * q_bytes;
    for (size_t off_p = 0; off_p < q_bytes; off_p += kP2pChunk) {
      const size_t len_p = (q_bytes - off_p < kP2pChunk) ? (q_bytes - off_p) : kP2pChunk;
      const uint64_t ps = ++p2p_seq;
      const int sp = static_cast<int>(ps % kP2pSlots);
      CK_CUDA(cudaMemcpyAsync(peer_p2p + static_cast<size_t>(sp) * kP2pChunk, send_peer + off_p,
                              len_p, cudaMemcpyDeviceToDevice, s_nvlink));
      k_p2p_barrier2<<<1, 32, 0, s_nvlink>>>(p2p_my_flag[sp], p2p_peer_flag[sp], ps * 2u - 1u);
      CK_LAUNCH();
      CK_CUDA(cudaMemcpyAsync(recv_peer + off_p, own_p2p + static_cast<size_t>(sp) * kP2pChunk,
                              len_p, cudaMemcpyDeviceToDevice, s_nvlink));
      k_p2p_barrier2<<<1, 32, 0, s_nvlink>>>(p2p_my_flag[sp], p2p_peer_flag[sp], ps * 2u);
      CK_LAUNCH();
    }
    CK_CUDA(cudaEventRecord(ev_nvlink_done, s_nvlink));

    // (3) Pack modality-aware cross-island send quarters into comp_tx[0..1]
    for (int i = 0; i < 2; ++i) {
      const uint8_t* src = send_r[i];
      const size_t v_off = rank_off[tx_r[i]];
      const size_t v_len = rank_len[tx_r[i]];
      if (tx_n_grp[i] > 0) {
        const int pack_grid = static_cast<int>(
            std::min<int64_t>((tx_n_grp[i] + 7) / 8, 65535));
        k_sm80_bf16_to_fp8_grp128<<<pack_grid, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(src + v_off), comp_tx[i],
            reinterpret_cast<__half*>(comp_tx[i] + tx_fp8_data[i]), tx_n_grp[i]);
        CK_LAUNCH();
      }
      if (tx_head[i] > 0) {
        CK_CUDA(cudaMemcpyAsync(comp_tx[i] + tx_fp8_data[i] + tx_fp8_sc[i], src, tx_head[i],
                                cudaMemcpyDeviceToDevice, st));
      }
      if (tx_tail[i] > 0) {
        CK_CUDA(cudaMemcpyAsync(comp_tx[i] + tx_fp8_data[i] + tx_fp8_sc[i] + tx_head[i],
                                src + v_off + v_len, tx_tail[i], cudaMemcpyDeviceToDevice, st));
      }
    }

    // (4) 4-slot full-duplex Copy-Engine DMA loop over global_max_wire (zero-deadlock)
    const size_t chunk_bytes = (global_max_wire >= (8u << 20)) ? (2u << 20) : (1u << 20);
    int last_dp = -1;
    for (size_t off_c = 0; off_c < global_max_wire; off_c += chunk_bytes) {
      const uint64_t ds = ++dma_seq;
      const int dp = static_cast<int>(ds % kDmaSlots);
      const int next_dp = static_cast<int>((ds + 1u) % kDmaSlots);

      for (int i = 0; i < 2; ++i) {
        if (off_c < tx_wire[i]) {
          const size_t rem = tx_wire[i] - off_c;
          const size_t len_i = (rem < chunk_bytes) ? rem : chunk_bytes;
          CK_CUDA(cudaMemcpyAsync(shm_buf(my_isl, dp, my_pos, i), comp_tx[i] + off_c, len_i,
                                  cudaMemcpyDeviceToHost, st));
        }
      }
      if (h2d_used[next_dp]) {
        CK_CUDA(cudaStreamWaitEvent(st, ev_h2d[next_dp], 0));
      }
      k_a2a_barrier4<<<1, 32, 0, st>>>(shm_flags[dp][rank], shm_flags[dp][0], shm_flags[dp][1],
                                       shm_flags[dp][2], shm_flags[dp][3], ds);
      CK_LAUNCH();
      CK_CUDA(cudaEventRecord(ev_d2h[dp], st));

      CK_CUDA(cudaStreamWaitEvent(s_h2d, ev_d2h[dp], 0));
      for (int i = 0; i < 2; ++i) {
        if (off_c < rx_wire[i]) {
          const size_t rem = rx_wire[i] - off_c;
          const size_t len_i = (rem < chunk_bytes) ? rem : chunk_bytes;
          CK_CUDA(cudaMemcpyAsync(comp_rx[i] + off_c, shm_buf(other_isl, dp, i, my_pos),
                                  len_i, cudaMemcpyHostToDevice, s_h2d));
        }
      }
      CK_CUDA(cudaEventRecord(ev_h2d[dp], s_h2d));
      h2d_used[dp] = true;
      last_dp = dp;
    }

    // (5) Unpack received modality-aware quarters back to exact BF16 on st
    if (last_dp >= 0) {
      CK_CUDA(cudaStreamWaitEvent(st, ev_h2d[last_dp], 0));
    }
    for (int i = 0; i < 2; ++i) {
      uint8_t* dst = recv_r[i];
      const size_t v_off = rank_off[rx_r[i]];
      const size_t v_len = rank_len[rx_r[i]];
      if (rx_n_grp[i] > 0) {
        const int unpack_grid = static_cast<int>(
            std::min<int64_t>((rx_n_grp[i] + 7) / 8, 65535));
        k_sm80_fp8_to_bf16_grp128<<<unpack_grid, 256, 0, st>>>(
            comp_rx[i], reinterpret_cast<const __half*>(comp_rx[i] + rx_fp8_data[i]),
            reinterpret_cast<uint16_t*>(dst + v_off), rx_n_grp[i]);
        CK_LAUNCH();
      }
      if (rx_head[i] > 0) {
        CK_CUDA(cudaMemcpyAsync(dst, comp_rx[i] + rx_fp8_data[i] + rx_fp8_sc[i], rx_head[i],
                                cudaMemcpyDeviceToDevice, st));
      }
      if (rx_tail[i] > 0) {
        CK_CUDA(cudaMemcpyAsync(dst + v_off + v_len,
                                comp_rx[i] + rx_fp8_data[i] + rx_fp8_sc[i] + rx_head[i],
                                rx_tail[i], cudaMemcpyDeviceToDevice, st));
      }
    }

    // (6) Join intra-island NV12 P2P
    CK_CUDA(cudaStreamWaitEvent(st, ev_nvlink_done, 0));
  }

  void run_sync_fp8_mixed(const uint8_t* send, uint8_t* recv, size_t q_bytes,
                          const size_t rank_off[4], const size_t rank_len[4], int is_h2s,
                          cudaStream_t caller_st) {
    if (!ready_ok) {
      fprintf(stderr, "[magi2_sm80] run_sync_fp8_mixed called on unready A2A handle\n");
      std::abort();
    }
    if (q_bytes == 0) return;
    if (mixed_args_valid(q_bytes, rank_off, rank_len)) {
      ensure_comp_bufs(mixed_global_max_wire(q_bytes, rank_off, rank_len));
    }
    CK_CUDA(cudaEventRecord(ev_sync_in, caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_sync_in, 0));
    run_fp8_mixed(send, recv, q_bytes, rank_off, rank_len, is_h2s, s_comm);
    CK_CUDA(cudaEventRecord(ev_sync_done, s_comm));
    CK_CUDA(cudaStreamWaitEvent(caller_st, ev_sync_done, 0));
  }

  void run_async_fp8_mixed(const uint8_t* send, uint8_t* recv, size_t q_bytes,
                           const size_t rank_off[4], const size_t rank_len[4], int is_h2s,
                           cudaStream_t caller_st, int slot_id) {
    if (!ready_ok || slot_id < 0 || slot_id >= kAsyncSlots) {
      fprintf(stderr, "[magi2_sm80] run_async_fp8_mixed invalid slot=%d ready=%d\n", slot_id,
              static_cast<int>(ready_ok));
      std::abort();
    }
    const int slot = slot_id & 7;
    if (q_bytes == 0) {
      CK_CUDA(cudaEventRecord(ev_done[slot], caller_st));
      return;
    }
    if (mixed_args_valid(q_bytes, rank_off, rank_len)) {
      ensure_comp_bufs(mixed_global_max_wire(q_bytes, rank_off, rank_len));
    }
    CK_CUDA(cudaEventRecord(ev_in[slot], caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_in[slot], 0));
    run_fp8_mixed(send, recv, q_bytes, rank_off, rank_len, is_h2s, s_comm);
    CK_CUDA(cudaEventRecord(ev_done[slot], s_comm));
  }

  void run_sync_i8(const uint8_t* send, uint8_t* recv, size_t q_bytes, cudaStream_t caller_st) {
    if (!ready_ok) {
      fprintf(stderr, "[magi2_sm80] run_sync_i8 called on unready A2A handle\n");
      std::abort();
    }
    if (q_bytes == 0) return;
    if ((q_bytes & 255u) == 0) {
      const int64_t n_grp = static_cast<int64_t>(q_bytes >> 8);
      const size_t data_bytes = static_cast<size_t>(n_grp) * 128u;
      const size_t sc_bytes = ((static_cast<size_t>(n_grp) * sizeof(__half)) + 255u) & ~size_t(255u);
      ensure_comp_bufs(data_bytes + sc_bytes);
    }
    CK_CUDA(cudaEventRecord(ev_sync_in, caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_sync_in, 0));
    run_i8(send, recv, q_bytes, s_comm);
    CK_CUDA(cudaEventRecord(ev_sync_done, s_comm));
    CK_CUDA(cudaStreamWaitEvent(caller_st, ev_sync_done, 0));
  }

  void run_async_i8(const uint8_t* send, uint8_t* recv, size_t q_bytes,
                    cudaStream_t caller_st, int slot_id) {
    if (!ready_ok || slot_id < 0 || slot_id >= kAsyncSlots) {
      fprintf(stderr, "[magi2_sm80] run_async_i8 invalid slot=%d ready=%d\n", slot_id,
              static_cast<int>(ready_ok));
      std::abort();
    }
    const int slot = slot_id & 7;
    if (q_bytes == 0) {
      CK_CUDA(cudaEventRecord(ev_done[slot], caller_st));
      return;
    }
    if ((q_bytes & 255u) == 0) {
      const int64_t n_grp = static_cast<int64_t>(q_bytes >> 8);
      const size_t data_bytes = static_cast<size_t>(n_grp) * 128u;
      const size_t sc_bytes = ((static_cast<size_t>(n_grp) * sizeof(__half)) + 255u) & ~size_t(255u);
      ensure_comp_bufs(data_bytes + sc_bytes);
    }
    CK_CUDA(cudaEventRecord(ev_in[slot], caller_st));
    CK_CUDA(cudaStreamWaitEvent(s_comm, ev_in[slot], 0));
    run_i8(send, recv, q_bytes, s_comm);
    CK_CUDA(cudaEventRecord(ev_done[slot], s_comm));
  }

  void wait_async(cudaStream_t caller_st, int slot_id) {
    CK_CUDA(cudaStreamWaitEvent(caller_st, ev_done[slot_id & 7], 0));
  }

  void destroy() {
    DeviceGuard dg(dev);
    CK_CUDA(cudaDeviceSynchronize());
    for (int i = 0; i < 2; ++i) {
      if (comp_tx[i]) { CK_CUDA(cudaFree(comp_tx[i])); comp_tx[i] = nullptr; }
      if (comp_rx[i]) { CK_CUDA(cudaFree(comp_rx[i])); comp_rx[i] = nullptr; }
    }
    comp_cap = 0;
    if (ctrl) host_barrier();
    if (s_comm) { cudaStreamDestroy(s_comm); s_comm = nullptr; }
    if (s_h2d) { cudaStreamDestroy(s_h2d); s_h2d = nullptr; }
    if (s_nvlink) { cudaStreamDestroy(s_nvlink); s_nvlink = nullptr; }
    for (int s = 0; s < kAsyncSlots; ++s) {
      if (ev_in[s]) { cudaEventDestroy(ev_in[s]); ev_in[s] = nullptr; }
      if (ev_done[s]) { cudaEventDestroy(ev_done[s]); ev_done[s] = nullptr; }
    }
    if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
    if (ev_nvlink_done) { cudaEventDestroy(ev_nvlink_done); ev_nvlink_done = nullptr; }
    if (ev_sync_in) { cudaEventDestroy(ev_sync_in); ev_sync_in = nullptr; }
    if (ev_sync_done) { cudaEventDestroy(ev_sync_done); ev_sync_done = nullptr; }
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

// (2b) v0.3 Track C3a: FP8 E4M3 per-128-elem group pack / unpack
// 8 warps/CTA, 1 warp = 1 group of 128 elements (4 BF16 / 4 FP8 bytes per lane).
__global__ void __launch_bounds__(256) k_sm80_bf16_to_fp8_grp128(
    const uint16_t* __restrict__ In_bf16,
    uint8_t* __restrict__ Out_fp8,
    __half* __restrict__ Scales_f16,
    int64_t n_groups) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t grp = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_blk;
       grp < n_groups; grp += stride) {
    const uint2 v = reinterpret_cast<const uint2*>(In_bf16 + grp * 128)[lane];
    const float v0 = __uint_as_float(v.x << 16);
    const float v1 = __uint_as_float(v.x & 0xFFFF0000u);
    const float v2 = __uint_as_float(v.y << 16);
    const float v3 = __uint_as_float(v.y & 0xFFFF0000u);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc_f = fminf(fmaxf(amax, 1e-12f) / 448.0f, 65504.0f);
    const __half sc_h = __float2half_rn(sc_f);
    const float sc_dec = __half2float(sc_h);
    const float inv_sc = (sc_dec > 0.0f) ? (1.0f / sc_dec) : 0.0f;
    const uint32_t p = pack_u8x4(float_to_fp8_e4m3_rn(v0 * inv_sc),
                                 float_to_fp8_e4m3_rn(v1 * inv_sc),
                                 float_to_fp8_e4m3_rn(v2 * inv_sc),
                                 float_to_fp8_e4m3_rn(v3 * inv_sc));
    reinterpret_cast<uint32_t*>(Out_fp8 + grp * 128)[lane] = p;
    if (lane == 0) Scales_f16[grp] = sc_h;
  }
}

__global__ void __launch_bounds__(256) k_sm80_fp8_to_bf16_grp128(
    const uint8_t* __restrict__ In_fp8,
    const __half* __restrict__ Scales_f16,
    uint16_t* __restrict__ Out_bf16,
    int64_t n_groups) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t grp = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_blk;
       grp < n_groups; grp += stride) {
    const float sc = __half2float(__ldg(Scales_f16 + grp));
    const uint32_t p = reinterpret_cast<const uint32_t*>(In_fp8 + grp * 128)[lane];
    const float v0 = c_e4m3_lut[p & 0xFFu] * sc;
    const float v1 = c_e4m3_lut[(p >> 8) & 0xFFu] * sc;
    const float v2 = c_e4m3_lut[(p >> 16) & 0xFFu] * sc;
    const float v3 = c_e4m3_lut[(p >> 24) & 0xFFu] * sc;
    reinterpret_cast<uint2*>(Out_bf16 + grp * 128)[lane] =
        make_uint2(pack_bf16x2_rn(v0, v1), pack_bf16x2_rn(v2, v3));
  }
}

// (2b2) v0.5 Track E1: INT8 grp128 per-128-elem group pack / unpack
// 8 warps/CTA, 1 warp = 1 group of 128 elements (4 BF16 / 4 INT8 bytes per lane).
__global__ void __launch_bounds__(256) k_sm80_bf16_to_i8_grp128(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    __half* __restrict__ Scales_f16,
    int64_t n_groups) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t grp = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_blk;
       grp < n_groups; grp += stride) {
    const uint2 v = reinterpret_cast<const uint2*>(In_bf16 + grp * 128)[lane];
    const float v0 = __uint_as_float(v.x << 16);
    const float v1 = __uint_as_float(v.x & 0xFFFF0000u);
    const float v2 = __uint_as_float(v.y << 16);
    const float v3 = __uint_as_float(v.y & 0xFFFF0000u);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc_f = fminf(fmaxf(amax / 127.0f, 5.9604645e-8f), 65504.0f);
    const __half sc_h = __float2half_rn(sc_f);
    const float sc_dec = __half2float(sc_h);
    const float inv_sc = (sc_dec > 0.0f) ? (1.0f / sc_dec) : 0.0f;
    const uint32_t p = pack_s8x4(float_to_s8_rn(v0 * inv_sc),
                                 float_to_s8_rn(v1 * inv_sc),
                                 float_to_s8_rn(v2 * inv_sc),
                                 float_to_s8_rn(v3 * inv_sc));
    reinterpret_cast<uint32_t*>(Out_i8 + grp * 128)[lane] = p;
    if (lane == 0) Scales_f16[grp] = sc_h;
  }
}

__global__ void __launch_bounds__(256) k_sm80_i8_to_bf16_grp128(
    const int8_t* __restrict__ In_i8,
    const __half* __restrict__ Scales_f16,
    uint16_t* __restrict__ Out_bf16,
    int64_t n_groups) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
  for (int64_t grp = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_blk;
       grp < n_groups; grp += stride) {
    const float sc = __half2float(__ldg(Scales_f16 + grp));
    const uint32_t p = reinterpret_cast<const uint32_t*>(In_i8 + grp * 128)[lane];
    const float v0 = static_cast<float>(static_cast<int8_t>(p & 0xFFu)) * sc;
    const float v1 = static_cast<float>(static_cast<int8_t>((p >> 8) & 0xFFu)) * sc;
    const float v2 = static_cast<float>(static_cast<int8_t>((p >> 16) & 0xFFu)) * sc;
    const float v3 = static_cast<float>(static_cast<int8_t>((p >> 24) & 0xFFu)) * sc;
    reinterpret_cast<uint2*>(Out_bf16 + grp * 128)[lane] =
        make_uint2(pack_bf16x2_rn(v0, v1), pack_bf16x2_rn(v2, v3));
  }
}

// (2c) v0.3 Track C3b: zero-copy single-matrix W4A8 unpack (bit-exact with indexed src_e=0)
__global__ void __launch_bounds__(256, 2) k_sm80_unpack_w4a8_single(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ SR,
    const float* __restrict__ SC,
    const float* __restrict__ CB,
    uint16_t* __restrict__ Out,
    int N, int K_half, int N_groups) {
  __shared__ float s_cb[16];
  if (threadIdx.x < 16) s_cb[threadIdx.x] = CB[threadIdx.x];
  __syncthreads();

  const int packs_per_row = K_half >> 2;
  const int64_t total_packs = static_cast<int64_t>(N) * packs_per_row;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total_packs) return;

  const int64_t row = tid / packs_per_row;
  const int pk = static_cast<int>(tid - row * packs_per_row);
  const int64_t src_row = row;
  const int64_t dst_row = row;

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
  const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int num_groups = D >> 8;
  const int64_t total_warps = static_cast<int64_t>(M) * num_groups;
  if (warp_global >= total_warps) return;

  const int64_t row = warp_global / num_groups;
  const int g = static_cast<int>(warp_global - row * num_groups);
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
  static constexpr size_t kWsPerStream = 4u << 20;   // 4 MiB/stream = 16 MiB total
  static constexpr size_t kAuxWsBytes = 2u << 20;    // 2 MiB dedicated aux workspace (aux_s linear_g)
  static constexpr size_t kW4a16WsPerSlot = 16u << 20;  // 16 MiB/slot x 2 slots = 32 MiB total
  static constexpr size_t kW4a16WsBytes = 2u * kW4a16WsPerSlot;
  int dev = 0;
  cudaStream_t st[kStreams]{};
  cublasHandle_t handle[kStreams]{};
  cublasHandle_t aux_handle = nullptr;
  cublasHandle_t w4a16_handle[2]{};
  uint8_t* aux_ws = nullptr;
  uint8_t* w4a16_ws = nullptr;
  cudaStream_t w4a16_last_st[2]{};
  cudaEvent_t w4a16_ev[2]{};
  bool w4a16_used[2]{};
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_done[kStreams]{};
  uint8_t* workspace = nullptr;

  void init(int device_id) {
    dev = device_id;
    DeviceGuard dg(dev);
    CK_CUDA(cudaMalloc(&workspace, kStreams * kWsPerStream));
    CK_CUDA(cudaMalloc(&aux_ws, kAuxWsBytes));
    CK_CUDA(cudaMalloc(&w4a16_ws, kW4a16WsBytes));
    CK_CUDA(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
    for (int s = 0; s < kStreams; ++s) {
      CK_CUDA(cudaStreamCreateWithFlags(&st[s], cudaStreamNonBlocking));
      CK_CUDA(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));
      CK_CUBLAS(cublasCreate(&handle[s]));
      CK_CUBLAS(cublasSetStream(handle[s], st[s]));
      CK_CUBLAS(cublasSetWorkspace(handle[s], workspace + static_cast<size_t>(s) * kWsPerStream,
                                   kWsPerStream));
    }
    CK_CUBLAS(cublasCreate(&aux_handle));
    CK_CUBLAS(cublasSetWorkspace(aux_handle, aux_ws, kAuxWsBytes));
    for (int i = 0; i < 2; ++i) {
      CK_CUBLAS(cublasCreate(&w4a16_handle[i]));
      CK_CUBLAS(cublasSetWorkspace(w4a16_handle[i],
                                   w4a16_ws + static_cast<size_t>(i) * kW4a16WsPerSlot,
                                   kW4a16WsPerSlot));
      CK_CUDA(cudaEventCreateWithFlags(&w4a16_ev[i], cudaEventDisableTiming));
      w4a16_last_st[i] = nullptr;
      w4a16_used[i] = false;
    }
  }

  void run_grouped(const uint16_t* X, const uint16_t* W, uint16_t* Y,
                   const int32_t* h_counts, int num_experts, int N, int K,
                   cudaStream_t main_stream) {
    if (num_experts <= 0 || N <= 0 || K <= 0) return;
    // Compute exact row offsets, then LPT-sort active experts descending by m_e so largest experts
    // launch first and all 4 streams finish simultaneously (eliminates tail straggler!).
    struct Job { int e; int m; int64_t off; };
    Job jobs_stack[256];
    std::vector<Job> jobs_vec;
    Job* jobs = jobs_stack;
    if (num_experts > 256) {
      jobs_vec.resize(static_cast<size_t>(num_experts));
      jobs = jobs_vec.data();
    }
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

  int pick_w4a16_slot(cudaStream_t st) {
    if (w4a16_used[0] && w4a16_last_st[0] == st) return 0;
    if (w4a16_used[1] && w4a16_last_st[1] == st) return 1;
    if (!w4a16_used[0]) {
      w4a16_used[0] = true;
      w4a16_last_st[0] = st;
      return 0;
    }
    if (!w4a16_used[1]) {
      w4a16_used[1] = true;
      w4a16_last_st[1] = st;
      return 1;
    }
    CK_CUDA(cudaStreamWaitEvent(st, w4a16_ev[0], 0));
    w4a16_last_st[0] = st;
    return 0;
  }

  void destroy() {
    DeviceGuard dg(dev);
    CK_CUDA(cudaDeviceSynchronize());
    for (int s = 0; s < kStreams; ++s) {
      if (handle[s]) { cublasDestroy(handle[s]); handle[s] = nullptr; }
      if (ev_done[s]) { cudaEventDestroy(ev_done[s]); ev_done[s] = nullptr; }
      if (st[s]) { cudaStreamDestroy(st[s]); st[s] = nullptr; }
    }
    if (ev_start) { cudaEventDestroy(ev_start); ev_start = nullptr; }
    if (aux_handle) { cublasDestroy(aux_handle); aux_handle = nullptr; }
    for (int i = 0; i < 2; ++i) {
      if (w4a16_handle[i]) { cublasDestroy(w4a16_handle[i]); w4a16_handle[i] = nullptr; }
      if (w4a16_ev[i]) { cudaEventDestroy(w4a16_ev[i]); w4a16_ev[i] = nullptr; }
    }
    if (aux_ws) { cudaFree(aux_ws); aux_ws = nullptr; }
    if (w4a16_ws) { cudaFree(w4a16_ws); w4a16_ws = nullptr; }
    if (workspace) { cudaFree(workspace); workspace = nullptr; }
  }
};

__global__ void __launch_bounds__(256, 4) k_sm80_add_bias_f32(
    float* __restrict__ Out, const float* __restrict__ Bias, int64_t total, int N) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < total; idx += stride) {
    const int c = static_cast<int>(idx % N);
    Out[idx] += __ldg(Bias + c);
  }
}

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
  if (D == 512) {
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

// (5b) int32-indexed variants (identical to u4 kernels, convert index to int64_t for byte offset)
__global__ void __launch_bounds__(256, 4) k_sm80_gather_rows_i32(
    const uint16_t* __restrict__ Src,
    const int32_t* __restrict__ Idx,
    uint16_t* __restrict__ Dst,
    int M, int D) {
  const int packs = D >> 3;
  if (D == 512) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= M) return;
    const int pk = threadIdx.x & 63;
    const int64_t src_row = static_cast<int64_t>(__ldg(Idx + row));
    reinterpret_cast<uint4*>(Dst + static_cast<int64_t>(row) * 512)[pk] =
        reinterpret_cast<const uint4*>(Src + src_row * 512)[pk];
    return;
  }
  const int row = blockIdx.x;
  if (row >= M) return;
  const int64_t src_row = static_cast<int64_t>(__ldg(Idx + row));
  const uint4* s = reinterpret_cast<const uint4*>(Src + src_row * D);
  uint4* d = reinterpret_cast<uint4*>(Dst + static_cast<int64_t>(row) * D);
  for (int pk = threadIdx.x; pk < packs; pk += 256) d[pk] = s[pk];
}

__global__ void __launch_bounds__(256, 4) k_sm80_weighted_scatter_add_i32(
    const uint16_t* __restrict__ Src,
    const int32_t* __restrict__ Toks,
    const float* __restrict__ Wts,
    float* __restrict__ Dst,
    int M, int D, int64_t dst_row_stride) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int64_t tok = static_cast<int64_t>(__ldg(Toks + row));
  const float wt = __ldg(Wts + row);
  const uint16_t* sptr = Src + static_cast<int64_t>(row) * D;
  float* dptr = Dst + tok * dst_row_stride;
  for (int c = threadIdx.x; c < D; c += 256) {
    const float v = __uint_as_float(static_cast<uint32_t>(sptr[c]) << 16) * wt;
    atomicAdd(dptr + c, v);
  }
}

// (5c) Vectorized FP32 -> BF16 conversion (float4 -> uint2, scalar tail)
__global__ void __launch_bounds__(256, 4) k_sm80_f32_to_bf16_u4(
    const float* __restrict__ In,
    uint16_t* __restrict__ Out,
    int64_t n_elems) {
  const int64_t n_vec = n_elems >> 2;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = tid; i < n_vec; i += stride) {
    const float4 v = reinterpret_cast<const float4*>(In)[i];
    const uint32_t p0 = pack_bf16x2_rn(v.x, v.y);
    const uint32_t p1 = pack_bf16x2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(Out)[i] = make_uint2(p0, p1);
  }
  if (tid == 0) {
    for (int64_t i = n_vec << 2; i < n_elems; ++i) {
      const uint32_t p = pack_bf16x2_rn(In[i], 0.0f);
      Out[i] = static_cast<uint16_t>(p & 0xFFFFu);
    }
  }
}

// (5d) uint4 single-head S2H extract & H2S insert for MoE 4-head compute-comm pipeline
__global__ void __launch_bounds__(256, 4) k_sm80_moe_extract_head_s2h(
    const uint16_t* __restrict__ X_shd,
    uint16_t* __restrict__ Send_head,
    int s, int ws, int lH, int head_idx, int D) {
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(ws) * s * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int row = static_cast<int>(rem % s);
  const int r = static_cast<int>(rem / s);
  const int64_t src = (static_cast<int64_t>(row) * (ws * lH) + r * lH + head_idx) * packs + pk;
  reinterpret_cast<uint4*>(Send_head)[tid] = reinterpret_cast<const uint4*>(X_shd)[src];
}

__global__ void __launch_bounds__(256, 4) k_sm80_moe_insert_head_h2s(
    const uint16_t* __restrict__ Recv_head,
    uint16_t* __restrict__ Out_shd,
    int s, int ws, int lH, int head_idx, int D) {
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(ws) * s * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int row = static_cast<int>(rem % s);
  const int r = static_cast<int>(rem / s);
  const int64_t dst = (static_cast<int64_t>(row) * (ws * lH) + r * lH + head_idx) * packs + pk;
  reinterpret_cast<uint4*>(Out_shd)[dst] = reinterpret_cast<const uint4*>(Recv_head)[tid];
}

// (5e) Full-tensor uint4 S2H / H2S transpose
__global__ void __launch_bounds__(256, 4) k_sm80_transpose_s2h_u4(
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ Send,
    int s, int ws, int h_loc, int D) {
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(s) * ws * h_loc * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int lh = static_cast<int>(rem % h_loc); rem /= h_loc;
  const int row = static_cast<int>(rem % s);
  const int r = static_cast<int>(rem / s);
  const int64_t src = ((static_cast<int64_t>(row) * ws + r) * h_loc + lh) * packs + pk;
  reinterpret_cast<uint4*>(Send)[tid] = reinterpret_cast<const uint4*>(X)[src];
}

__global__ void __launch_bounds__(256, 4) k_sm80_transpose_h2s_u4(
    const uint16_t* __restrict__ Recv,
    uint16_t* __restrict__ Out,
    int s, int ws, int h_loc, int D) {
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(s) * ws * h_loc * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int lh = static_cast<int>(rem % h_loc); rem /= h_loc;
  const int row = static_cast<int>(rem % s);
  const int r = static_cast<int>(rem / s);
  const int64_t dst = ((static_cast<int64_t>(row) * ws + r) * h_loc + lh) * packs + pk;
  reinterpret_cast<uint4*>(Out)[dst] = reinterpret_cast<const uint4*>(Recv)[tid];
}

// (5f) Zero-spill E=256 2-pass counting-sort permute (SMEM-batched, 1 global atomic/bin/CTA)
__global__ void __launch_bounds__(256, 4) k_sm80_hist256_i64(
    const int64_t* __restrict__ Ids,
    int32_t* __restrict__ Counts,
    int64_t N) {
  __shared__ int32_t s_hist[256];
  const int tid = threadIdx.x;
  s_hist[tid] = 0;
  __syncthreads();
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; i < N; i += stride) {
    const int64_t e64 = __ldg(Ids + i);
    if (e64 >= 0 && e64 < 256) atomicAdd(&s_hist[static_cast<int>(e64)], 1);
  }
  __syncthreads();
  if (s_hist[tid]) atomicAdd(&Counts[tid], s_hist[tid]);
}

__global__ void __launch_bounds__(256, 4) k_sm80_prefix256(
    const int32_t* __restrict__ Counts,
    int32_t* __restrict__ Offsets) {
  __shared__ int32_t s_off[256];
  const int tid = threadIdx.x;
  const int32_t c = Counts[tid];
  s_off[tid] = c;
  __syncthreads();
#pragma unroll
  for (int offset = 1; offset < 256; offset <<= 1) {
    const int32_t v = (tid >= offset) ? s_off[tid - offset] : 0;
    __syncthreads();
    s_off[tid] += v;
    __syncthreads();
  }
  Offsets[tid] = s_off[tid] - c;
}

__global__ void __launch_bounds__(256, 4) k_sm80_scatter_perm256(
    const int64_t* __restrict__ Ids,
    const float* __restrict__ Probs,
    int32_t* __restrict__ Offsets,
    int32_t* __restrict__ SortedToks,
    float* __restrict__ SortedWts,
    int64_t N, int top_k) {
  __shared__ int32_t s_cnt[256];
  __shared__ int32_t s_base[256];
  const int tid = threadIdx.x;
  s_cnt[tid] = 0;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * 1024;
  const int64_t end = (base + 1024 < N) ? (base + 1024) : static_cast<int64_t>(N);
  __syncthreads();

  // Pass 1: CTA-local histogram over up to 1024 elements (4 per thread)
  for (int k = 0; k < 4; ++k) {
    const int64_t i = base + tid + k * 256;
    if (i < end) {
      const int64_t e64 = __ldg(Ids + i);
      if (e64 >= 0 && e64 < 256) atomicAdd(&s_cnt[static_cast<int>(e64)], 1);
    }
  }
  __syncthreads();

  // One global atomic per non-empty bin per CTA
  const int cnt = s_cnt[tid];
  s_base[tid] = (cnt > 0) ? atomicAdd(&Offsets[tid], cnt) : 0;
  __syncthreads();

  // Pass 2: scatter via fast shared-memory atomics
  for (int k = 0; k < 4; ++k) {
    const int64_t i = base + tid + k * 256;
    if (i < end) {
      const int64_t e64 = __ldg(Ids + i);
      if (e64 >= 0 && e64 < 256) {
        const int e = static_cast<int>(e64);
        const int pos = atomicAdd(&s_base[e], 1);
        const int32_t tok = (top_k == 8) ? static_cast<int32_t>(i >> 3)
                                         : static_cast<int32_t>(i / top_k);
        SortedToks[pos] = tok;
        SortedWts[pos] = __ldg(Probs + i);
      }
    }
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

// (6b) Zero-spill all-C++ mHC helpers
__device__ __forceinline__ float mhc_lo_f32(uint32_t w) {
  return __uint_as_float(w << 16);
}
__device__ __forceinline__ float mhc_hi_f32(uint32_t w) {
  return __uint_as_float(w & 0xFFFF0000u);
}
__device__ __forceinline__ float mhc_ld_bf16(const uint16_t* p) {
  return __uint_as_float(static_cast<uint32_t>(__ldg(p)) << 16);
}
__device__ __forceinline__ uint32_t mhc_mix2(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    float p0, float p1, float p2, float p3) {
  const float lo = p0 * mhc_lo_f32(a) + p1 * mhc_lo_f32(b) +
                   p2 * mhc_lo_f32(c) + p3 * mhc_lo_f32(d);
  const float hi = p0 * mhc_hi_f32(a) + p1 * mhc_hi_f32(b) +
                   p2 * mhc_hi_f32(c) + p3 * mhc_hi_f32(d);
  return pack_bf16x2_rn(lo, hi);
}
__device__ __forceinline__ uint4 mhc_mix4_from_streams(
    const uint4* sbase, int pk, int packs,
    float p0, float p1, float p2, float p3) {
  const uint4 v0 = sbase[pk];
  const uint4 v1 = sbase[packs + pk];
  const uint4 v2 = sbase[2 * packs + pk];
  const uint4 v3 = sbase[3 * packs + pk];
  return make_uint4(
      mhc_mix2(v0.x, v1.x, v2.x, v3.x, p0, p1, p2, p3),
      mhc_mix2(v0.y, v1.y, v2.y, v3.y, p0, p1, p2, p3),
      mhc_mix2(v0.z, v1.z, v2.z, v3.z, p0, p1, p2, p3),
      mhc_mix2(v0.w, v1.w, v2.w, v3.w, p0, p1, p2, p3));
}
__device__ __forceinline__ float mhc_ssq_u4(uint4 v) {
  float s = 0.0f;
  const float a0 = mhc_lo_f32(v.x), b0 = mhc_hi_f32(v.x);
  const float a1 = mhc_lo_f32(v.y), b1 = mhc_hi_f32(v.y);
  const float a2 = mhc_lo_f32(v.z), b2 = mhc_hi_f32(v.z);
  const float a3 = mhc_lo_f32(v.w), b3 = mhc_hi_f32(v.w);
  s = fmaf(a0, a0, s); s = fmaf(b0, b0, s);
  s = fmaf(a1, a1, s); s = fmaf(b1, b1, s);
  s = fmaf(a2, a2, s); s = fmaf(b2, b2, s);
  s = fmaf(a3, a3, s); s = fmaf(b3, b3, s);
  return s;
}
__device__ __forceinline__ uint4 mhc_scale_u4(uint4 v, const float* w, float rstd) {
  const float4 wf0 = __ldg(reinterpret_cast<const float4*>(w));
  const float4 wf1 = __ldg(reinterpret_cast<const float4*>(w + 4));
  const uint32_t o0 = pack_bf16x2_rn(mhc_lo_f32(v.x) * rstd * wf0.x,
                                     mhc_hi_f32(v.x) * rstd * wf0.y);
  const uint32_t o1 = pack_bf16x2_rn(mhc_lo_f32(v.y) * rstd * wf0.z,
                                     mhc_hi_f32(v.y) * rstd * wf0.w);
  const uint32_t o2 = pack_bf16x2_rn(mhc_lo_f32(v.z) * rstd * wf1.x,
                                     mhc_hi_f32(v.z) * rstd * wf1.y);
  const uint32_t o3 = pack_bf16x2_rn(mhc_lo_f32(v.w) * rstd * wf1.z,
                                     mhc_hi_f32(v.w) * rstd * wf1.w);
  return make_uint4(o0, o1, o2, o3);
}
__device__ __forceinline__ uint32_t mhc_post2(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t bo,
    float r0, float r1, float r2, float r3, float hp) {
  const float lo = r0 * mhc_lo_f32(s0) + r1 * mhc_lo_f32(s1) +
                   r2 * mhc_lo_f32(s2) + r3 * mhc_lo_f32(s3) + hp * mhc_lo_f32(bo);
  const float hi = r0 * mhc_hi_f32(s0) + r1 * mhc_hi_f32(s1) +
                   r2 * mhc_hi_f32(s2) + r3 * mhc_hi_f32(s3) + hp * mhc_hi_f32(bo);
  return pack_bf16x2_rn(lo, hi);
}
__device__ __forceinline__ void mhc_row_softmax_eps(
    float r0, float r1, float r2, float r3, float eps,
    float& o0, float& o1, float& o2, float& o3) {
  const float mx = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
  o0 = expf(r0 - mx);
  o1 = expf(r1 - mx);
  o2 = expf(r2 - mx);
  o3 = expf(r3 - mx);
  const float s = o0 + o1 + o2 + o3;
  o0 = o0 / s + eps;
  o1 = o1 / s + eps;
  o2 = o2 / s + eps;
  o3 = o3 / s + eps;
}

// Exact 1-to-1 port of Triton _mhc_sinkhorn20_logits_n4_kernel (explicit scalars, zero spills)
__global__ void __launch_bounds__(128, 4) k_sm80_mhc_sinkhorn20_n4(
    const float* __restrict__ H,
    uint16_t* __restrict__ PreW,
    uint16_t* __restrict__ PostW,
    uint16_t* __restrict__ Res,
    int T, float eps) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const int64_t base = static_cast<int64_t>(t) * 24;

  const float p0 = 1.0f / (1.0f + expf(-H[base + 0]));
  const float p1 = 1.0f / (1.0f + expf(-H[base + 1]));
  const float p2 = 1.0f / (1.0f + expf(-H[base + 2]));
  const float p3 = 1.0f / (1.0f + expf(-H[base + 3]));
  const float q0 = 2.0f / (1.0f + expf(-H[base + 4]));
  const float q1 = 2.0f / (1.0f + expf(-H[base + 5]));
  const float q2 = 2.0f / (1.0f + expf(-H[base + 6]));
  const float q3 = 2.0f / (1.0f + expf(-H[base + 7]));

  reinterpret_cast<uint2*>(PreW)[t] =
      make_uint2(pack_bf16x2_rn(p0, p1), pack_bf16x2_rn(p2, p3));
  reinterpret_cast<uint2*>(PostW)[t] =
      make_uint2(pack_bf16x2_rn(q0, q1), pack_bf16x2_rn(q2, q3));

  float m00, m01, m02, m03;
  float m10, m11, m12, m13;
  float m20, m21, m22, m23;
  float m30, m31, m32, m33;
  mhc_row_softmax_eps(H[base + 8], H[base + 9], H[base + 10], H[base + 11], eps,
                      m00, m01, m02, m03);
  mhc_row_softmax_eps(H[base + 12], H[base + 13], H[base + 14], H[base + 15], eps,
                      m10, m11, m12, m13);
  mhc_row_softmax_eps(H[base + 16], H[base + 17], H[base + 18], H[base + 19], eps,
                      m20, m21, m22, m23);
  mhc_row_softmax_eps(H[base + 20], H[base + 21], H[base + 22], H[base + 23], eps,
                      m30, m31, m32, m33);

#pragma unroll
  for (int it = 0; it < 20; ++it) {
    // Column normalize (dim=-2)
    const float c0 = m00 + m10 + m20 + m30 + eps;
    const float c1 = m01 + m11 + m21 + m31 + eps;
    const float c2 = m02 + m12 + m22 + m32 + eps;
    const float c3 = m03 + m13 + m23 + m33 + eps;
    m00 = m00 / c0; m10 = m10 / c0; m20 = m20 / c0; m30 = m30 / c0;
    m01 = m01 / c1; m11 = m11 / c1; m21 = m21 / c1; m31 = m31 / c1;
    m02 = m02 / c2; m12 = m12 / c2; m22 = m22 / c2; m32 = m32 / c2;
    m03 = m03 / c3; m13 = m13 / c3; m23 = m23 / c3; m33 = m33 / c3;

    // Row normalize (dim=-1)
    const float rs0 = m00 + m01 + m02 + m03 + eps;
    const float rs1 = m10 + m11 + m12 + m13 + eps;
    const float rs2 = m20 + m21 + m22 + m23 + eps;
    const float rs3 = m30 + m31 + m32 + m33 + eps;
    m00 = m00 / rs0; m01 = m01 / rs0; m02 = m02 / rs0; m03 = m03 / rs0;
    m10 = m10 / rs1; m11 = m11 / rs1; m12 = m12 / rs1; m13 = m13 / rs1;
    m20 = m20 / rs2; m21 = m21 / rs2; m22 = m22 / rs2; m23 = m23 / rs2;
    m30 = m30 / rs3; m31 = m31 / rs3; m32 = m32 / rs3; m33 = m33 / rs3;
  }

  uint4* rp = reinterpret_cast<uint4*>(Res + static_cast<int64_t>(t) * 16);
  rp[0] = make_uint4(pack_bf16x2_rn(m00, m01), pack_bf16x2_rn(m02, m03),
                     pack_bf16x2_rn(m10, m11), pack_bf16x2_rn(m12, m13));
  rp[1] = make_uint4(pack_bf16x2_rn(m20, m21), pack_bf16x2_rn(m22, m23),
                     pack_bf16x2_rn(m30, m31), pack_bf16x2_rn(m32, m33));
}

// mixed[t, c] = sum_{i=0..3} pre_w[t, i] * s[t, i, c]
__global__ void __launch_bounds__(256, 4) k_sm80_mhc_pre_mix_n4(
    const uint16_t* __restrict__ S,
    const uint16_t* __restrict__ PreW,
    uint16_t* __restrict__ Out,
    int T, int C) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int packs = C >> 3;
  const int pk = blockIdx.y * 256 + threadIdx.x;
  if (pk >= packs) return;
  const uint2 pw = reinterpret_cast<const uint2*>(PreW)[t];
  const float p0 = mhc_lo_f32(pw.x);
  const float p1 = mhc_hi_f32(pw.x);
  const float p2 = mhc_lo_f32(pw.y);
  const float p3 = mhc_hi_f32(pw.y);
  const uint4* sbase = reinterpret_cast<const uint4*>(S + static_cast<int64_t>(t) * (4 * C));
  reinterpret_cast<uint4*>(Out + static_cast<int64_t>(t) * C)[pk] =
      mhc_mix4_from_streams(sbase, pk, packs, p0, p1, p2, p3);
}

// Fused pre-mix (bf16-rounded) + RMSNorm (C==6144 register-cached fast path + generic fallback)
__global__ void __launch_bounds__(256, 4) k_sm80_mhc_pre_mix_rmsnorm_n4(
    const uint16_t* __restrict__ S,
    const uint16_t* __restrict__ PreW,
    const float* __restrict__ RmsW,
    uint16_t* __restrict__ Out,
    int T, int C, int s0, int s1, int num_mod, float eps) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  int mod = (num_mod <= 1) ? 0 : ((t < s0) ? 0 : ((t < s0 + s1) ? 1 : 2));
  if (num_mod > 0 && mod >= num_mod) mod = num_mod - 1;
  const uint2 pw = reinterpret_cast<const uint2*>(PreW)[t];
  const float p0 = mhc_lo_f32(pw.x);
  const float p1 = mhc_hi_f32(pw.x);
  const float p2 = mhc_lo_f32(pw.y);
  const float p3 = mhc_hi_f32(pw.y);
  const uint4* sbase = reinterpret_cast<const uint4*>(S + static_cast<int64_t>(t) * (4 * C));
  const int packs = C >> 3;

  __shared__ float s_w[8];
  uint4 vx[3];
  float ssq = 0.0f;
  if (C == 6144) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int pk = tid + i * 256;
      vx[i] = mhc_mix4_from_streams(sbase, pk, 768, p0, p1, p2, p3);
      ssq += mhc_ssq_u4(vx[i]);
    }
  } else {
    for (int pk = tid; pk < packs; pk += 256) {
      const uint4 m = mhc_mix4_from_streams(sbase, pk, packs, p0, p1, p2, p3);
      ssq += mhc_ssq_u4(m);
    }
  }

  ssq += __shfl_xor_sync(0xffffffffu, ssq, 16);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 8);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 4);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
  ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
  if ((tid & 31) == 0) s_w[tid >> 5] = ssq;
  __syncthreads();
  float tot = (tid < 8) ? s_w[tid] : 0.0f;
  tot += __shfl_xor_sync(0xffffffffu, tot, 4);
  tot += __shfl_xor_sync(0xffffffffu, tot, 2);
  tot += __shfl_xor_sync(0xffffffffu, tot, 1);
  if (tid == 0) s_w[0] = rsqrtf(tot / static_cast<float>(C) + eps);
  __syncthreads();
  const float rstd = s_w[0];

  const float* w_mod = RmsW + static_cast<int64_t>(mod) * C;
  uint4* o_row = reinterpret_cast<uint4*>(Out + static_cast<int64_t>(t) * C);
  if (C == 6144) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int pk = tid + i * 256;
      o_row[pk] = mhc_scale_u4(vx[i], w_mod + (pk << 3), rstd);
    }
  } else {
    for (int pk = tid; pk < packs; pk += 256) {
      const uint4 m = mhc_mix4_from_streams(sbase, pk, packs, p0, p1, p2, p3);
      o_row[pk] = mhc_scale_u4(m, w_mod + (pk << 3), rstd);
    }
  }
}

// In-place mHC post: OutS[t, i, c] = sum_j Res[t, i, j] * S[t, j, c] + PostW[t, i] * BO[t, c]
__global__ void __launch_bounds__(256, 2) k_sm80_mhc_post_n4_inplace(
    uint16_t* __restrict__ S_inout,
    const uint16_t* __restrict__ BranchOut,
    const uint16_t* __restrict__ PostW,
    const uint16_t* __restrict__ Res,
    int T, int C) {
  const int t = blockIdx.x;
  if (t >= T) return;
  const int packs = C >> 3;
  const int pk = blockIdx.y * 256 + threadIdx.x;
  if (pk >= packs) return;

  uint4* sbase = reinterpret_cast<uint4*>(S_inout + static_cast<int64_t>(t) * (4 * C));
  const uint4* bbase = reinterpret_cast<const uint4*>(BranchOut + static_cast<int64_t>(t) * C);
  const uint4 s0 = sbase[pk];
  const uint4 s1 = sbase[packs + pk];
  const uint4 s2 = sbase[2 * packs + pk];
  const uint4 s3 = sbase[3 * packs + pk];
  const uint4 bo = bbase[pk];

  const uint2 pw = reinterpret_cast<const uint2*>(PostW)[t];
  const float hp0 = mhc_lo_f32(pw.x);
  const float hp1 = mhc_hi_f32(pw.x);
  const float hp2 = mhc_lo_f32(pw.y);
  const float hp3 = mhc_hi_f32(pw.y);
  const int64_t b16 = static_cast<int64_t>(t) * 16;

  {
    const float r0 = mhc_ld_bf16(Res + b16 + 0);
    const float r1 = mhc_ld_bf16(Res + b16 + 1);
    const float r2 = mhc_ld_bf16(Res + b16 + 2);
    const float r3 = mhc_ld_bf16(Res + b16 + 3);
    sbase[pk] = make_uint4(
        mhc_post2(s0.x, s1.x, s2.x, s3.x, bo.x, r0, r1, r2, r3, hp0),
        mhc_post2(s0.y, s1.y, s2.y, s3.y, bo.y, r0, r1, r2, r3, hp0),
        mhc_post2(s0.z, s1.z, s2.z, s3.z, bo.z, r0, r1, r2, r3, hp0),
        mhc_post2(s0.w, s1.w, s2.w, s3.w, bo.w, r0, r1, r2, r3, hp0));
  }
  {
    const float r0 = mhc_ld_bf16(Res + b16 + 4);
    const float r1 = mhc_ld_bf16(Res + b16 + 5);
    const float r2 = mhc_ld_bf16(Res + b16 + 6);
    const float r3 = mhc_ld_bf16(Res + b16 + 7);
    sbase[packs + pk] = make_uint4(
        mhc_post2(s0.x, s1.x, s2.x, s3.x, bo.x, r0, r1, r2, r3, hp1),
        mhc_post2(s0.y, s1.y, s2.y, s3.y, bo.y, r0, r1, r2, r3, hp1),
        mhc_post2(s0.z, s1.z, s2.z, s3.z, bo.z, r0, r1, r2, r3, hp1),
        mhc_post2(s0.w, s1.w, s2.w, s3.w, bo.w, r0, r1, r2, r3, hp1));
  }
  {
    const float r0 = mhc_ld_bf16(Res + b16 + 8);
    const float r1 = mhc_ld_bf16(Res + b16 + 9);
    const float r2 = mhc_ld_bf16(Res + b16 + 10);
    const float r3 = mhc_ld_bf16(Res + b16 + 11);
    sbase[2 * packs + pk] = make_uint4(
        mhc_post2(s0.x, s1.x, s2.x, s3.x, bo.x, r0, r1, r2, r3, hp2),
        mhc_post2(s0.y, s1.y, s2.y, s3.y, bo.y, r0, r1, r2, r3, hp2),
        mhc_post2(s0.z, s1.z, s2.z, s3.z, bo.z, r0, r1, r2, r3, hp2),
        mhc_post2(s0.w, s1.w, s2.w, s3.w, bo.w, r0, r1, r2, r3, hp2));
  }
  {
    const float r0 = mhc_ld_bf16(Res + b16 + 12);
    const float r1 = mhc_ld_bf16(Res + b16 + 13);
    const float r2 = mhc_ld_bf16(Res + b16 + 14);
    const float r3 = mhc_ld_bf16(Res + b16 + 15);
    sbase[3 * packs + pk] = make_uint4(
        mhc_post2(s0.x, s1.x, s2.x, s3.x, bo.x, r0, r1, r2, r3, hp3),
        mhc_post2(s0.y, s1.y, s2.y, s3.y, bo.y, r0, r1, r2, r3, hp3),
        mhc_post2(s0.z, s1.z, s2.z, s3.z, bo.z, r0, r1, r2, r3, hp3),
        mhc_post2(s0.w, s1.w, s2.w, s3.w, bo.w, r0, r1, r2, r3, hp3));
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
  int mod = (num_mod <= 1) ? 0 : ((row < s0) ? 0 : ((row < s0 + s1) ? 1 : 2));
  if (num_mod > 0 && mod >= num_mod) mod = num_mod - 1;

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
  int mod = (num_mod <= 1) ? 0 : ((row < s0) ? 0 : ((row < s0 + s1) ? 1 : 2));
  if (num_mod > 0 && mod >= num_mod) mod = num_mod - 1;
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
  int mod = (num_mod <= 1) ? 0 : ((src_row < s0) ? 0 : ((src_row < s0 + s1) ? 1 : 2));
  if (num_mod > 0 && mod >= num_mod) mod = num_mod - 1;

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

// (7d2) Fused strided QKV [rows, (4*hq + 8*hkv)*128] -> Send [4, rows, q_cnt + 2*kv_cnt, 128]
// Performs Q/K modality RMSNorm + inv_perm + RoPE and V inv_perm in ONE zero-copy kernel!
__global__ void __launch_bounds__(256, 4) k_sm80_qkv_norm_rope_pack_s2h_chunk(
    const uint16_t* __restrict__ QKV,
    const float* __restrict__ Qw,
    const float* __restrict__ Kw,
    const int64_t* __restrict__ InvPerm,
    const float* __restrict__ Rope,
    uint16_t* __restrict__ Send,
    int rows, int hq, int hkv,
    int q_lo, int q_cnt, int kv_lo, int kv_cnt,
    int rope_dim, int s0, int s1, int num_mod,
    float q_eps, float k_eps) {
  __shared__ float s_v[8][128];  // 4 KiB total!
  const int h_chunk = q_cnt + 2 * kv_cnt;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_blk;
  const int64_t total_warps = static_cast<int64_t>(4) * rows * h_chunk;
  if (warp_global >= total_warps) return;

  int64_t rem = warp_global;
  const int lh = static_cast<int>(rem % h_chunk); rem /= h_chunk;
  const int out_row = static_cast<int>(rem % rows);
  const int r = static_cast<int>(rem / rows);

  const int64_t src_row = __ldg(InvPerm + out_row);
  int mod = (num_mod <= 1) ? 0 : ((src_row < s0) ? 0 : ((src_row < s0 + s1) ? 1 : 2));
  if (num_mod > 0 && mod >= num_mod) mod = num_mod - 1;
  const int64_t row_stride = static_cast<int64_t>(4 * hq + 8 * hkv) * 128;
  const int64_t base_row = src_row * row_stride;
  const int64_t out_base = ((static_cast<int64_t>(r) * rows + out_row) * h_chunk + lh) * 128;

  if (lh >= q_cnt + kv_cnt) {
    // V head: direct uint2 load & store (no norm, no RoPE!)
    const int vh = lh - q_cnt - kv_cnt;
    const int v_head = r * hkv + kv_lo + vh;
    const int64_t src_off = base_row + static_cast<int64_t>(4 * hq + 4 * hkv + v_head) * 128;
    const uint2 v = reinterpret_cast<const uint2*>(QKV + src_off)[lane];
    reinterpret_cast<uint2*>(Send + out_base)[lane] = v;
    return;
  }

  const bool is_q = (lh < q_cnt);
  const int64_t head_off = is_q
      ? static_cast<int64_t>(r * hq + q_lo + lh) * 128
      : static_cast<int64_t>(4 * hq + r * hkv + kv_lo + (lh - q_cnt)) * 128;
  const float* w_mod = (is_q ? Qw : Kw) + static_cast<int64_t>(mod) * 128;
  const float eps = is_q ? q_eps : k_eps;

  const uint2 v = reinterpret_cast<const uint2*>(QKV + base_row + head_off)[lane];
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

  const float4 wf = __ldg(reinterpret_cast<const float4*>(w_mod + lane * 4));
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

  const uint32_t o0 = pack_bf16x2_rn(sv[lane * 4 + 0], sv[lane * 4 + 1]);
  const uint32_t o1 = pack_bf16x2_rn(sv[lane * 4 + 2], sv[lane * 4 + 3]);
  reinterpret_cast<uint2*>(Send + out_base)[lane] = make_uint2(o0, o1);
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

// (7h2) Chunked H2S perm + sigmoid gate: Recv_chunk [ws, s, h_cnt, D] ->
// writes heads [rk*h_loc_tot + h_lo .. +h_cnt) in Out [s, ws*h_loc_tot, D]
__global__ void __launch_bounds__(256, 4) k_sm80_h2s_perm_sigmoid_gate_chunk(
    const uint16_t* __restrict__ Recv_chunk,
    const int64_t* __restrict__ Perm,
    const float* __restrict__ Gate,
    uint16_t* __restrict__ Out,
    int s, int ws, int h_loc_tot, int h_lo, int h_cnt, int D) {
  const int H = ws * h_loc_tot;
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(s) * ws * h_cnt * packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  int64_t rem = tid;
  const int pk = static_cast<int>(rem % packs); rem /= packs;
  const int lh = static_cast<int>(rem % h_cnt); rem /= h_cnt;
  const int r = static_cast<int>(rem % s);
  const int rk = static_cast<int>(rem / s);

  const int h = rk * h_loc_tot + h_lo + lh;
  const int64_t src_row = __ldg(Perm + r);
  const float g_val = __ldg(Gate + static_cast<int64_t>(r) * H + h);
  const float sc = 1.0f / (1.0f + __expf(-g_val));

  const int64_t src = ((static_cast<int64_t>(rk) * s + src_row) * h_cnt + lh) * packs + pk;
  const int64_t dst = (static_cast<int64_t>(r) * H + h) * packs + pk;
  const uint4 v = reinterpret_cast<const uint4*>(Recv_chunk)[src];
  const uint32_t o0 = pack_bf16x2_rn(__uint_as_float(v.x << 16) * sc,
                                     __uint_as_float(v.x & 0xFFFF0000u) * sc);
  const uint32_t o1 = pack_bf16x2_rn(__uint_as_float(v.y << 16) * sc,
                                     __uint_as_float(v.y & 0xFFFF0000u) * sc);
  const uint32_t o2 = pack_bf16x2_rn(__uint_as_float(v.z << 16) * sc,
                                     __uint_as_float(v.z & 0xFFFF0000u) * sc);
  const uint32_t o3 = pack_bf16x2_rn(__uint_as_float(v.w << 16) * sc,
                                     __uint_as_float(v.w & 0xFFFF0000u) * sc);
  reinterpret_cast<uint4*>(Out)[dst] = make_uint4(o0, o1, o2, o3);
}

// (7h2s) v0.5 Track E1: Strided chunked H2S perm + sigmoid gate separating Gate head stride
// (gate_h_loc_tot) from Out head stride (out_h_loc_tot) for zero-copy tail-split linear_proj.
__global__ void __launch_bounds__(256, 4) k_sm80_h2s_perm_sigmoid_gate_chunk_strided(
    const uint16_t* __restrict__ Recv_chunk,
    const int64_t* __restrict__ Perm,
    const float* __restrict__ Gate,
    uint16_t* __restrict__ Out,
    int s, int ws, int gate_h_loc_tot, int gate_h_lo, int out_h_loc_tot, int out_h_lo,
    int h_cnt, int D) {
  const int H_gate = ws * gate_h_loc_tot;
  const int H_out = ws * out_h_loc_tot;
  const int packs = D >> 3;
  const int64_t total = static_cast<int64_t>(s) * ws * h_cnt * packs;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       tid < total; tid += stride) {
    int64_t rem = tid;
    const int pk = static_cast<int>(rem % packs); rem /= packs;
    const int lh = static_cast<int>(rem % h_cnt); rem /= h_cnt;
    const int r = static_cast<int>(rem % s);
    const int rk = static_cast<int>(rem / s);

    const int gate_h = rk * gate_h_loc_tot + gate_h_lo + lh;
    const int out_h = rk * out_h_loc_tot + out_h_lo + lh;
    const int64_t src_row = __ldg(Perm + r);
    const float g_val = __ldg(Gate + static_cast<int64_t>(r) * H_gate + gate_h);
    const float sc = 1.0f / (1.0f + __expf(-g_val));

    const int64_t src = ((static_cast<int64_t>(rk) * s + src_row) * h_cnt + lh) * packs + pk;
    const int64_t dst = (static_cast<int64_t>(r) * H_out + out_h) * packs + pk;
    const uint4 v = reinterpret_cast<const uint4*>(Recv_chunk)[src];
    const uint32_t o0 = pack_bf16x2_rn(__uint_as_float(v.x << 16) * sc,
                                       __uint_as_float(v.x & 0xFFFF0000u) * sc);
    const uint32_t o1 = pack_bf16x2_rn(__uint_as_float(v.y << 16) * sc,
                                       __uint_as_float(v.y & 0xFFFF0000u) * sc);
    const uint32_t o2 = pack_bf16x2_rn(__uint_as_float(v.z << 16) * sc,
                                       __uint_as_float(v.z & 0xFFFF0000u) * sc);
    const uint32_t o3 = pack_bf16x2_rn(__uint_as_float(v.w << 16) * sc,
                                       __uint_as_float(v.w & 0xFFFF0000u) * sc);
    reinterpret_cast<uint4*>(Out)[dst] = make_uint4(o0, o1, o2, o3);
  }
}

// =========================================================================
// 8. Exact FP32 MoE Router: 1-warp zero-spill top-8 epilogue (E == 128 / E == 256)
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
      if (win_j == 0) { win_sc = sc0; bi0 = -__int_as_float(0x7f800000u); }
      else if (win_j == 1) { win_sc = sc1; bi1 = -__int_as_float(0x7f800000u); }
      else if (win_j == 2) { win_sc = sc2; bi2 = -__int_as_float(0x7f800000u); }
      else if (win_j == 3) { win_sc = sc3; bi3 = -__int_as_float(0x7f800000u); }
      else if (win_j == 4) { win_sc = sc4; bi4 = -__int_as_float(0x7f800000u); }
      else if (win_j == 5) { win_sc = sc5; bi5 = -__int_as_float(0x7f800000u); }
      else if (win_j == 6) { win_sc = sc6; bi6 = -__int_as_float(0x7f800000u); }
      else { win_sc = sc7; bi7 = -__int_as_float(0x7f800000u); }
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
      if (win_j == 0) { win_sc = sc[0]; bi[0] = -__int_as_float(0x7f800000u); }
      else if (win_j == 1) { win_sc = sc[1]; bi[1] = -__int_as_float(0x7f800000u); }
      else if (win_j == 2) { win_sc = sc[2]; bi[2] = -__int_as_float(0x7f800000u); }
      else { win_sc = sc[3]; bi[3] = -__int_as_float(0x7f800000u); }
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

// =========================================================================
// 10. v0.3 Track C4b: INT8 VRAM First-Block Cache & TaylorSeer 2nd-Order Residuals
// =========================================================================

__device__ __forceinline__ void cache_bf16x8_to_f32(
    uint4 v, float& f0, float& f1, float& f2, float& f3,
    float& f4, float& f5, float& f6, float& f7) {
  f0 = mhc_lo_f32(v.x); f1 = mhc_hi_f32(v.x);
  f2 = mhc_lo_f32(v.y); f3 = mhc_hi_f32(v.y);
  f4 = mhc_lo_f32(v.z); f5 = mhc_hi_f32(v.z);
  f6 = mhc_lo_f32(v.w); f7 = mhc_hi_f32(v.w);
}

__device__ __forceinline__ float cache_i8_byte_f32(uint32_t p, int sh) {
  return static_cast<float>(static_cast<int8_t>((p >> sh) & 0xFFu));
}

__device__ __forceinline__ uint2 cache_pack_s8x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7,
    float inv_sc) {
  return make_uint2(
      pack_s8x4(float_to_s8_rn(f0 * inv_sc), float_to_s8_rn(f1 * inv_sc),
                float_to_s8_rn(f2 * inv_sc), float_to_s8_rn(f3 * inv_sc)),
      pack_s8x4(float_to_s8_rn(f4 * inv_sc), float_to_s8_rn(f5 * inv_sc),
                float_to_s8_rn(f6 * inv_sc), float_to_s8_rn(f7 * inv_sc)));
}

// Row-wise symmetric INT8 quantization: scale = amax / 127, uint4 -> uint2 vectorized.
__global__ void __launch_bounds__(256) k_sm80_cache_quant_bf16_to_i8(
    const uint16_t* __restrict__ In_bf16,
    int8_t* __restrict__ Out_i8,
    float* __restrict__ Scales_f32,
    int rows, int D) {
  __shared__ float s_max[8];
  const int tid = threadIdx.x;
  const int packs = D >> 3;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const uint4* x_row = reinterpret_cast<const uint4*>(In_bf16 + static_cast<int64_t>(row) * D);
    float rmax = 0.0f;
    for (int pk = tid; pk < packs; pk += 256) {
      float f0, f1, f2, f3, f4, f5, f6, f7;
      cache_bf16x8_to_f32(x_row[pk], f0, f1, f2, f3, f4, f5, f6, f7);
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }
    if ((tid & 31) == 0) s_max[tid >> 5] = rmax;
    __syncthreads();
    float tot = (tid < 8) ? s_max[tid] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
    }
    if (tid == 0) s_max[0] = fmaxf(tot, 1e-12f);
    __syncthreads();
    const float denom = s_max[0];
    const float inv_sc = 127.0f / denom;
    uint2* o_row = reinterpret_cast<uint2*>(Out_i8 + static_cast<int64_t>(row) * D);
    for (int pk = tid; pk < packs; pk += 256) {
      float f0, f1, f2, f3, f4, f5, f6, f7;
      cache_bf16x8_to_f32(x_row[pk], f0, f1, f2, f3, f4, f5, f6, f7);
      o_row[pk] = cache_pack_s8x8(f0, f1, f2, f3, f4, f5, f6, f7, inv_sc);
    }
    if (tid == 0) Scales_f32[row] = denom / 127.0f;
    __syncthreads();
  }
}

// L1 relative error of a cached INT8 first block: sum(|Cur - dequant(Prev)|), sum(|dequant(Prev)|).
__global__ void __launch_bounds__(256) k_sm80_cache_rel_l1_i8(
    const uint16_t* __restrict__ Cur_bf16,
    const int8_t* __restrict__ Prev_i8,
    const float* __restrict__ Prev_scales,
    double* __restrict__ Out_num_den_f64,
    int r0, int r1, int D) {
  __shared__ double s_num[8], s_den[8];
  const int tid = threadIdx.x;
  const int packs = D >> 3;
  double num_acc = 0.0, den_acc = 0.0;
  for (int row = r0 + static_cast<int>(blockIdx.x); row < r1; row += gridDim.x) {
    const float sc = __ldg(Prev_scales + row);
    const uint4* c_row = reinterpret_cast<const uint4*>(Cur_bf16 + static_cast<int64_t>(row) * D);
    const uint2* p_row = reinterpret_cast<const uint2*>(Prev_i8 + static_cast<int64_t>(row) * D);
    for (int pk = tid; pk < packs; pk += 256) {
      float f0, f1, f2, f3, f4, f5, f6, f7;
      cache_bf16x8_to_f32(c_row[pk], f0, f1, f2, f3, f4, f5, f6, f7);
      const uint2 pv = p_row[pk];
      const float q0 = cache_i8_byte_f32(pv.x, 0) * sc;
      const float q1 = cache_i8_byte_f32(pv.x, 8) * sc;
      const float q2 = cache_i8_byte_f32(pv.x, 16) * sc;
      const float q3 = cache_i8_byte_f32(pv.x, 24) * sc;
      const float q4 = cache_i8_byte_f32(pv.y, 0) * sc;
      const float q5 = cache_i8_byte_f32(pv.y, 8) * sc;
      const float q6 = cache_i8_byte_f32(pv.y, 16) * sc;
      const float q7 = cache_i8_byte_f32(pv.y, 24) * sc;
      num_acc += fabs(f0 - q0) + fabs(f1 - q1) + fabs(f2 - q2) + fabs(f3 - q3) +
                 fabs(f4 - q4) + fabs(f5 - q5) + fabs(f6 - q6) + fabs(f7 - q7);
      den_acc += fabs(q0) + fabs(q1) + fabs(q2) + fabs(q3) +
                 fabs(q4) + fabs(q5) + fabs(q6) + fabs(q7);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    num_acc += __shfl_xor_sync(0xffffffffu, num_acc, off);
    den_acc += __shfl_xor_sync(0xffffffffu, den_acc, off);
  }
  if ((tid & 31) == 0) { s_num[tid >> 5] = num_acc; s_den[tid >> 5] = den_acc; }
  __syncthreads();
  double num = (tid < 8) ? s_num[tid] : 0.0;
  double den = (tid < 8) ? s_den[tid] : 0.0;
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    num += __shfl_xor_sync(0xffffffffu, num, off);
    den += __shfl_xor_sync(0xffffffffu, den, off);
  }
  if (tid == 0) {
    atomicAdd(&Out_num_den_f64[0], num);
    atomicAdd(&Out_num_den_f64[1], den);
  }
}

// TaylorSeer residual: quantize (Res_bf16 - dequant(H2_i8)) row-wise into INT8.
__global__ void __launch_bounds__(256) k_sm80_cache_sub_to_i8(
    const uint16_t* __restrict__ Res_bf16,
    const int8_t* __restrict__ H2_i8,
    const float* __restrict__ H2_scales,
    int8_t* __restrict__ Out_r_i8,
    float* __restrict__ Out_r_scales,
    int rows, int D) {
  __shared__ float s_max[8];
  const int tid = threadIdx.x;
  const int packs = D >> 3;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const float sc = __ldg(H2_scales + row);
    const uint4* r_row = reinterpret_cast<const uint4*>(Res_bf16 + static_cast<int64_t>(row) * D);
    const uint2* h_row = reinterpret_cast<const uint2*>(H2_i8 + static_cast<int64_t>(row) * D);
    float rmax = 0.0f;
    for (int pk = tid; pk < packs; pk += 256) {
      float f0, f1, f2, f3, f4, f5, f6, f7;
      cache_bf16x8_to_f32(r_row[pk], f0, f1, f2, f3, f4, f5, f6, f7);
      const uint2 hv = h_row[pk];
      const float d0 = f0 - cache_i8_byte_f32(hv.x, 0) * sc;
      const float d1 = f1 - cache_i8_byte_f32(hv.x, 8) * sc;
      const float d2 = f2 - cache_i8_byte_f32(hv.x, 16) * sc;
      const float d3 = f3 - cache_i8_byte_f32(hv.x, 24) * sc;
      const float d4 = f4 - cache_i8_byte_f32(hv.y, 0) * sc;
      const float d5 = f5 - cache_i8_byte_f32(hv.y, 8) * sc;
      const float d6 = f6 - cache_i8_byte_f32(hv.y, 16) * sc;
      const float d7 = f7 - cache_i8_byte_f32(hv.y, 24) * sc;
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(d0), fabsf(d1)), fmaxf(fabsf(d2), fabsf(d3))));
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(d4), fabsf(d5)), fmaxf(fabsf(d6), fabsf(d7))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }
    if ((tid & 31) == 0) s_max[tid >> 5] = rmax;
    __syncthreads();
    float tot = (tid < 8) ? s_max[tid] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
    }
    if (tid == 0) s_max[0] = fmaxf(tot, 1e-12f);
    __syncthreads();
    const float denom = s_max[0];
    const float inv_sc = 127.0f / denom;
    if (tid == 0) Out_r_scales[row] = denom / 127.0f;
    uint2* o_row = reinterpret_cast<uint2*>(Out_r_i8 + static_cast<int64_t>(row) * D);
    for (int pk = tid; pk < packs; pk += 256) {
      float f0, f1, f2, f3, f4, f5, f6, f7;
      cache_bf16x8_to_f32(r_row[pk], f0, f1, f2, f3, f4, f5, f6, f7);
      const uint2 hv = h_row[pk];
      o_row[pk] = cache_pack_s8x8(
          f0 - cache_i8_byte_f32(hv.x, 0) * sc, f1 - cache_i8_byte_f32(hv.x, 8) * sc,
          f2 - cache_i8_byte_f32(hv.x, 16) * sc, f3 - cache_i8_byte_f32(hv.x, 24) * sc,
          f4 - cache_i8_byte_f32(hv.y, 0) * sc, f5 - cache_i8_byte_f32(hv.y, 8) * sc,
          f6 - cache_i8_byte_f32(hv.y, 16) * sc, f7 - cache_i8_byte_f32(hv.y, 24) * sc,
          inv_sc);
    }
    __syncthreads();
  }
}

// In-place TaylorSeer 2nd-order residual add: X += w0*R0 + w1*R1 + w2*R2 (R1/R2 optional).
__global__ void __launch_bounds__(256) k_sm80_cache_taylor_add_i8_inplace(
    uint16_t* __restrict__ X_inout_bf16,
    const int8_t* __restrict__ R0_i8, const float* __restrict__ R0_sc, float w0,
    const int8_t* __restrict__ R1_i8_opt, const float* __restrict__ R1_sc_opt, float w1,
    const int8_t* __restrict__ R2_i8_opt, const float* __restrict__ R2_sc_opt, float w2,
    int rows, int D) {
  const int tid = threadIdx.x;
  const int packs = D >> 3;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const float sc0 = __ldg(R0_sc + row) * w0;
    const float sc1 = (R1_i8_opt && R1_sc_opt) ? (__ldg(R1_sc_opt + row) * w1) : 0.0f;
    const float sc2 = (R2_i8_opt && R2_sc_opt) ? (__ldg(R2_sc_opt + row) * w2) : 0.0f;
    uint4* x_row = reinterpret_cast<uint4*>(X_inout_bf16 + static_cast<int64_t>(row) * D);
    const uint2* r0_row = reinterpret_cast<const uint2*>(R0_i8 + static_cast<int64_t>(row) * D);
    const uint2* r1_row = (R1_i8_opt && R1_sc_opt)
        ? reinterpret_cast<const uint2*>(R1_i8_opt + static_cast<int64_t>(row) * D) : nullptr;
    const uint2* r2_row = (R2_i8_opt && R2_sc_opt)
        ? reinterpret_cast<const uint2*>(R2_i8_opt + static_cast<int64_t>(row) * D) : nullptr;
    for (int c = tid; c < packs; c += 256) {
      float f0, f1, f2, f3, f4, f5, f6, f7;
      cache_bf16x8_to_f32(x_row[c], f0, f1, f2, f3, f4, f5, f6, f7);
      const uint2 r0v = r0_row[c];
      uint2 r1v = make_uint2(0u, 0u);
      uint2 r2v = make_uint2(0u, 0u);
      if (r1_row) r1v = r1_row[c];
      if (r2_row) r2v = r2_row[c];
      const float o0 = f0 + cache_i8_byte_f32(r0v.x, 0) * sc0 +
                            cache_i8_byte_f32(r1v.x, 0) * sc1 + cache_i8_byte_f32(r2v.x, 0) * sc2;
      const float o1 = f1 + cache_i8_byte_f32(r0v.x, 8) * sc0 +
                            cache_i8_byte_f32(r1v.x, 8) * sc1 + cache_i8_byte_f32(r2v.x, 8) * sc2;
      const float o2 = f2 + cache_i8_byte_f32(r0v.x, 16) * sc0 +
                            cache_i8_byte_f32(r1v.x, 16) * sc1 + cache_i8_byte_f32(r2v.x, 16) * sc2;
      const float o3 = f3 + cache_i8_byte_f32(r0v.x, 24) * sc0 +
                            cache_i8_byte_f32(r1v.x, 24) * sc1 + cache_i8_byte_f32(r2v.x, 24) * sc2;
      const float o4 = f4 + cache_i8_byte_f32(r0v.y, 0) * sc0 +
                            cache_i8_byte_f32(r1v.y, 0) * sc1 + cache_i8_byte_f32(r2v.y, 0) * sc2;
      const float o5 = f5 + cache_i8_byte_f32(r0v.y, 8) * sc0 +
                            cache_i8_byte_f32(r1v.y, 8) * sc1 + cache_i8_byte_f32(r2v.y, 8) * sc2;
      const float o6 = f6 + cache_i8_byte_f32(r0v.y, 16) * sc0 +
                            cache_i8_byte_f32(r1v.y, 16) * sc1 + cache_i8_byte_f32(r2v.y, 16) * sc2;
      const float o7 = f7 + cache_i8_byte_f32(r0v.y, 24) * sc0 +
                            cache_i8_byte_f32(r1v.y, 24) * sc1 + cache_i8_byte_f32(r2v.y, 24) * sc2;
      x_row[c] = make_uint4(pack_bf16x2_rn(o0, o1), pack_bf16x2_rn(o2, o3),
                            pack_bf16x2_rn(o4, o5), pack_bf16x2_rn(o6, o7));
    }
  }
}

}  // namespace

// =========================================================================
// C ABI Exports
// =========================================================================

extern "C" {

void magi2_sm80_init_lut(int device_id) {
  ensure_sm80_lut_on_dev(device_id);
  magi2_moe_int8_init_lut(device_id);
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
  if (q_bytes == 0) return;
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  ctx->run_sync(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                q_bytes, static_cast<cudaStream_t>(stream));
}

void magi2_a2a_run_async(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                         void* caller_stream, int slot_id) {
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  ctx->run_async(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                 q_bytes, static_cast<cudaStream_t>(caller_stream), slot_id);
}

void magi2_a2a_run_fp8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes, void* stream) {
  if (!handle || (q_bytes > 0 && (!send_ptr || !recv_ptr))) {
    fprintf(stderr,
            "[magi2_sm80] magi2_a2a_run_fp8 invalid args: handle=%p send=%p recv=%p q_bytes=%zu\n",
            handle, send_ptr, recv_ptr, q_bytes);
    std::abort();
  }
  if (q_bytes == 0) return;
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  DeviceGuard dg(ctx->dev);
  ensure_sm80_lut_on_dev(ctx->dev);
  ctx->run_sync_fp8(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                    q_bytes, static_cast<cudaStream_t>(stream));
}

void magi2_a2a_run_async_fp8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                             void* caller_stream, int slot_id) {
  if (!handle || (q_bytes > 0 && (!send_ptr || !recv_ptr))) {
    fprintf(stderr,
            "[magi2_sm80] magi2_a2a_run_async_fp8 invalid args: handle=%p send=%p recv=%p q_bytes=%zu\n",
            handle, send_ptr, recv_ptr, q_bytes);
    std::abort();
  }
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  DeviceGuard dg(ctx->dev);
  ensure_sm80_lut_on_dev(ctx->dev);
  ctx->run_async_fp8(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                     q_bytes, static_cast<cudaStream_t>(caller_stream), slot_id);
}

void magi2_a2a_run_fp8_mixed(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                             size_t off0, size_t off1, size_t off2, size_t off3,
                             size_t len0, size_t len1, size_t len2, size_t len3,
                             int is_h2s, void* stream) {
  if (!handle || (q_bytes > 0 && (!send_ptr || !recv_ptr))) {
    fprintf(stderr,
            "[magi2_sm80] magi2_a2a_run_fp8_mixed invalid args: handle=%p send=%p recv=%p q_bytes=%zu\n",
            handle, send_ptr, recv_ptr, q_bytes);
    std::abort();
  }
  if (q_bytes == 0) return;
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  DeviceGuard dg(ctx->dev);
  ensure_sm80_lut_on_dev(ctx->dev);
  const size_t rank_off[4] = {off0, off1, off2, off3};
  const size_t rank_len[4] = {len0, len1, len2, len3};
  ctx->run_sync_fp8_mixed(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                          q_bytes, rank_off, rank_len, is_h2s, static_cast<cudaStream_t>(stream));
}

void magi2_a2a_run_async_fp8_mixed(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                                   size_t off0, size_t off1, size_t off2, size_t off3,
                                   size_t len0, size_t len1, size_t len2, size_t len3,
                                   int is_h2s, void* caller_stream, int slot_id) {
  if (!handle || (q_bytes > 0 && (!send_ptr || !recv_ptr))) {
    fprintf(stderr,
            "[magi2_sm80] magi2_a2a_run_async_fp8_mixed invalid args: handle=%p send=%p recv=%p q_bytes=%zu\n",
            handle, send_ptr, recv_ptr, q_bytes);
    std::abort();
  }
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  DeviceGuard dg(ctx->dev);
  ensure_sm80_lut_on_dev(ctx->dev);
  const size_t rank_off[4] = {off0, off1, off2, off3};
  const size_t rank_len[4] = {len0, len1, len2, len3};
  ctx->run_async_fp8_mixed(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                           q_bytes, rank_off, rank_len, is_h2s,
                           static_cast<cudaStream_t>(caller_stream), slot_id);
}

void magi2_a2a_run_i8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes, void* stream) {
  if (!handle || (q_bytes > 0 && (!send_ptr || !recv_ptr))) {
    fprintf(stderr,
            "[magi2_sm80] magi2_a2a_run_i8 invalid args: handle=%p send=%p recv=%p q_bytes=%zu\n",
            handle, send_ptr, recv_ptr, q_bytes);
    std::abort();
  }
  if (q_bytes == 0) return;
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  DeviceGuard dg(ctx->dev);
  ctx->run_sync_i8(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                   q_bytes, static_cast<cudaStream_t>(stream));
}

void magi2_a2a_run_async_i8(void* handle, const void* send_ptr, void* recv_ptr, size_t q_bytes,
                            void* caller_stream, int slot_id) {
  if (!handle || (q_bytes > 0 && (!send_ptr || !recv_ptr))) {
    fprintf(stderr,
            "[magi2_sm80] magi2_a2a_run_async_i8 invalid args: handle=%p send=%p recv=%p q_bytes=%zu\n",
            handle, send_ptr, recv_ptr, q_bytes);
    std::abort();
  }
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  DeviceGuard dg(ctx->dev);
  ctx->run_async_i8(static_cast<const uint8_t*>(send_ptr), static_cast<uint8_t*>(recv_ptr),
                    q_bytes, static_cast<cudaStream_t>(caller_stream), slot_id);
}

void magi2_bf16_to_fp8_grp128(const void* In_bf16, void* Out_fp8, void* Scales_f16,
                              int64_t n_groups, void* stream) {
  if (n_groups <= 0) return;
  const int grid = static_cast<int>(std::min<int64_t>((n_groups + 7) / 8, 65535));
  k_sm80_bf16_to_fp8_grp128<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(In_bf16), static_cast<uint8_t*>(Out_fp8),
      static_cast<__half*>(Scales_f16), n_groups);
  CK_LAUNCH();
}

void magi2_fp8_to_bf16_grp128(const void* In_fp8, const void* Scales_f16, void* Out_bf16,
                              int64_t n_groups, void* stream) {
  if (n_groups <= 0) return;
  int dev = 0;
  CK_CUDA(cudaGetDevice(&dev));
  ensure_sm80_lut_on_dev(dev);
  const int grid = static_cast<int>(std::min<int64_t>((n_groups + 7) / 8, 65535));
  k_sm80_fp8_to_bf16_grp128<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(In_fp8), static_cast<const __half*>(Scales_f16),
      static_cast<uint16_t*>(Out_bf16), n_groups);
  CK_LAUNCH();
}

void magi2_bf16_to_i8_grp128(const void* In_bf16, void* Out_i8, void* Scales_f16,
                             int64_t n_groups, void* stream) {
  if (n_groups <= 0) return;
  if (!In_bf16 || !Out_i8 || !Scales_f16 ||
      (reinterpret_cast<uintptr_t>(In_bf16) & 7u) != 0 ||
      (reinterpret_cast<uintptr_t>(Out_i8) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(Scales_f16) & 1u) != 0) {
    fprintf(stderr,
            "[magi2_sm80] magi2_bf16_to_i8_grp128 invalid args: In_bf16=%p (8B) Out_i8=%p (4B) "
            "Scales_f16=%p (2B) n_groups=%lld\n",
            In_bf16, Out_i8, Scales_f16, static_cast<long long>(n_groups));
    std::abort();
  }
  const int grid = static_cast<int>(std::min<int64_t>((n_groups + 7) / 8, 65535));
  k_sm80_bf16_to_i8_grp128<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(In_bf16), static_cast<int8_t*>(Out_i8),
      static_cast<__half*>(Scales_f16), n_groups);
  CK_LAUNCH();
}

void magi2_i8_to_bf16_grp128(const void* In_i8, const void* Scales_f16, void* Out_bf16,
                             int64_t n_groups, void* stream) {
  if (n_groups <= 0) return;
  if (!In_i8 || !Scales_f16 || !Out_bf16 ||
      (reinterpret_cast<uintptr_t>(In_i8) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(Scales_f16) & 1u) != 0 ||
      (reinterpret_cast<uintptr_t>(Out_bf16) & 7u) != 0) {
    fprintf(stderr,
            "[magi2_sm80] magi2_i8_to_bf16_grp128 invalid args: In_i8=%p (4B) Scales_f16=%p (2B) "
            "Out_bf16=%p (8B) n_groups=%lld\n",
            In_i8, Scales_f16, Out_bf16, static_cast<long long>(n_groups));
    std::abort();
  }
  const int grid = static_cast<int>(std::min<int64_t>((n_groups + 7) / 8, 65535));
  k_sm80_i8_to_bf16_grp128<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(In_i8), static_cast<const __half*>(Scales_f16),
      static_cast<uint16_t*>(Out_bf16), n_groups);
  CK_LAUNCH();
}

void magi2_a2a_wait(void* handle, void* caller_stream, int slot_id) {
  auto* ctx = static_cast<DualIslandA2A*>(handle);
  ctx->wait_async(static_cast<cudaStream_t>(caller_stream), slot_id);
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

void magi2_linear_2part_bf16(void* pool_h, const void* X_bf16, const void* W_hi, const void* W_lo,
                             const void* Bias_opt, void* Out_fp32, int T, int N, int K, void* stream) {
  if (T <= 0 || N <= 0 || K <= 0) return;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  auto* p = static_cast<MoeCublasPool*>(pool_h);
  CK_CUBLAS(cublasSetStream(p->aux_handle, st));
  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
  CK_CUBLAS(cublasGemmEx(p->aux_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                         W_hi, CUDA_R_16BF, K, X_bf16, CUDA_R_16BF, K, &beta0,
                         Out_fp32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUBLAS(cublasGemmEx(p->aux_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                         W_lo, CUDA_R_16BF, K, X_bf16, CUDA_R_16BF, K, &beta1,
                         Out_fp32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  if (Bias_opt != nullptr) {
    const int64_t total = static_cast<int64_t>(T) * N;
    const int grid = static_cast<int>(std::min<int64_t>((total + 255) / 256, 65535));
    k_sm80_add_bias_f32<<<grid, 256, 0, st>>>(
        static_cast<float*>(Out_fp32), static_cast<const float*>(Bias_opt), total, N);
    CK_LAUNCH();
  }
}

void magi2_w4a16_linear_bf16(void* pool_h, const void* X_bf16, const void* Q, const void* SR,
                             const void* SC, const void* CB, void* X_rot_ws, void* W_bf16_ws,
                             void* Out_bf16, int M, int N, int K, int rot_size, void* stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (pool_h == nullptr || (K & 15) != 0 || W_bf16_ws == nullptr || Out_bf16 == nullptr) {
    fprintf(stderr, "[magi2_sm80] magi2_w4a16_linear_bf16: invalid args\n");
    std::abort();
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const void* x_ptr = X_bf16;
  if (rot_size == 256) {
    if ((K & 255) != 0 || X_rot_ws == nullptr) {
      fprintf(stderr, "[magi2_sm80] magi2_w4a16_linear_bf16: rot_size=256 needs K%%256==0 and X_rot_ws\n");
      std::abort();
    }
    const int64_t total_warps = static_cast<int64_t>(M) * (K >> 8);
    const int grid = static_cast<int>((total_warps + 7) / 8);
    k_sm80_fwht256_strided<<<grid, 256, 0, st>>>(
        static_cast<const uint16_t*>(X_bf16), static_cast<uint16_t*>(X_rot_ws), M, K, K);
    CK_LAUNCH();
    x_ptr = X_rot_ws;
  } else if (rot_size != 0) {
    fprintf(stderr, "[magi2_sm80] magi2_w4a16_linear_bf16: unsupported rot_size=%d\n", rot_size);
    std::abort();
  }

  const int K_half = K >> 1;
  const int N_groups = K >> 4;
  const int64_t total_packs = static_cast<int64_t>(N) * (K_half >> 2);
  const int grid = static_cast<int>((total_packs + 255) / 256);
  k_sm80_unpack_w4a8_single<<<grid, 256, 0, st>>>(
      static_cast<const uint8_t*>(Q), static_cast<const uint8_t*>(SR),
      static_cast<const float*>(SC), static_cast<const float*>(CB),
      static_cast<uint16_t*>(W_bf16_ws), N, K_half, N_groups);
  CK_LAUNCH();

  auto* p = static_cast<MoeCublasPool*>(pool_h);
  const int slot = p->pick_w4a16_slot(st);
  CK_CUBLAS(cublasSetStream(p->w4a16_handle[slot], st));
  const float alpha = 1.0f, beta = 0.0f;
  CK_CUBLAS(cublasGemmEx(p->w4a16_handle[slot], CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         W_bf16_ws, CUDA_R_16BF, K, x_ptr, CUDA_R_16BF, K, &beta,
                         Out_bf16, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUDA(cudaEventRecord(p->w4a16_ev[slot], st));
}

// --- MoE Unpack / FWHT / Gather / Scatter ---
void magi2_unpack_w4a8_indexed(const void* Q, const void* SR, const void* SC, const void* CB,
                               const void* Ids, void* Out, int B_act, int N, int K_half,
                               int N_groups, void* stream) {
  if (B_act <= 0 || N <= 0 || K_half < 4 || N_groups <= 0) return;
  const int64_t packs = static_cast<int64_t>(N) * (K_half >> 2);
  dim3 grid(static_cast<int>((packs + 255) / 256), B_act);
  k_sm80_unpack_w4a8_indexed<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(Q), static_cast<const uint8_t*>(SR),
      static_cast<const float*>(SC), static_cast<const float*>(CB),
      static_cast<const int32_t*>(Ids), static_cast<uint16_t*>(Out),
      N, K_half, N_groups);
  CK_LAUNCH();
}

void magi2_swiglu7_fwht256(const void* GU, void* Out, int M, int D, void* stream) {
  if (M <= 0 || D < 256 || (D & 255) != 0) return;
  const int64_t total_warps = static_cast<int64_t>(M) * (D >> 8);
  const int grid = static_cast<int>((total_warps + 7) / 8);
  k_sm80_swiglu7_fwht256<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(GU), static_cast<uint16_t*>(Out), M, D);
  CK_LAUNCH();
}

void magi2_fwht256_strided(const void* In, void* Out, int M, int D, int64_t in_row_stride, void* stream) {
  if (M <= 0 || D < 256 || (D & 255) != 0) return;
  const int64_t total_warps = static_cast<int64_t>(M) * (D >> 8);
  const int grid = static_cast<int>((total_warps + 7) / 8);
  k_sm80_fwht256_strided<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(In), static_cast<uint16_t*>(Out), M, D, in_row_stride);
  CK_LAUNCH();
}

void magi2_gather_rows_u4(const void* Src, const void* Idx_i64, void* Dst, int M, int D, void* stream) {
  if (M <= 0 || D < 8 || (D & 7) != 0) return;
  const int grid = (D == 512) ? ((M + 3) / 4) : M;
  k_sm80_gather_rows_u4<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Src), static_cast<const int64_t*>(Idx_i64),
      static_cast<uint16_t*>(Dst), M, D);
  CK_LAUNCH();
}

void magi2_gather_rows_i32(const void* Src, const void* Idx_i32, void* Dst, int M, int D, void* stream) {
  if (M <= 0 || D < 8 || (D & 7) != 0) return;
  const int grid = (D == 512) ? ((M + 3) / 4) : M;
  k_sm80_gather_rows_i32<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Src), static_cast<const int32_t*>(Idx_i32),
      static_cast<uint16_t*>(Dst), M, D);
  CK_LAUNCH();
}

void magi2_weighted_scatter_add_u4(const void* Src, const void* Toks_i64, const void* Wts, void* Dst,
                                   int M, int D, int64_t dst_row_stride, void* stream) {
  if (M <= 0) return;
  k_sm80_weighted_scatter_add_u4<<<M, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Src), static_cast<const int64_t*>(Toks_i64),
      static_cast<const float*>(Wts), static_cast<float*>(Dst), M, D, dst_row_stride);
  CK_LAUNCH();
}

void magi2_weighted_scatter_add_i32(const void* Src, const void* Toks_i32, const void* Wts, void* Dst,
                                    int M, int D, int64_t dst_row_stride, void* stream) {
  if (M <= 0) return;
  k_sm80_weighted_scatter_add_i32<<<M, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Src), static_cast<const int32_t*>(Toks_i32),
      static_cast<const float*>(Wts), static_cast<float*>(Dst), M, D, dst_row_stride);
  CK_LAUNCH();
}

void magi2_f32_to_bf16_u4(const void* In_f32, void* Out_bf16, int64_t n_elems, void* stream) {
  if (n_elems <= 0) return;
  const int64_t n_vec = n_elems >> 2;
  const int grid = static_cast<int>(std::max<int64_t>(
      std::min<int64_t>((n_vec + 255) / 256, 1024), 1));
  k_sm80_f32_to_bf16_u4<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(In_f32), static_cast<uint16_t*>(Out_bf16), n_elems);
  CK_LAUNCH();
}

void magi2_moe_count_and_perm_e256(const void* Ids_i64, const void* Probs_f32,
                                   void* Counts_i32, void* Offsets_i32,
                                   void* SortedToks_i32, void* SortedWts_f32,
                                   int S, int top_k, void* stream) {
  if (S < 0 || top_k < 0) return;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int64_t N = static_cast<int64_t>(S) * top_k;
  CK_CUDA(cudaMemsetAsync(Counts_i32, 0, 256 * sizeof(int32_t), st));
  CK_CUDA(cudaMemsetAsync(Offsets_i32, 0, 256 * sizeof(int32_t), st));
  if (N > 0 && top_k > 0) {
    const int hgrid = static_cast<int>(std::min<int64_t>((N + 1023) / 1024, 512));
    if (hgrid > 0) {
      k_sm80_hist256_i64<<<hgrid, 256, 0, st>>>(
          static_cast<const int64_t*>(Ids_i64), static_cast<int32_t*>(Counts_i32), N);
      CK_LAUNCH();
    }
    k_sm80_prefix256<<<1, 256, 0, st>>>(
        static_cast<const int32_t*>(Counts_i32), static_cast<int32_t*>(Offsets_i32));
    CK_LAUNCH();
    const int sgrid = static_cast<int>((N + 1023) / 1024);
    k_sm80_scatter_perm256<<<sgrid, 256, 0, st>>>(
        static_cast<const int64_t*>(Ids_i64), static_cast<const float*>(Probs_f32),
        static_cast<int32_t*>(Offsets_i32), static_cast<int32_t*>(SortedToks_i32),
        static_cast<float*>(SortedWts_f32), N, top_k);
    CK_LAUNCH();
  }
}

void magi2_moe_extract_head_s2h(const void* X_shd, void* Send_head, int s, int ws, int lH,
                                int head_idx, int D, void* stream) {
  if (s <= 0 || ws <= 0 || lH <= 0 || D < 8 || (D & 7) != 0 || head_idx < 0 || head_idx >= lH) return;
  const int64_t total = static_cast<int64_t>(ws) * s * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_moe_extract_head_s2h<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(X_shd), static_cast<uint16_t*>(Send_head),
      s, ws, lH, head_idx, D);
  CK_LAUNCH();
}

void magi2_moe_insert_head_h2s(const void* Recv_head, void* Out_shd, int s, int ws, int lH,
                               int head_idx, int D, void* stream) {
  if (s <= 0 || ws <= 0 || lH <= 0 || D < 8 || (D & 7) != 0 || head_idx < 0 || head_idx >= lH) return;
  const int64_t total = static_cast<int64_t>(ws) * s * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_moe_insert_head_h2s<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv_head), static_cast<uint16_t*>(Out_shd),
      s, ws, lH, head_idx, D);
  CK_LAUNCH();
}

void magi2_transpose_s2h_u4(const void* X_shd, void* Send_wshd, int s, int ws, int h_loc, int D, void* stream) {
  if (s <= 0 || ws <= 0 || h_loc <= 0 || D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(s) * ws * h_loc * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_transpose_s2h_u4<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(X_shd), static_cast<uint16_t*>(Send_wshd),
      s, ws, h_loc, D);
  CK_LAUNCH();
}

void magi2_transpose_h2s_u4(const void* Recv_wshd, void* Out_shd, int s, int ws, int h_loc, int D, void* stream) {
  if (s <= 0 || ws <= 0 || h_loc <= 0 || D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(s) * ws * h_loc * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_transpose_h2s_u4<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv_wshd), static_cast<uint16_t*>(Out_shd),
      s, ws, h_loc, D);
  CK_LAUNCH();
}

// --- mHC RMSNorm + 2-part BF16-TC Proj ---
void magi2_mhc_rmsnorm_proj(const void* S, const void* W_hi, const void* W_lo, const void* Bias,
                            void* H_out, int T, int K, void* stream) {
  if (T <= 0 || K < 64 || (K & 63) != 0) return;
  const int grid = (T + 31) / 32;
  k_sm80_mhc_rmsnorm_proj<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(S), static_cast<const uint16_t*>(W_hi),
      static_cast<const uint16_t*>(W_lo), static_cast<const float*>(Bias),
      static_cast<float*>(H_out), T, K);
  CK_LAUNCH();
}

void magi2_mhc_sinkhorn20_n4(const void* H_fp32, void* PreW_bf16, void* PostW_bf16, void* Res_bf16,
                             int T, float eps, void* stream) {
  if (T <= 0) return;
  const int grid = (T + 127) / 128;
  k_sm80_mhc_sinkhorn20_n4<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(H_fp32), static_cast<uint16_t*>(PreW_bf16),
      static_cast<uint16_t*>(PostW_bf16), static_cast<uint16_t*>(Res_bf16), T, eps);
  CK_LAUNCH();
}

void magi2_mhc_pre_mix_n4(const void* S_bf16, const void* PreW_bf16, void* Out_bf16,
                          int T, int C, void* stream) {
  if (T <= 0 || C < 8 || (C & 7) != 0) return;
  const int packs = C >> 3;
  dim3 grid(T, (packs + 255) / 256);
  k_sm80_mhc_pre_mix_n4<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(S_bf16), static_cast<const uint16_t*>(PreW_bf16),
      static_cast<uint16_t*>(Out_bf16), T, C);
  CK_LAUNCH();
}

void magi2_mhc_pre_mix_rmsnorm_n4(const void* S_bf16, const void* PreW_bf16, const void* RmsW_fp32,
                                  void* Out_bf16, int T, int C, int s0, int s1, int num_mod,
                                  float eps, void* stream) {
  if (T <= 0 || C < 8 || (C & 7) != 0) return;
  k_sm80_mhc_pre_mix_rmsnorm_n4<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(S_bf16), static_cast<const uint16_t*>(PreW_bf16),
      static_cast<const float*>(RmsW_fp32), static_cast<uint16_t*>(Out_bf16),
      T, C, s0, s1, num_mod, eps);
  CK_LAUNCH();
}

void magi2_mhc_post_n4_inplace(void* S_inout_bf16, const void* BranchOut_bf16,
                               const void* PostW_bf16, const void* Res_bf16,
                               int T, int C, void* stream) {
  if (T <= 0 || C < 8 || (C & 7) != 0) return;
  const int packs = C >> 3;
  dim3 grid(T, (packs + 255) / 256);
  k_sm80_mhc_post_n4_inplace<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<uint16_t*>(S_inout_bf16), static_cast<const uint16_t*>(BranchOut_bf16),
      static_cast<const uint16_t*>(PostW_bf16), static_cast<const uint16_t*>(Res_bf16), T, C);
  CK_LAUNCH();
}

// --- Attention & Modality RMSNorm ---
void magi2_rms_norm_modality(const void* X, const void* W, void* Out,
                             int T, int D, int s0, int s1, int num_mod, float eps, void* stream) {
  if (T <= 0 || D < 8 || (D & 7) != 0) return;
  if (D == 6144) {
    k_sm80_rms_norm_6144_mod<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(X), static_cast<const float*>(W),
        static_cast<uint16_t*>(Out), T, s0, s1, num_mod, eps);
  } else {
    k_sm80_rms_norm_generic_mod<<<T, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(X), static_cast<const float*>(W),
        static_cast<uint16_t*>(Out), T, D, s0, s1, num_mod, eps);
  }
  CK_LAUNCH();
}

void magi2_qk_norm_invperm_rope_d128(const void* X, const void* W, const void* InvPerm,
                                     const void* Rope, void* Out, int rows, int H, int rope_dim,
                                     int s0, int s1, int num_mod, float eps, void* stream) {
  if (rows <= 0 || H <= 0 || rope_dim < 0 || rope_dim > 128) return;
  const int grid = static_cast<int>((static_cast<int64_t>(rows) * H + 7) / 8);
  k_sm80_qk_norm_invperm_rope_d128<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(X), static_cast<const float*>(W),
      static_cast<const int64_t*>(InvPerm), static_cast<const float*>(Rope),
      static_cast<uint16_t*>(Out), rows, H, rope_dim, s0, s1, num_mod, eps);
  CK_LAUNCH();
}

void magi2_pack_qkv_s2h(const void* Q, const void* K, const void* V_mod, const void* InvPerm,
                        void* Send, int s, int hq, int hkv, int D, void* stream) {
  if (s <= 0 || hq < 0 || hkv < 0 || (hq + 2 * hkv) <= 0 || D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(4) * s * (hq + 2 * hkv) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_pack_qkv_s2h<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Q), static_cast<const uint16_t*>(K),
      static_cast<const uint16_t*>(V_mod), static_cast<const int64_t*>(InvPerm),
      static_cast<uint16_t*>(Send), s, hq, hkv, D);
  CK_LAUNCH();
}

void magi2_qkv_norm_rope_pack_s2h_chunk(const void* QKV, const void* Qw, const void* Kw,
                                        const void* InvPerm, const void* Rope, void* Send,
                                        int rows, int hq, int hkv,
                                        int q_lo, int q_cnt, int kv_lo, int kv_cnt,
                                        int rope_dim, int s0, int s1, int num_mod,
                                        float q_eps, float k_eps, void* stream) {
  if (rows <= 0 || q_cnt < 0 || kv_cnt < 0 || (q_cnt + 2 * kv_cnt) <= 0 ||
      rope_dim < 0 || rope_dim > 128) return;
  const int h_chunk = q_cnt + 2 * kv_cnt;
  const int64_t total_warps = static_cast<int64_t>(4) * rows * h_chunk;
  const int grid = static_cast<int>((total_warps + 7) / 8);
  k_sm80_qkv_norm_rope_pack_s2h_chunk<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(QKV), static_cast<const float*>(Qw),
      static_cast<const float*>(Kw), static_cast<const int64_t*>(InvPerm),
      static_cast<const float*>(Rope), static_cast<uint16_t*>(Send),
      rows, hq, hkv, q_lo, q_cnt, kv_lo, kv_cnt, rope_dim, s0, s1, num_mod, q_eps, k_eps);
  CK_LAUNCH();
}

void magi2_unpack_qkv_hnd(const void* Recv, void* Q_hnd, void* K_hnd, void* V_hnd,
                          int valid, int hq, int hkv, int D, void* stream) {
  if (valid <= 0 || hq < 0 || hkv < 0 || (hq + 2 * hkv) <= 0 || D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(valid) * (hq + 2 * hkv) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_unpack_qkv_hnd<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv), static_cast<uint16_t*>(Q_hnd),
      static_cast<uint16_t*>(K_hnd), static_cast<uint16_t*>(V_hnd), valid, hq, hkv, D);
  CK_LAUNCH();
}

void magi2_unpack_qkv_shd(const void* Recv, void* Q_shd, void* K_shd, void* V_shd,
                          int S, int hq, int hkv, int D, void* stream) {
  if (S <= 0 || hq < 0 || hkv < 0 || (hq + 2 * hkv) <= 0 || D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(S) * (hq + 2 * hkv) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_unpack_qkv_shd<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv), static_cast<uint16_t*>(Q_shd),
      static_cast<uint16_t*>(K_shd), static_cast<uint16_t*>(V_shd), S, hq, hkv, D);
  CK_LAUNCH();
}

void magi2_flash_sink_rescale(const void* Y_hnd, const void* LSE, const void* Sinks, void* Out_shd,
                              int valid, int h_cnt, int lo, int H_tot, int D, void* stream) {
  if (valid <= 0 || h_cnt <= 0 || lo < 0 || H_tot <= 0 || lo + h_cnt > H_tot ||
      D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(h_cnt) * valid * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_flash_sink_rescale<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Y_hnd), static_cast<const float*>(LSE),
      static_cast<const float*>(Sinks), static_cast<uint16_t*>(Out_shd),
      valid, h_cnt, lo, H_tot, D);
  CK_LAUNCH();
}

void magi2_h2s_perm_sigmoid_gate(const void* Recv, const void* Perm, const void* Gate, void* Out,
                                 int s, int ws, int h_loc, int D, void* stream) {
  if (s <= 0 || ws <= 0 || h_loc <= 0 || D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(s) * (ws * h_loc) * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_h2s_perm_sigmoid_gate<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv), static_cast<const int64_t*>(Perm),
      static_cast<const float*>(Gate), static_cast<uint16_t*>(Out), s, ws, h_loc, D);
  CK_LAUNCH();
}

void magi2_h2s_perm_sigmoid_gate_chunk(const void* Recv_chunk, const void* Perm, const void* Gate,
                                       void* Out, int s, int ws, int h_loc_tot, int h_lo, int h_cnt,
                                       int D, void* stream) {
  if (s <= 0 || ws <= 0 || h_loc_tot <= 0 || h_cnt <= 0 || h_lo < 0 ||
      h_lo + h_cnt > h_loc_tot || D < 8 || (D & 7) != 0) return;
  const int64_t total = static_cast<int64_t>(s) * ws * h_cnt * (D >> 3);
  const int grid = static_cast<int>((total + 255) / 256);
  k_sm80_h2s_perm_sigmoid_gate_chunk<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv_chunk), static_cast<const int64_t*>(Perm),
      static_cast<const float*>(Gate), static_cast<uint16_t*>(Out),
      s, ws, h_loc_tot, h_lo, h_cnt, D);
  CK_LAUNCH();
}

void magi2_h2s_perm_sigmoid_gate_chunk_strided(const void* Recv_chunk, const void* Perm,
                                               const void* Gate, void* Out, int s, int ws,
                                               int gate_h_loc_tot, int gate_h_lo,
                                               int out_h_loc_tot, int out_h_lo,
                                               int h_cnt, int D, void* stream) {
  if (s <= 0 || ws <= 0 || h_cnt <= 0) return;
  if (D > 0 &&
      (!Recv_chunk || !Perm || !Gate || !Out ||
       (reinterpret_cast<uintptr_t>(Recv_chunk) & 15u) != 0 ||
       (reinterpret_cast<uintptr_t>(Out) & 15u) != 0 ||
       (reinterpret_cast<uintptr_t>(Perm) & 7u) != 0 ||
       (reinterpret_cast<uintptr_t>(Gate) & 3u) != 0)) {
    fprintf(stderr,
            "[magi2_sm80] magi2_h2s_perm_sigmoid_gate_chunk_strided invalid ptr args: "
            "Recv_chunk=%p (16B) Perm=%p (8B) Gate=%p (4B) Out=%p (16B)\n",
            Recv_chunk, Perm, Gate, Out);
    std::abort();
  }
  if (D <= 0 || (D & 7) != 0 || gate_h_loc_tot <= 0 || out_h_loc_tot <= 0 ||
      gate_h_lo < 0 || static_cast<int64_t>(gate_h_lo) + h_cnt > gate_h_loc_tot ||
      out_h_lo < 0 || static_cast<int64_t>(out_h_lo) + h_cnt > out_h_loc_tot) {
    fprintf(stderr,
            "[magi2_sm80] magi2_h2s_perm_sigmoid_gate_chunk_strided invalid args: "
            "s=%d ws=%d gate_h_loc_tot=%d gate_h_lo=%d out_h_loc_tot=%d out_h_lo=%d "
            "h_cnt=%d D=%d\n",
            s, ws, gate_h_loc_tot, gate_h_lo, out_h_loc_tot, out_h_lo, h_cnt, D);
    std::abort();
  }
  const int64_t total = static_cast<int64_t>(s) * ws * h_cnt * (D >> 3);
  const int64_t blocks = (total + 255) / 256;
  const int grid = static_cast<int>(std::min<int64_t>(blocks, 65535));
  k_sm80_h2s_perm_sigmoid_gate_chunk_strided<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Recv_chunk), static_cast<const int64_t*>(Perm),
      static_cast<const float*>(Gate), static_cast<uint16_t*>(Out),
      s, ws, gate_h_loc_tot, gate_h_lo, out_h_loc_tot, out_h_lo, h_cnt, D);
  CK_LAUNCH();
}

// --- Exact 3-Part BF16-TC Router + 1-Warp Top-8 Epilogue ---
void magi2_moe_route_exact(void* pool_h, const void* X_shd, void* X_hsd_tmp,
                           const void* W_hi, const void* W_mid, const void* W_lo,
                           const void* Bias, void* Logits_tmp, void* Probs, void* Ids,
                           int S, int lH, int E, int D, float route_scale, void* stream) {
  if (S <= 0 || D <= 0 || lH <= 0 || D < 8 || (D & 7) != 0) return;
  if (E != 128 && E != 256) {
    fprintf(stderr, "[magi2_sm80] magi2_moe_route_exact: invalid E=%d (expected 128 or 256)\n", E);
    std::abort();
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  auto* p = static_cast<MoeCublasPool*>(pool_h);

  // 1. Transpose X [S, lH, D] -> X_hsd [lH, S, D]
  {
    const int64_t total = static_cast<int64_t>(S) * lH * (D >> 3);
    const int grid = static_cast<int>((total + 255) / 256);
    k_sm80_transpose_shd_hsd<<<grid, 256, 0, st>>>(
        static_cast<const uint16_t*>(X_shd), static_cast<uint16_t*>(X_hsd_tmp), S, lH, D);
    CK_LAUNCH();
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
  const int grid = static_cast<int>((static_cast<int64_t>(lH) * S + 7) / 8);
  if (E == 256) {
    k_sm80_moe_route_topk8_e256<<<grid, 256, 0, st>>>(
        static_cast<const float*>(Logits_tmp), static_cast<const float*>(Bias),
        static_cast<float*>(Probs), static_cast<int64_t*>(Ids), lH, S, route_scale);
  } else {
    k_sm80_moe_route_topk8_e128<<<grid, 256, 0, st>>>(
        static_cast<const float*>(Logits_tmp), static_cast<const float*>(Bias),
        static_cast<float*>(Probs), static_cast<int64_t*>(Ids), lH, S, route_scale);
  }
  CK_LAUNCH();
}

void magi2_moe_route_exact_1head(void* pool_h, const void* X_sd,
                                 const void* W_hi, const void* W_mid, const void* W_lo,
                                 const void* Bias, void* Logits_tmp, void* Probs, void* Ids,
                                 int S, int E, int D, float route_scale, void* stream) {
  if (S <= 0 || D <= 0) return;
  if (E != 128 && E != 256) {
    fprintf(stderr, "[magi2_sm80] magi2_moe_route_exact_1head: invalid E=%d (expected 128 or 256)\n", E);
    std::abort();
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  auto* p = static_cast<MoeCublasPool*>(pool_h);
  CK_CUBLAS(cublasSetStream(p->handle[0], st));
  const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
  CK_CUBLAS(cublasGemmEx(p->handle[0], CUBLAS_OP_T, CUBLAS_OP_N, E, S, D, &alpha,
                         W_hi, CUDA_R_16BF, D, X_sd, CUDA_R_16BF, D, &beta0,
                         Logits_tmp, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUBLAS(cublasGemmEx(p->handle[0], CUBLAS_OP_T, CUBLAS_OP_N, E, S, D, &alpha,
                         W_mid, CUDA_R_16BF, D, X_sd, CUDA_R_16BF, D, &beta1,
                         Logits_tmp, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUBLAS(cublasGemmEx(p->handle[0], CUBLAS_OP_T, CUBLAS_OP_N, E, S, D, &alpha,
                         W_lo, CUDA_R_16BF, D, X_sd, CUDA_R_16BF, D, &beta1,
                         Logits_tmp, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK_CUBLAS(cublasSetStream(p->handle[0], p->st[0]));

  const int grid = (S + 7) / 8;
  if (E == 256) {
    k_sm80_moe_route_topk8_e256<<<grid, 256, 0, st>>>(
        static_cast<const float*>(Logits_tmp), static_cast<const float*>(Bias),
        static_cast<float*>(Probs), static_cast<int64_t*>(Ids), 1, S, route_scale);
  } else {
    k_sm80_moe_route_topk8_e128<<<grid, 256, 0, st>>>(
        static_cast<const float*>(Logits_tmp), static_cast<const float*>(Bias),
        static_cast<float*>(Probs), static_cast<int64_t*>(Ids), 1, S, route_scale);
  }
  CK_LAUNCH();
}

// --- v0.3 Track C4b: INT8 VRAM Cache & TaylorSeer 2nd-Order Residuals ---
void magi2_cache_quant_bf16_to_i8(const void* In_bf16, void* Out_i8, void* Scales_f32,
                                  int rows, int D, void* stream) {
  if (rows <= 0) return;
  if (D <= 0 || (D & 7) != 0) {
    fprintf(stderr, "[magi2_sm80] magi2_cache_quant_bf16_to_i8: invalid D=%d (need >0, %%8==0)\n", D);
    std::abort();
  }
  const int grid = std::min(rows, 65535);
  k_sm80_cache_quant_bf16_to_i8<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(In_bf16), static_cast<int8_t*>(Out_i8),
      static_cast<float*>(Scales_f32), rows, D);
  CK_LAUNCH();
}

void magi2_cache_rel_l1_i8(const void* Cur_bf16, const void* Prev_i8, const void* Prev_scales,
                           void* Out_num_den_f64, int r0, int r1, int D, void* stream) {
  if (r0 < 0) {
    fprintf(stderr, "[magi2_sm80] magi2_cache_rel_l1_i8: invalid r0=%d\n", r0);
    std::abort();
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  CK_CUDA(cudaMemsetAsync(Out_num_den_f64, 0, 2 * sizeof(double), st));
  if (r1 <= r0) return;
  if (D <= 0 || (D & 7) != 0) {
    fprintf(stderr, "[magi2_sm80] magi2_cache_rel_l1_i8: invalid D=%d (need >0, %%8==0)\n", D);
    std::abort();
  }
  const int grid = std::min(r1 - r0, 512);
  k_sm80_cache_rel_l1_i8<<<grid, 256, 0, st>>>(
      static_cast<const uint16_t*>(Cur_bf16), static_cast<const int8_t*>(Prev_i8),
      static_cast<const float*>(Prev_scales), static_cast<double*>(Out_num_den_f64),
      r0, r1, D);
  CK_LAUNCH();
}

void magi2_cache_sub_to_i8(const void* Res_bf16, const void* H2_i8, const void* H2_scales,
                           void* Out_r_i8, void* Out_r_scales, int rows, int D, void* stream) {
  if (rows <= 0) return;
  if (D <= 0 || (D & 7) != 0) {
    fprintf(stderr, "[magi2_sm80] magi2_cache_sub_to_i8: invalid D=%d (need >0, %%8==0)\n", D);
    std::abort();
  }
  const int grid = std::min(rows, 65535);
  k_sm80_cache_sub_to_i8<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(Res_bf16), static_cast<const int8_t*>(H2_i8),
      static_cast<const float*>(H2_scales), static_cast<int8_t*>(Out_r_i8),
      static_cast<float*>(Out_r_scales), rows, D);
  CK_LAUNCH();
}

void magi2_cache_taylor_add_i8_inplace(void* X_inout_bf16,
                                       const void* R0_i8, const void* R0_sc, float w0,
                                       const void* R1_i8_opt, const void* R1_sc_opt, float w1,
                                       const void* R2_i8_opt, const void* R2_sc_opt, float w2,
                                       int rows, int D, void* stream) {
  if (rows <= 0) return;
  if (D <= 0 || (D & 7) != 0) {
    fprintf(stderr, "[magi2_sm80] magi2_cache_taylor_add_i8_inplace: invalid D=%d (need >0, %%8==0)\n", D);
    std::abort();
  }
  const int grid = std::min(rows, 65535);
  k_sm80_cache_taylor_add_i8_inplace<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<uint16_t*>(X_inout_bf16),
      static_cast<const int8_t*>(R0_i8), static_cast<const float*>(R0_sc), w0,
      static_cast<const int8_t*>(R1_i8_opt), static_cast<const float*>(R1_sc_opt), w1,
      static_cast<const int8_t*>(R2_i8_opt), static_cast<const float*>(R2_sc_opt), w2,
      rows, D);
  CK_LAUNCH();
}

}  // extern "C"
