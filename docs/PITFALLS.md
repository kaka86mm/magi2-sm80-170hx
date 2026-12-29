# Engineering Pitfalls & Verified Dead-Ends (4× CMP 170HX SM80)

Every item below was hit and measured live on 4× NVIDIA CMP 170HX 80GB (`Dual-NV12` + dual-socket Xeon E5 PCIe Gen3/QPI) while optimizing MAGI-2 W4A8.

---

## 1. `CUDA_DEVICE_ORDER=FASTEST_FIRST` Scrambles NV12 Pairs & NUMA Pinning
- **Symptom**: `cudaDeviceCanAccessPeer(0, 1)` returned `False`, while `cudaDeviceCanAccessPeer(0, 3)` returned `True`! Meanwhile `nvidia-smi topo -m` clearly reported `GPU0↔GPU1 = NV12 (NUMA 0)` and `GPU2↔GPU3 = NV12 (NUMA 1)`.
- **Root Cause**: CMP 170HX cards have slightly heterogeneous unlocked SM counts (`122 / 128 / 128 / 124`). Without `CUDA_DEVICE_ORDER=PCI_BUS_ID`, CUDA sorts by SM count (`FASTEST_FIRST`), placing PCI bus `03` (NUMA 0) at device `0`, bus `83` (NUMA 1) at device `1`, bus `84` (NUMA 1) at device `2`, and bus `02` (NUMA 0) at device `3` — breaking both NVLink peer assumptions and CPU NUMA affinity!
- **Fix**: Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` before importing `torch` AND dynamically probe `cudaDeviceCanAccessPeer` + `/sys/bus/pci/devices/<bdf>/numa_node` inside `DualIslandA2A::init`.

## 2. Dense `H256` Tensor Core MMA Lost to Zero-SMEM Kronecker `H4⁴` FWHT by `4.2×`
- **Attempt**: Implementing fused `SwiGLU7 + Hadamard-256` with `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` against the dense `[256, 256]` BF16 matrix.
- **Measured Result**: `1.018 ms` — **slower** than Triton (`0.765 ms`)! Because `8,080` CTAs repeatedly streamed the `128 KB` `H256` matrix (`~1 TB` L2 traffic).
- **Fix**: Algebraic Kronecker decomposition `H256 = kron(H4, H4, H4, H4) / 16` where `H4(x) = sum(x) - 2*x[3-i]`. Zero SMEM, zero matrix loads, `34` regs, `0 B` spill → **`0.242 ms` (`1,642 GB/s`, `3.16×` faster than Triton, `max_diff = 0.0`)**.

## 3. Fused `W_down` GEMM + Atomic `weighted_scatter_add` Stalled Tensor Cores
- **Attempt**: Fusing weighted `atomicAdd` into the epilogue of the `W_down` grouped GEMM.
- **Measured Result**: `0.80–0.89 ms` vs `0.589 ms` separate (`0.71×` regression) due to L2 atomic stalls back-pressuring Tensor Core warps.
- **Fix**: Keep `W_down` GEMM separate (`4-stream cuBLAS` @ `198 TFLOPS`) and use a warp-contiguous 128-byte coalesced FP32 `atomicAdd` kernel (`0.096 ms`, `1.38×` faster than Triton). Note: per-thread `uint4` sequential 8-float atomics caused stride-8 uncoalesced L2 traffic (`0.369 ms`) — contiguous per-lane columns are essential!

## 4. `torch._grouped_mm` & `cublasGemmGroupedBatchedEx` on SM80 / CUDA 12.4
- **`torch._grouped_mm`**: Measured only `33.0 TFLOPS` (`W_gate_up`) and `13.8 TFLOPS` (`W_down`) on SM80 — `5–12×` slower than 4-stream `cublasGemmEx`.
- **`cublasGemmGroupedBatchedEx`**: Added in CUDA 12.5; unavailable on CUDA 12.4 toolkits.
- **Fix**: Persistent 4-stream `cublasHandle_t` pool (`16 MiB` total workspace) with descending LPT scheduling + pure GPU `cudaEvent` fan-out/fan-in (`174 / 198 TFLOPS`, zero host sync).

## 5. Dual-Island DMA Direction: Local-NUMA D2H Write Beats Remote-NUMA D2H Write
- **Measured (`247.3 MiB`, 4× CMP 170HX)**:
  - `local_wr` (D2H writes to local NUMA `/dev/shm`, H2D reads remote NUMA over QPI): **`12.98 ms` (`9.53 GB/s/GPU`, `1.43×` vs NCCL)**
  - `remote_wr` (D2H writes across QPI, H2D reads local NUMA): `15.28 ms` (`8.09 GB/s/GPU`)
- **Rule**: Always `mbind(MPOL_PREFERRED)` each island's `/dev/shm` region on its leader's local NUMA node, first-touch zero on the leader, register sequentially across ranks (`cudaHostRegister`), and use `2 MiB` chunks for `Q ≥ 8 MiB` (`1 MiB` for smaller `Q`).

## 6. Hardcoded `E = 128` Guard Silently Bypassed C++ MoE Router
- MAGI-2 uses `num_experts = 256, num_heads = 16, top_k = 8, route_scale = 5.16`. Our initial `E != 128` guard caused `moe_route` to silently fall back to PyTorch FP32 `einsum` (`189.4 ms`).
- **Fix**: Implemented zero-spill `k_sm80_moe_route_topk8_e256` (32 lanes × 8 explicit scalar registers/lane, `43` regs, `0` spill) + 3-part BF16-TC batched GEMM → **`39.2 ms/step` (`4.62×` faster, `99.9991%` exact Top-8 match)**.

## 7. 720p First-Block Cache `4.8 GiB` VRAM Spike & `cudaHostAlloc` Miss Overhead
- **Symptom**: Naive `x_in.float() - prev.float()` at `720p` (`15,830 × 24,576`) allocated `4.8 GiB` of FP32 tensors and took `~2.7 s/step`; calling `.pin_memory()` per step added another `0.5–0.9 s` of `cudaHostAlloc` overhead on cache-miss steps.
- **Fix**: 1024-row chunked GPU L1 diff + in-place residual add (`480 MiB` peak, `216 ms`, `max_diff = 0.0`) + skip warmup/tail snapshots + two reusable persistent pinned host buffers (`_pin_h2_slots`, `_pin_r_buf`) → 720p Cache HIT dropped from **`4.35 s → 1.22 s` (`3.57×`)**.

## 8. Async Prefetch `record_stream` & mHC `num_modality == 1`
- Any tensor allocated on a copy or auxiliary stream (`_copy_stream`, `_aux_stream`) and consumed on the default stream (or vice versa) **must** call `.record_stream(consumer_stream)` so PyTorch's caching allocator cannot recycle its storage mid-flight.
- Only `mm_layers = [0, 1, 38, 39]` have 3-modality mHC weights; the 36 inner MoE layers have `num_modality == 1` and run `k_sm80_mhc_rmsnorm_proj` in a single call across all `T` tokens.

## 9. `Flash H8` vs `Sol Sparse` at 32K–63K Tokens on SM80
- At `540p` (`32,344` tokens) and `720p 12.5fps` (`63,319` tokens), PyTorch's bundled SM80 FlashAttention-2 (`Flash H8`, ~`213 TFLOPS`) is both **faster** and **100% dense/exact** compared to `Sol Sparse`. Keep `Flash H8` as default for `≤ 80K` tokens.
