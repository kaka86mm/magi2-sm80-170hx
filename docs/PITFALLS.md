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
- At `540p` (`32,344` tokens) and `720p 12.5fps` (`63,319` tokens), PyTorch's bundled SM80 FlashAttention-2 (`Flash H8`, ~`213 TFLOPS`) is both **faster** and **100% dense/exact** compared to `Sol Sparse`. In v0.3.0, native SM80 `u8×s8` Sage-2 v4 (`234.4 TOPS` dense) and `--sage-sparse` (`6.25×` block-sparse in the 16K `[24c]` microbench) surpass both `Flash H8` and `Sol Sparse`.

## 10. GA100's 4-Wide XU/SFU Pipe Bottlenecked v0.2 Sage-2 at `176 TOPS`
- **Symptom**: Even with `mma.sync.m16n8k32.u8.s8` running at 2× BF16 rate, v0.2 Sage-2 (`BM=128×BN=128, 1 CTA/SM`) stalled at `194.6 TOPS` (`22.01 ms` at 540p) and `176 TOPS` at 720p-class (`60K tok`).
- **Root Cause**: On GA100 (`sm_80`), `MUFU.EX2`, `I2F`, and `F2I` (`cvt.rni.u32.f32`) all share the single 4-wide XU pipe per sub-partition. Quantizing `P` via 64 `F2I` instructions per K-tile saturated XU right behind `EX2`.
- **Fix**: Replaced all 64 `F2I` instructions with IEEE-754 magic `+12582912.0f` (`FADD` on the 16-wide FP32 pipe, extracting low 8 bits directly), moved `Q` permanently into registers (`q_reg[4][4]`) in a `BM=64×BN=128` 2-CTA/SM kernel (`64 KiB` SMEM, `255` regs, `0 B` spill), and software-pipelined `EX2`/`PV`/`I2F` → **`234.4 TOPS` at 720p-class (`60K tok`, `62.9 ms`, `1.33×`), `228.6 TOPS` at 540p (`18.74 ms`, `1.17×` faster)** with end-to-end SSIM `0.9450` (540p) / `0.9468` (720p) vs `Flash H8`.

## 11. Why Single-Pass `grp256` INT8 MoE Lost to 2-CTA/SM Per-Token `64×256` `W_down` (`334 TOPS`)
- **Attempt**: Eliminating the `Tmp_h_bf16` HBM round-trip (`~150 ms/step`) by fusing `W_gate_up + SwiGLU7 + FWHT-256 -> per-256-block INT8` and consuming `H_scales_grp256` in `W_down`.
- **Measured Result**: Every `grp256` `W_down` variant regressed by `+118–228 ms/step` (`0.35–0.40 ms` vs v0.2 `0.244 ms / 334 TOPS`)!
- **Root Cause**: Per-256-group scaling requires holding both `int32_t acc_blk` AND `float facc` across K-groups. At `BN=256`, `64 + 64 = 128` accumulator regs push total usage to `230 regs`, halving SM occupancy from **2 CTAs/SM (`126 regs`) → 1 CTA/SM** (`0.402 ms`). Shrinking to `BN=128` fits 2 CTAs/SM (`117 regs`) but doubles `H_i8` HBM reads (`0.35 ms`). Similarly, `BM=128×BN=256` `W_gate_up` used `242 regs` (1 CTA/SM, `1.060 ms` vs v0.2 `0.819 ms`), and `epb=16` doubled kernel launch count (`+93.5 ms` vs `epb=32`).
- **Decision**: Keep v0.2's 2-CTA/SM per-token INT8 MoE (`epb=32`) as default (`MAGI2_MOE_V2=0` default, opt-in via `MAGI2_MOE_V2=1`).

## 12. Cross-Island FP8 A2A on S2H Flips 36-Layer Top-8 MoE Routing
- **Symptom**: Compressing both S2H and H2S cross-island A2A payloads to FP8 E4M3 (`MAGI2_A2A_FP8=all`) dropped 40-layer `v_video` cosine from `0.999` down to **`0.9708`** (failing the `0.995` parity gate).
- **Root Cause**: Quantizing MoE S2H inputs (fed into Top-8 routers across 36 layers) and Attention S2H Q/K inputs (before softmax) introduces discrete Top-8 expert routing flips that compound exponentially across 36 MoE layers.
- **Fix**: Restrict FP8 A2A to linear H2S outputs only (`MAGI2_A2A_FP8=h2s`), restoring 40-layer `v_video cos = 0.998931` (`v_audio cos = 0.999257`) while cutting `a2a_wait` from `576 → 548 ms`. Kept opt-in (`--a2a-fp8`) because 4-chunk pipelining already overlaps most BF16 A2A.

## 13. Keeping Layers 0–1 Dense Unlocks TaylorSeer First-Block Cache Hits Under `--sage-sparse`
- **Symptom**: When `--sage-sparse` ran across all 40 layers including the two leading dense input layers (`0, 1`), `--cache-mode Taylor` recorded **0 cache hits** at 720p because step-to-step sparse block-mask jitter inflated `h2` relative L1 above threshold.
- **Fix**: Force `layer_idx < _moe_first` (Layers 0 and 1, only 5% of attention) to stay dense Sage-2 v4. Immediately unlocked **4 TaylorSeer Cache HITs** (`0.87–0.89 s/step`) at 720p (`126.4 s` denoise, `2.65×` vs baseline) AND raised 720p SSIM from `0.9051 → 0.9356` (`0.9348` vs v0.2 Sage) while removing stray lens-flare artifacts.

## 14. `parallel.is_main()` Returns `True` on All Ranks After `dist.destroy_process_group()`
- **Symptom**: After tearing down NCCL prior to 4-GPU spatial-strip blending, all 4 ranks entered `if parallel.is_main():` and simultaneously blended/overwrote the same `.mp4` file!
- **Root Cause**: `parallel.rank()` falls back to `0` once `torch.distributed.is_initialized()` becomes `False`.
- **Fix**: Always capture `is_main_rank = parallel.is_main()` and `my_rank = parallel.rank()` **before** calling `dist.destroy_process_group()`.

## 15. `build_block_mask` SMEM WAR Races & Missing `-126.0f` Bisection Clamp
- **Symptom (pre-fix)**: The 16K block-sparse microbench `[24c]` measured `4.46 → 1.18 ms` (`3.78×`), 40-layer 540p `5F-92` `v_video` cosine sat at `0.9921`, and 720p Tier-2 SSIM/PSNR sat at `0.9179 / 23.94 dB`.
- **Root Cause**: Three write-after-read races on shared `s_wred` across consecutive block reductions in `k_sm80_sage_v4_build_block_mask` plus an unclamped bisection lower bound (`-1e30` from padded key blocks) skewed top-p threshold convergence and admitted excess/wrong blocks.
- **Fix**: Double-buffer `s_wred0[8]` / `s_wred1[8]` with barrier separation and clamp `lo = fmaxf(min_sc, -126.0f)` → 16K `[24c]` jumps to **`4.42 → 0.71 ms` (`6.25×`, 4K cos `0.9999`)**, 40-layer `5F-92` (with dense Layers 0–1) rises to **`v_video cos = 0.995710`** (`4,076.4 ms`, `1.192×` vs v0.2), and 720p Tier-2 jumps to **`SSIM 0.9356 / PSNR 27.94 dB` (`+0.0177 SSIM / +4.00 dB PSNR`, `Audio 0.9966`)**!

## 16. 720p Hybrid Pinned-CPU History Spill & 4-GPU Strip VAE Decode
- **Symptom (pre-fix)**: Keeping all 4 INT8 TaylorSeer buffers (`h2 + r0 + r1 + r2`) in VRAM at 720p peaked at `77.40 GiB` (against `79.30 GiB` usable HBM2e), triggered `310` PyTorch `expandable_segments` allocator retries, and inflated full E2E wall time to `236.4 s`.
- **Fix**: Require `3.2 GiB` VRAM headroom for full 4-buffer residency (`i8_full_need`), otherwise keep `h2 + r0` on GPU (`743 MiB`) and spill `r1/r2` (`743 MiB`) to reusable pinned CPU slots staged in 4096-row chunks on HITs → 720p peak drops to **`76.68 GiB`**, allocator retries drop **8× (`310 → 39`, `0` retries on HIT steps)**, and full E2E wall drops **`236.4 s → 169.3 s`** (`126.4 s` denoise, `0.87–0.89 s` Taylor HIT, `8.3 s` 4-GPU strip VAE decode). In `--serve-queue`, `finally: holder.reset_cache()` keeps `peak_vram = 66.91 GiB` steady across back-to-back jobs (zero VRAM leak).

## 17. Why `MoE v3` (`BM=64` 2-Stage + `grp256` + Blind `GPU_PLAN=1` + `epb=16`) Lost, While Champion 3-Stage Per-Token `MoE v3.1` Won (`-138 ms/step` AND Higher SSIM)
- **Attempt**: Experimental `MoE v3` (`MAGI2_MOE_V3=1`) shrunk `W_gate_up` to `BM=64` 2-stage tiles (`cp_wait<0>()`), added `grp256` per-256-group scaling, a blind 3-slice GPU planner (`MAGI2_MOE_V3_GPU_PLAN=1`), and `epb=16`.
- **Measured Result**: `MoE v3` regressed to **`2,418 ms`** with `GPU_PLAN=1` and **`2,226 ms`** with host plan, versus the `2,122 ms` v0.3 reference. Root causes: `BM=64` doubled `W_gu` HBM reads (`77 → 154 GB/step`); 2-stage `cp_wait<0>()` drained the pipeline on all 8 K-tiles; blind 3-slice `GPU_PLAN=1` launched `6,912` calls versus `1,199` exact host batches (`+192 ms` launch overhead); and `32×256 grp256` doubled `W_dn` reads plus `facc` folding (`+81 ms`).
- **Fix (Champion `MoE v3.1`, `MAGI2_MOE_V31=1` default ON)**: Keep v0.2's champion 3-stage `2 CTA/SM` tiles (`128×128` + `64×256`, `128 regs`, `0 B` spill, `epb=32`) while fusing inline `__ldg(Tok_idx)` gather, in-SMEM `sGate` coalesced `uint4` writeback, and SMEM-staged warp-per-row 128B coalesced FP32 `atomicAdd` scatter. This eliminated `moe_gather` (`-37.5 ms/step`) and `moe_scatter` (`-103 ms/step`), saved `~104 MiB` scratch VRAM, dropped 36-layer `moe_mlp` **`2,121.8 → 1,983.6 ms` (`-132 to -138 ms/step`)**, AND raised E2E SSIM vs `Flash H8` (`0.9450 → 0.9553` at 540p, `0.9468 → 0.9612` at 720p) by removing BF16 `W_down` truncation.

## 18. Why `MAGI2_SPLIT_PROJ=qkv` Beats `all`, `aux_s` SM Contention, and the `+2.15 GiB` `non_moe_qbuf` Load Leak
- **Symptom**: Splitting `mlp.split_linear` as well (`MAGI2_SPLIT_PROJ=all`) let Head 0 start early while `_aux_stream` (`_run_shared_mod_ffn`) was still executing, causing SM contention with `moe_route` (`+20.8 ms`). Launching `linear_g` before `qkv_c0` similarly caused SM contention (`37.2 ms`). Separately, keeping `non_moe_qbuf` alive across all 40 layers during `load()` leaked `+2.15 GiB` (`74.20 GiB` vs `72.05 GiB`).
- **Fix**: Schedule `linear_g` on `_aux_stream` AFTER `qkv_rest` + Chunk 0/1 DMA enqueue (dropping `attn_linear_g` from `37.2 → 7.5 ms`) and restrict splitting to `W_qkv` only (`MAGI2_SPLIT_PROJ=qkv` default), which cleanly wins on both Tier-1 (`4,332.3 ms`) and Tier-2 (`3,865.3 ms`). Per-layer `non_moe_qbuf` `pop()` + `del` + post-load `torch.cuda.empty_cache()` brought `rank0 allocated` back to `72.06 GiB` (`+0.01 GiB` net) and eliminated 720p Tier-1 `Fast` `expandable_segments` retries in `v0.4.0` (`0` warnings at `76.60 GiB`); in `v0.5.0` at `76.61 GiB / 79.30 GiB`, 720p Tier-1 `Fast` logs `46` non-fatal allocator retries while 720p Tier-2 `Taylor` retries dropped from `~41` (`v0.4.0`) to `18` (`v0.5.0`).

## 19. Stacking `MAGI2_A2A_FP8=h2s` on Top of `--sage-sparse` Fails the `0.995` Parity Gate
- **Symptom**: While `MAGI2_A2A_FP8=h2s` alone passes (`0.9989`) and `--sage-sparse --sage-top-p 0.92` alone passed in `v0.4.0` against the `v0.3.0` (`7A`) baseline (`0.9961–0.9971`), combining both stacks quantization and sparsity error and drops 40-layer `v_video` cosine to **`0.9911` (`< 0.995`)**. In `v0.5.0` Table 0 against `v0.4.0` (`8A`), `--sage-sparse --sage-top-p 0.92` measures `0.9879` (`8G0`) / `0.9926` (`8G1_sim64`) and uses a Tier-2 `--min-cosine 0.985` gate (while `FP8 h2s` drops it further and collapses audio waveform phase in `## 21`).
- **Decision**: FP8 A2A therefore remains default OFF; do not combine `--a2a-fp8` with `--sage-sparse` when targeting the strict `0.995` parity gate.

## 20. Adding a Single CTA-Uniform Early Return in a `128/128`-Reg Kernel Triggered `32/80 B` Spill
- **Symptom**: Adding `if (m0 >= row_end) return;` in `k_sm80_moe_gate_up_swiglu_i8_v31` (already packed at `128` regs for `2 CTAs/SM`) changed ptxas register allocation and caused `32 B` spill stores / `80 B` spill loads.
- **Fix**: `build_sm80_ext.sh`'s hard zero-spill gate caught it in 9 seconds; reverting that redundant check restored **`81/81` 0-spill**.

## 21. Gaussian Microbenchmarks Invert on Heavy-Tailed DiT Activations — & Always Check Audio Waveform Phase on A2A Quantization
- **Symptom**: Microbench `[36a]` on `randn()` showed `INT8 grp128` had `2.53×` lower L2 error than `FP8 E4M3`, yet on real 4-GPU MAGI-2 DiT H2S activations (`8E`) linear `INT8 grp128` collapsed `v_video` cosine to **`0.9936 (< 0.995)`** because single-channel outliers crush the other 127 channels, whereas logarithmic `FP8 E4M3` held `0.9989`.
- **Even Worse**: Once `Split-Out + sim64_bf16` hid H2S DMA, `MAGI2_A2A_FP8=h2s` saved only **`16 ms/step`** on Tier-2 while collapsing 44.1 kHz audio waveform phase correlation (`lag0_cos 0.9255 → 0.1580`)!
- **Lesson**: Keep exact BF16 A2A default on both Tier-1 and Tier-2, and always gate audio `lag0_cos` alongside video SSIM (see ## 26 for v0.6.0 Track F1 modality-aware opt-in `--a2a-fp8-mixed h2s`, which keeps audio/text exact BF16 and restores `lag0_cos` to `0.9986`).

## 22. GA100 XU-Pipe Stall in INT8-Staged MoE v3.2 vs 1-Pass `sim64_bf16` + 2D `G=8` Swizzle + Stride-72 Bank-Conflict Fix (`-132 ms/step`)
- **Symptom**: Adding per-64/128-col INT8 quantization into the `MoE v3.2` epilogue saturated GA100's 4-wide XU/SFU pipe (`+137 ms`), swamping the `~65 ms` HBM saving (`4,412–4,427 ms` vs `4,328 ms`).
- **Fix**: Stripping the INT8 epilogue (`mode=2 sim64_bf16`), keeping 1-pass `BM=128×BN=64+64` (`48 KiB` SMEM, FP32 Gate without `sGate` BF16 truncation), adding 2D `G=8` L2-swizzle, and padding `sOut` row stride `64 → 72` `uint16_t` (eliminating an 8-way `STS.32` SMEM bank conflict that alone was worth **`-43.7 ms/step`**!) dropped `moe_gu` from **`949.5 → 817.1 ms` (`-132.4 ms/step`)** and Step 2 wall (combined with Split-Out) to **`4,114.8 ms` (`-213.3 ms/step`; `-154.7 ms` over Split-Out alone)**.

## 23. Zero-Copy `/dev/shm` M2ST Strip IPC, Background AudioVAE Thread Context & Streaming FFmpeg (`-25% to -35%` Stage 4)
- **Pitfall (a) — Thread Context**: `ThreadPoolExecutor` worker threads do NOT inherit PyTorch `no_grad` or CUDA current device. Calling `set_device` + `with torch.no_grad():` is mandatory, and `gc.collect()` inside the background thread stalls CPU blending via the GIL.
- **Pitfall (b) — Hidden Copies**: `.tobytes()` duplicated `~1.8 GiB` RAM across 4 strips and `~700 MiB` in `_save_mp4`; zero-copy `.tofile(f)` + streaming `ffmpeg` stdin fixed both.
- **Pitfall (c) — `/dev/shm` Sizing**: A hardcoded `1 GiB` `/dev/shm` check risks `ENOSPC` at 720p 10s; compute `1.25× est_bytes + 256 MiB` dynamically.
- **Pitfall (d) — Teardown Races**: Wrap the entire decode + barrier + gather + blend in `try/finally` with `is_main_rank` captured pre-teardown, and validate the `M2ST` 28-byte header so leak-proof cleanup (`SHM_CLEAN`) is guaranteed across all runs.

## 24. Dedicated `_unpack_stream` Required for Async `W_down` Unpack (Never Share `_copy_stream` with Inter-Layer H2D Prefetch)
- **Symptom**: In `--serve-queue` (`30/36` resident) or 720p 25fps offloaded runs, `_acquire_moe_gpu_pack` queues `1.705 GiB` H2D prefetch for `layer+1` onto `_copy_stream`. Sharing `_copy_stream` for `MAGI2_MOE_ASYNC_UNPACK=1` serialized Head 0 Batch 0 behind the entire next-layer PCIe transfer.
- **Fix**: Use a dedicated `_unpack_stream` + upfront scratch allocation before `_decide_cache_vram()` + `record_stream` + `try/finally: main_s.wait_event()`; `[39b]` verified 16/16 iters bit-exact.

## 25. GA100 4-Wide MIO Codebook Saturation Law: Why In-Loop W4A8 GEMM (`130–198 TOPS`) Loses to 2-Pass Decode + TC GEMM (`215–406 TOPS`) for DiT `M ≥ 128`
- **Attempt (Tracks F3 `--moe-w4-fused` & F4 `--w4a8-cpp`)**: Fuse W4A8 unpack into the GEMM inner loop using ALU E4M3 decode, a warp-shuffle 16-entry codebook, `byte_perm`, and MMA-interleaved scheduling. Both kernels passed the hard zero-spill gate (`126–128` regs, `0 B` spill) and were bit-exact (`[40a] max_abs=0.0`, `[42a] cos=0.99999`); the 1-pass `D=6144/8192` FWHT path reached `1,441–1,505 GB/s`.
- **Measured Result**: In-loop W4A8 GEMM topped out at **`130–198 TOPS`**, versus **`215–406 TOPS`** for the 2-pass decode + Tensor Core GEMM path — only **`0.62×`** (dense) / **`0.44–0.65×`** (MoE) of the incumbent.
- **Root Cause (GA100 4-Wide MIO Pipe)**: On `sm_80`, each sub-partition has a narrow 4-wide MIO issue path feeding shared-memory/warp-shuffle/LDS-style operations. Every M-tile in a DiT GEMM (`M ≥ 128`, often `8×–64×` tiles per expert/weight block) repeats the same 16-entry codebook lookups and shuffle/decode instructions. Those lookups are *per-output-tile*, not per-weight, so the MIO pipe saturates while Tensor Cores sit partially idle. ALU E4M3 decode + warp-shuffle codebook reduces register pressure but does not create extra MIO throughput.
- **Why Decode `M ≤ 8` Wins While DiT Loses**: For small-batch decode (`M ≤ 8`), each weight is consumed by at most one/few rows, so the 16-entry codebook is looked up roughly once per weight and the kernel is HBM-bandwidth-bound — the fused path pays off. DiT runs have large M, so the same weight block is re-read/re-decoded across `8×–64×` M-tiles; MIO lookup cost grows with M while Tensor Core work grows too, and the ratio collapses.
- **What Replaced It (Ping-Pong Async `W_gu` + `W_dn` Unpack)**: Keep the 2-pass decode + TC GEMM data path, but hide unpack behind compute on a dedicated `_unpack_stream` (`_ev_unpack_start/done`, `_ev_gu_free/done`): overlap `unpack(W_dn[bi])` with `W_gu[bi]` and `unpack(W_gu[bi+1])` with `W_dn[bi]`. This cuts `moe_mlp_total` by **`-27.2 to -31.9 ms/step`** across Tier-1 (`9B`: `1,822.5 → 1,795.3 ms`) and Tier-2 (`9H`: `1,828.1 → 1,796.2 ms`), **bit-exact**, with **`0 GiB` extra VRAM** (`peak_vram = 74.75 GiB`). Promoted to default ON in v0.6.0 (`MAGI2_MOE_ASYNC_UNPACK=1`; opt-out `--no-moe-async-unpack`).
- **Decision**: Keep `--moe-w4-fused` / `--w4a8-cpp` opt-in OFF (`MAGI2_MOE_W4_FUSED=0`, `MAGI2_W4A8_CPP=0`). The hardware law is: use in-loop codebook decode only when `M` is tiny (decode), and use 2-pass decode + TC GEMM when `M ≥ 128`.

## 26. Track F1 Modality-Aware Mixed-Precision A2A: `rem0/rem1` vs `tx_r/rx_r` Buffer Addressing & Restoring 44.1 kHz Audio Phase (`0.1580 → 0.9986`)
- **Symptom**: v0.5's unguarded full-tensor FP8 A2A (`MAGI2_A2A_FP8=h2s`) quantized the entire H2S payload, collapsing 44.1 kHz audio waveform phase correlation to **`lag0_cos = 0.1580`** for only `-16 ms/step` once `Split-Out + sim64_bf16` hid H2S DMA.
- **Addressing Bug (`rem0/rem1` vs `tx_r/rx_r`)**: The mixed-precision kernel splits each rank's H2S payload into a contiguous video span plus an exact BF16 audio/text tail, then packs per-rank quarters into the wire buffer; `calc_mixed_layout` preserves BOTH the BF16 prefix (`head_bytes`) and suffix (`tail_bytes`) around that compressed video span. A 1-line quarter-indexing bug on H2S indexed `tx_r` / `rx_r` using the wrong quarter index relative to `rem0` / `rem1`: `rem0`/`rem1` are the two remote-island rank IDs whose quarters are being addressed, whereas `tx_r`/`rx_r` select which rank's video-span metadata describes those quarters. Each rank still passed local sanity checks, but rank `r` wrote/read a different quarter than its peer expected, corrupting cross-island video slices and breaking rank-symmetric validation. The fix indexes `tx_r`/`rx_r` by the actual rank quarter `r` matching `rem0`/`rem1` in both the sync and async paths, with symmetric `global_max_wire` validation across all 4 ranks.
- **Exact Video-Span vs Modality/Sequence Order Contract**: Only the contiguous **video token span per rank** (rows in sequence order, `valid` rows after padding) is compressed to FP8 E4M3 grp128; **100% of audio & text tokens stay exact BF16** across all 4 ranks. The decision key is the rank-symmetric `span_key = (step_idx, rows, valid)`, so every rank agrees on the span boundaries and wire size for each collective. The symmetric `global_max_wire` DMA loop exchanges the same byte count on every rank in both `magi2_a2a_run_fp8_mixed` and `magi2_a2a_run_async_fp8_mixed`.
- **Why `h2s` Preserves Both SSIM and Audio Phase**: `h2s` leaves S2H QKV and MoE router inputs in exact BF16 (no discrete Top-8 routing flips and no attention softmax phase distortion) and compresses only the linear H2S video tokens. Measured results: **540p (`h2s`) `Audio lag0_cos = 0.9986` (`env20ms_cos = 0.9998`)**; **720p (`h2s` + Taylor) `0.9900` (`env 0.9993`)**. Tier-2 `a2a_wait` drops `-64.9 ms` (`h2s`) to `-136.7 ms` (`all`); `9H` reaches **`3,598.0 ms` (`1.152×` vs `9A`, `-89.0 ms` vs `9E`)** with `cos = 0.9978 / 0.9965`.
- **Decision**: Recommend `--a2a-fp8-mixed h2s` for Tier-2 (keeps S2H QKV & MoE router exact BF16; gives both higher SSIM and higher AudioCos than `all`). Default remains `off` (`MAGI2_A2A_FP8_MIXED=0`).

## 27. Never Gate a Distributed Collective on Python `id(ctx)` (`pymalloc` Address Reuse Deadlock on Step 4)
- **Symptom**: The `profile_step.py` parity run passed because `profile_step.py` is a 4-GPU `torchrun` harness that creates a single persistent `Sequence` (`ctx`) and runs only 2 steps (`_step_idx` 0–1), never hitting the 16-step `pymalloc` address recycling seen in `run_4gpu.py`. Under `run_4gpu.py`, the run **deadlocked at Step 4** on a subset of ranks.
- **Root Cause**: The mixed-precision A2A fast path cached/gated participation using Python's `id(ctx)` (and object identity) as a key. CPython's `pymalloc` frees short-lived per-step `ctx` objects and reuses the same address on some ranks at different times. A subset of ranks observed a recycled `id(ctx)` that matched a stale cache entry while other ranks did not, so some ranks entered the collective and others skipped it — an immediate distributed deadlock at Step 4.
- **Fix (Rank-Symmetric Deterministic Key)**: Remove all Python object identity from collective control flow. Derive the decision deterministically from collective metadata identical on every rank: **`span_key = (step_idx, rows, valid)`**. All 4 ranks compute the same key from the same step/geometry, so participation and wire byte counts are rank-symmetric by construction. Also fixed the non-pipelined MoE A2A ordering to pass `order="moe"` so the non-pipelined fallback matches the span ordering and never diverges from the pipelined ranks.
- **Lesson**: Never use `id(obj)`, `is`, or cache keys derived from Python object addresses to decide whether a rank calls a collective. Use value-based, rank-symmetric metadata; add an explicit symmetric validation (`global_max_wire`, same `span_key` and shape) before every collective.

## 28. Track F2 Single-Slot Persistent Offload (`-1.71 GiB` Peak VRAM, 0 Allocator Retries, 4-Buf GPU TaylorSeer `0.90 → 0.81 s`) & Main-Stream Sync on `reset_cache()`
- **Symptom**: At 720p (`~63.3K` tokens), v0.5's per-layer double-buffered H2D allocation needed two transient `1.705 GiB` offload slots. Peak VRAM sat at `76.61 GiB` (Tier-1 `Fast`) / `76.62 GiB` (Tier-2 `Taylor`), logging **`46` (T1) / `18` (T2)** non-fatal `expandable_segments` allocator retries, and forced TaylorSeer `r1/r2` history to spill to pinned CPU (`HIT = 0.90 s`).
- **Fix (ONE Persistent Slot)**: Replace per-layer double-buffered allocation with ONE persistent **`1.705 GiB`** GPU offload slot synchronized via `_ev_offload_ready` / `_ev_offload_free`. With `34/36` MoE layers resident + 1 slot = **`35` VRAM layers**, peak VRAM drops **`-1.71 GiB`** for T1 Fast (`76.61 → 74.90 GiB`) and **`-0.95 GiB`** for T2 Taylor (`76.62 → 75.67 GiB`), eliminating **all `46` (T1) / `18` (T2) allocator retries** (`0` retries), and unlocking **4-buffer GPU-resident INT8 TaylorSeer** (720p HIT latency **`0.90 s → 0.81 s`**). At 540p, `36/36` layers are resident so the single-slot path is a zero-overhead no-op. Default ON in v0.6.0 (`MAGI2_SINGLE_SLOT_OFFLOAD=1`; opt-out `--no-single-slot-offload`). Smoke check (`9A` with `--resident-moe-layers 34`): `peak_vram = 73.05 GiB` (`-1.70 GiB`), `cos = 0.9989 / 0.9997`.
- **PCIe Contention Insight**: At 540p all 36 layers are resident, so there is no H2D traffic and single-slot sync is irrelevant. At 720p the `1.705 GiB` H2D layer load is hidden behind long attention compute; the real cost of double-buffering was allocator churn/VRAM fragmentation, not PCIe bandwidth. A single slot with event handoff keeps the DMA overlapped without doubling peak allocation.
- **`reset_cache()` Main-Stream Sync Requirement**: `reset_cache()` must synchronize the `current_stream` / `_ev_offload_free` (wait for the offload slot's in-flight H2D and consumer work on the copy/unpack streams) **before** clearing `_offload_slot_layer`. Clearing the slot reference while an event or async H2D is still pending lets a later layer reuse/free the slot mid-flight, causing a race or stale-layer read. Event-based sync before clearing guarantees the slot is quiescent and is safe across `--serve-queue` job boundaries.

## 29. Track F5c `flash-linear-attention` (`fla-core`) on `Qwen3.5-27B`: `+67 s` Cold Triton JIT Tax on an I/O-Bound `stream_layers` Encoder
- **Experiment**: Installed `fla-core==0.6.2` on `transformers 5.17.0` for the `Qwen3.5-27B` text encoder path and benchmarked cold and warm runs.
- **Measured Result**: Cold start **`75.0 s`** — a **`+67 s`** Triton JIT compilation tax over the ~`8 s` baseline. Warm runs were **`8.7–8.8 s`** with `fla` versus **`7.6–8.0 s`** without `fla` (still slower even after JIT cache warmup).
- **Root Cause**: `stream_layers=True` streams the encoder layer weights (`16.6 GiB` total) over PCIe/NVMe per run; the path is **I/O-bound**, not compute-bound. `fla-core` kernels cannot reduce the `16.6 GiB` transfer and add kernel-launch/compile overhead; the cold-start Triton JIT cost is pure wall-clock loss on a server that starts fresh per job.
- **Decision**: Uninstalled `fla-core` and reverted to the baseline encoder path (`7.6–8.0 s` warm). Lesson: for `stream_layers=True` encoders, measure the I/O roofline first and always benchmark cold-start JIT; fused attention libraries only help compute-bound layers, not weight-streaming I/O.
