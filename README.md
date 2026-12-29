<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 Zero-Spill SM80 C++ EP=4/SP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-3%20TU%20%2F%2047%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  All-VRAM <b>Ulysses SP=4 + MoE EP=4</b> inference engine, a <b>3-TU zero-spill <code>sm_80</code> CUDA C++ engine</b> (<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>, <b>47 C ABI exports</b>, <code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code> gate), and <b>Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA <code>all_to_all</code></b> for <b>MAGI-2</b> (<code>482B / 27B active audio-video DiT · W4A8 · 36/36 MoE resident in VRAM</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  <b>v0.2</b> cuts <b>540p 1-step from <code>5,869.7 ms</code> → <code>5,426.8 ms</code> (Track A lossless, <code>1.08×</code>) → <code>4,798.3 ms</code> (Track A + B1 <code>--moe-int8</code>, <b><code>1.22×</code> vs v0.1</b>, <b><code>1.83×</code> vs PyTorch baseline <code>~8.76 s</code></b>, <code>74.79 GiB</code> peak VRAM)</b> and <b>16-step 540p denoise from <code>97.6 s</code> → <code>79.5 s</code> (<code>-18.1 s</code>, <b><code>1.23×</code></b>, <code>74.77 GiB</code>, <code>SSIM 0.9557 / PSNR 30.62 dB / Audio waveform cos 0.9488</code>)</b>; <b>VRAM First-Block Cache (<code>cache=Fast</code>)</b> drops per-step miss overhead from <code>+1.03 s/step</code> (PCIe pinned RAM) to <code>+0.05 s/step</code> (<code>81.2 s</code> denoise, <code>SSIM 0.9567 / PSNR 31.39 dB</code>).
</p>

---

## Highlights & Key Engineering Wins

### v0.2: 3-TU Zero-Spill SM80 C++ Engine, Track A/B1/B2

- **3-TU Zero-Spill SM80 C++ Engine (`47` C ABI exports, `0 bytes stack / 0 bytes spill / 0 bytes lmem`)**:
  - `magi2_sm80_ext.cu` (v0.1 fused kernels + Dual-Island A2A), `magi2_moe_int8.cu` (Track B1 INT8 MoE), and `magi2_sage_attn.cu` (Track B2 experimental SageAttention-2) compile into one `libmagi2_sm80.so`; `build_sm80_ext.sh` fails automatically on any nonzero stack/spill/lmem.
- **Track A — 2-Chunk Attention + 4-Head MoE Async Dual-Island A2A Pipeline (lossless, `1.08×` 1-step)**:
  - Splits attention into 2 chunks and MoE into 4 heads, overlapping `dual_island_all_to_all_async` / `dual_island_all_to_all_wait` with compute via a zero-sync runtime (`_a2a_pool`, `_sage_ws` reusable scratch).
  - **VRAM First-Block Cache**: keeps the first-block cache in VRAM instead of PCIe pinned RAM, cutting `cache=Fast` miss overhead from `+1.03 s/step` to `+0.05 s/step` (`81.2 s` 16-step denoise, `SSIM 0.9567 / PSNR 31.39 dB`).
- **Track B1 — `--moe-int8` Fused W4A8 INT8 MoE (`1.22×` 1-step, `1.23×` 16-step)**:
  - SM80 PTX `m16n8k32` INT8 MoE (`fwht256_to_i8_blk256`, `moe_gate_up_swiglu_fwht_i8`, `moe_down_i8_blk256`) with per-token INT8 activation & per-channel weight scaling; recommended default on 4-GPU 270 W TDP (`4,798.3 ms` 1-step, `79.5 s` denoise, `74.79 GiB` peak VRAM).
- **Track B2 — `--attention-backend "Sage H8"` (experimental)**:
  - SM80 `u8×s8` SageAttention-2 (`sage_attn_d128_cpp`) with `--sage-dense-steps` leading exact Flash H8 steps to protect speech & layout. Experimental only: **Flash H8 + `--moe-int8` remains the recommended default** on 4-GPU 270 W TDP.
- **Stage 4 Parallel Multi-Clip Decode**: `--samples` distributes TurboVAED + EAR_VAE decode across all 4 ranks after NCCL teardown, avoiding a watchdog barrier across uneven decode durations.

### v0.1 Foundation

- **Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA `all_to_all` (`1.41–1.43×` vs NCCL, bit-exact)**:
  - Dynamically discovers NV12 peer pairs (`cudaDeviceCanAccessPeer`) and GPU NUMA sockets (`/sys/bus/pci/devices/<bdf>/numa_node`).
  - Transfers intra-island quarters over NVLink IPC on a dedicated `s_nvlink` stream (`~0.2 ms`) completely overlapped with 4-slot `2 MiB`-chunked full-duplex Copy-Engine DMA (`s_d2h` local-NUMA `/dev/shm` writes ∥ `s_h2d` remote-NUMA reads + 1-warp `ld.acquire.sys`/`st.release.sys` barrier, zero CPU proxy threads).
  - Packs `Q + K + V` (fusing `v[inv_perm]`) into a **single `all_to_all`** per attention block (`120 → 40` calls/step).
- **Zero-SMEM Warp-Butterfly Kronecker `H4⁴` SwiGLU7 + FWHT-256 (`3.05×` microbench, `2.68×` E2E)**:
  - Exploits `H4 = J - 2·anti_diag`, collapsing `256`-dim ConvRot Hadamard into pure register + warp-shuffle butterfly (`34` regs, `0 B` SMEM, `0 B` spill, zero `H256` matrix loads) at **`1,642 GB/s`** (`0.254 ms` vs Triton `0.776 ms`).
- **4-Stream LPT-Balanced `cuBLAS` BF16-TC MoE GEMM + Zero-Alloc `epb=32` Path**:
  - Dedicated 4-stream `cublasHandle_t` pool (`16 MiB` total workspace) with descending longest-processing-time-first (LPT) scheduling and pure GPU `cudaEventRecord`/`cudaStreamWaitEvent` fan-out/fan-in (zero host sync), reaching **`174 TFLOPS` (`W_gate_up`) / `198 TFLOPS` (`W_down`)** on 122-SM silicon.
  - Switching `experts_per_batch=32` (`hot_limit=48,000`) eliminates 8× slicing and 288× `512 MiB` dynamic `W_down` allocations while keeping `720p` peak VRAM at **`76.16 GiB`**.
- **Exact 3-Part BF16-TC MoE Router (`E=256, top_k=8`, `5.03×` microbench, `4.62×` E2E)**:
  - Splits FP32 router weights into `(W_hi, W_mid, W_lo)` BF16 (24-bit FP32 mantissa) + 1-warp register Top-8 selection (`43` regs, `0` spill, `99.9991%` exact Top-8 match), cutting `moe_route` from `181.2 ms → 39.2 ms/step` with **zero extra VRAM** via scratch aliasing.
- **1-Pass `cp.async` + 2-Part BF16-TC mHC `pre` (`5.77×` E2E, `0 MiB` extra VRAM)**:
  - Directly inspired by `dsv41-tp4-nvlink-170hx`'s `sm80_prefill_mhc.cu`: reads `[T, 24576]` once via `cp.async` + `mma.sync.m16n8k16` + `sum_sq` (`54` regs, `0` spill), replacing FP32 weights in-place (`343.3 ms → 59.5 ms/step`).
- **100% Hidden `shared + modality` FFN + Zero-Spill Attention/Norm Fusion**:
  - Launches unchunked (`token_chunk=8192`) `shared + modality` FFN on `_aux_stream` right after enqueueing `moe_comm` DMA, hiding **`137 ms/step`** behind idle SMs during PCIe DMA (`~0 ms` exposed).
  - Fuses modality-aware `RMSNorm` (`12.8×`), `qk_norm + inv_perm + RoPE` (`6.4×`), direct HND QKV unpack, `Flash H8` sink rescale (zero FP32 temps), and `h2s + perm + sigmoid_gate` (`6.2×`).
- **Fixed GPU-Chunked First-Block Cache + Resilient Prompt Enhancer**:
  - Replaces the 4.8 GiB VRAM-spiking / CPU-bound cache diff & residual add with 1024-row chunked GPU kernels + reusable pinned buffers (`4.35 s → 1.22 s` on 720p Cache HIT, `480 MiB` overhead).
  - Includes `pe_client.py` supporting official MAGI-2 T2V/I2V prompt enhancement over any OpenAI-compatible or LiteLLM endpoint with streaming + `json_object` fallback.

---

## Benchmarks (4× NVIDIA CMP 170HX 80GB @ `270 W` PL)

<p align="center">
  <img src="assets/benchmarks-en.svg" alt="MAGI-2 W4A8 Optimization Breakdown on 4x CMP 170HX" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 512 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` SMs, `79.30 GiB` usable HBM2e @ `1,949 GB/s`, `270 W` power limit, Dual-NV12 islands `{0,1}` on NUMA 0 and `{2,3}` on NUMA 1, `4× PCIe Gen3 x16`). `CUDA_DEVICE_ORDER=PCI_BUS_ID`, PyTorch `2.14.0+cu126`, `nvcc 12.4`, `36/36` MoE layers VRAM-resident. All numbers below are real live 4-GPU measurements with identical prompts and `seed=42`.

### 0. v0.2 Verified Measurements (540p, `Flash H8`, `cache=Off`)

| Configuration | 1-Step (`Step 2`) | vs v0.1 | 16-Step Denoise | Peak VRAM / GPU | Quality |
|---|---:|---:|---:|---:|---|
| PyTorch baseline | `~8,760 ms` | `0.67×` | — | — | reference |
| v0.1 (`SM80_CPP=1`, no pipeline) | `5,869.7 ms` | `1.00×` | `97.6 s` (`5.86–6.08 s/step`) | `75.09 GiB` | `SSIM 0.9557 / PSNR 30.62 dB / Audio cos 0.9488` |
| v0.2 Track A lossless | `5,426.8 ms` | `1.08×` | — | — | lossless parity |
| **v0.2 Track A + B1 (`--moe-int8`)** | **`4,798.3 ms`** | **`1.22×`** (**`1.83×` vs PyTorch**) | **`79.5 s`** (`4.74–4.93 s/step`, **`-18.1 s`, `1.23×`**) | **`74.77–74.79 GiB`** | `SSIM 0.9557 / PSNR 30.62 dB / Audio waveform cos 0.9488` |
| v0.2 + VRAM First-Block Cache (`cache=Fast`) | — | — | **`81.2 s`** (`+0.05 s/step` miss overhead vs `+1.03 s/step` pinned RAM) | — | `SSIM 0.9567 / PSNR 31.39 dB` |

### 1. End-to-End Video + Audio Generation (16 Denoise Steps, 12.5 fps, 5 s)

| Workload | Baseline (Triton + NCCL) | **Optimized (`v0.1.0`)** | **Speedup** | Peak VRAM / GPU |
|---|---:|---:|---:|---:|
| **540p T2V Pure Lossless** (`896×512`, `Flash H8`, `cache=Off`) | `141.7 s` (`8.24–8.54 s/step`) | **`97.6 s`** (**`5.86–6.08 s/step`**) / **v0.2 `--moe-int8`: `79.5 s`** (**`4.74–4.93 s/step`**) | **`1.45×`** (`-44.1 s`) / **v0.2 `1.78×`** (`-62.2 s`) | `75.09 GiB` / **v0.2 `74.77 GiB`** |
| **540p Warmup Step 1** (Cold JIT / Kernel Load) | `23.64 s` | **`8.27 s`** | **`2.86×`** | `75.09 GiB` |
| **720p I2V** (`1280×720`, `63,319 tok`, `cache=Fast`) | `335.0 s` (`22.5 s` full / `4.35 s` HIT) | **`216.1 s`** (**`14.7 s` full / `1.22 s` HIT**) | **`1.55×`** (`-118.9 s`) | `76.16 GiB` |
| **2-Clip Batch Total Wall** (`540p + 720p I2V`, 1 DiT load) | `~545 s` (`9m 05s`) | **`360.3 s`** (`6m 00s`) | **`1.51×`** (`-3m 05s`) | `36/36` VRAM |

### 2. 40-Layer Per-Operator Ledger (`540p`, `valid=32,344`, Same-Boot ABBA via `profile_step.py`; v0.2 = 3 TUs / 47 C ABI exports, 0 B spill)

| Operator Category | Calls | Baseline (`SM80_CPP=0`) | **Optimized (`SM80_CPP=1`)** | **Speedup** | Regs / Spill |
|---|---:|---:|---:|---:|---:|
| **Profiled Step 2 Wall Total** | 40 L | `8,372.7 ms` | **`5,951.7 ms`** (`5.86 s` uninst.) | **`1.41×`** | **17/17 0 B** |
| `attn_flash_h8` (PyTorch FA2) | 40 | `1,692.3 ms` | `1,664.9 ms` (~87% TC peak) | `1.02×` | bundled FA2 |
| `attn_comm` + `moe_comm` | 232 → 152 | `1,734.1 ms` | **`1,407.2 ms`** (Rank 3: `1,226 ms`) | **`1.23×`**\* | `11 r / 0 B` |
| `moe_grouped_mm` | 4,832 → 2,398 | `1,525.0 ms` | **`1,385.9 ms`** (`174/198 TF`) | **`1.10×`** | 4s LPT cuBLAS |
| `moe_swiglu_had` (FWHT-256 `H4⁴`) | 2,416 → 1,199 | `745.0 ms` | **`278.4 ms`** (`1,642 GB/s`) | **`2.68×`** | `34 r / 0 B` |
| `moe_unpack` (`uint4` + LUT) | 576 → 2,304 | `415.0 ms` | **`206.1 ms`** (`1,617 GB/s`) | **`2.01×`** | `27 r / 0 B` |
| `moe_glue` (scatter/gather/sort) | — | `767.1 ms` | **`331.1 ms`** | **`2.32×`** | `32 r / 0 B` |
| `mhc_pre` (1-pass 2-part MMA) | 80 | `343.3 ms` | **`59.5 ms`** | **`5.77×`** | `54 r / 0 B` |
| `moe_route` (`E=256`, 3-part TC) | 36 | `181.2 ms` | **`39.2 ms`** (`99.9991%` match) | **`4.62×`** | `43 r / 0 B` |
| `moe_shared_mod` (overlapped) | 36 | `137.4 ms` | **`~0 ms`** (hidden behind DMA) | **Hidden** | `_aux_stream` |
| `attn_norms / rope / gate` | 40 | `~423 ms` | **`~250 ms`** | **`1.69×`** | `26–64 r / 0 B` |

*\*Note: Standalone 4-GPU `DualIslandA2A` beats NCCL by `1.41–1.43×`; inside the full step, Rank 0 (`122` SMs) waits ~`150–180 ms/step` at barriers due to heterogeneous `122/124/128`-SM silicon binning and Rank-3 audio/text modality tail.*

### 3. Standalone 4-GPU `DualIslandA2A` vs NCCL `all_to_all_single` (`torch.equal == True`)

| Payload (Total across 4 quarters) | Cross-Island / GPU | NCCL `all_to_all_single` | **Dual-Island DMA (`local_wr`)** | **Speedup** | Cross-Island BW/GPU |
|---|---:|---:|---:|---:|---:|
| `Attn K/V` 540p (`15.8 MiB`) | `7.53 MiB` | `1.249 ms` | **`1.052 ms`** (`1 MiB` chunk) | **`1.19×`** | `7.51 GB/s` |
| `Attn O / MoE H` 540p (`126.3 MiB`) | `60.25 MiB` | `9.562 ms` | **`6.786 ms`** (`2 MiB` chunk) | **`1.41×`** | `9.31 GB/s` |
| **Fused `QKV` 540p (`157.9 MiB`)** | `75.31 MiB` | `12.060 ms` (3 calls) | **`8.443 ms`** (1 call) | **`1.43×`** | `9.35 GB/s` |
| `Attn O / MoE H` 720p (`247.3 MiB`) | `117.94 MiB` | `18.543 ms` | **`12.982 ms`** (`2 MiB` chunk) | **`1.43×`** | **`9.53 GB/s`** |

---

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Dual-Island NV12 + 4-Slot Full-Duplex DMA Architecture" width="100%"/>
</p>

- **Physical Roofline Check**: At `5.86 s/step` (`540p`, v0.1), the top 3 blocks are now pinned near hardware limits: `Flash H8` (`1.66 s`, ~87% BF16 TC peak), `Dual-Island DMA` (`1.23–1.41 s`, ~94% PCIe Gen3 + QPI wire speed), and 4-stream `cuBLAS` MoE GEMM (`1.39 s`, `174–198 TFLOPS`) — together **75%** of total step latency. v0.2 Track A overlaps the 2-chunk attention / 4-head MoE async A2A pipeline (`5,426.8 ms`), and Track B1 `--moe-int8` replaces the BF16-TC MoE GEMM with SM80 `m16n8k32` INT8 (`4,798.3 ms`).
- **Numerical & Visual Parity**: Layer 0/1/2 parity `cosine = 1.0000`, `rel_L2 = 0.009` (single BF16 ULP); full 40-layer output `v_video cosine = 0.99949`, `v_audio cosine = 0.99954`; 540p & 720p MP4 visual keyframes and stereo 44.1 kHz audio RMS match baseline cleanly. v0.2 16-step `--moe-int8` output: `SSIM 0.9557 / PSNR 30.62 dB / Audio waveform cos 0.9488`; `cache=Fast`: `SSIM 0.9567 / PSNR 31.39 dB`.

---

## Quickstart

### 1. Prerequisites & Directory Layout
```bash
# Expected layout (configurable via MAGI2_ROOT / MAGI2_MODELS_DIR env vars):
#   $MAGI2_ROOT/
#     ├── MAGI-2/              # https://github.com/SandAI-org/MAGI-2
#     ├── MAGI-2-ComfyUI/      # ComfyUI MAGI-2 W4A8 backend (with comfy-kitchen installed)
#     ├── magi2_4gpu/          # this repository's magi2_4gpu/ directory
#     └── venv/                # Python 3.12 + PyTorch (CUDA 12.x) + triton + comfy-kitchen + ffmpeg
```

### 2. Build the Zero-Spill SM80 CUDA C++ Extension
```bash
cd magi2_4gpu
bash build_sm80_ext.sh
# Fails automatically if ANY kernel reports >0 bytes stack frame or register spill!
```

### 3. Verify Tier-1 Kernels (Single GPU)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. Run 4-GPU Video + Audio Generation
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# Recommended v0.2 default: 540p T2V with Track A + B1 INT8 MoE (16 steps, ~79.5s denoise)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --attention-backend "Flash H8" --moe-int8 --cache-mode Off \
  --output ./outputs/out_540p.mp4

# Optional v0.2 flags:
#   --no-pipe-a2a                       disable Track A async A2A pipeline (v0.1 lossless path)
#   --attention-backend "Sage H8"       experimental Track B2 SM80 u8xs8 SageAttention-2
#   --sage-dense-steps 2                leading exact Flash H8 steps before Sage H8
#   --samples samples.json              multi-clip batch with Stage 4 parallel multi-GPU decode
#   --min-cosine 0.998                  profile_step.py parity gate (exit 1 on NaN / below threshold)

# 720p I2V with fast GPU-chunked First-Block Cache (~216.1s denoise)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --attention-backend "Flash H8" --cache-mode Fast \
  --output ./outputs/out_720p_i2v.mp4

# Optional: Enable T2V/I2V Prompt Enhancement via any OpenAI-compatible / LiteLLM endpoint
cp magi2_4gpu/.pe.env.example magi2_4gpu/.pe.env && chmod 600 magi2_4gpu/.pe.env
# Edit magi2_4gpu/.pe.env, then omit --no-enhance
```

### 5. Same-Boot ABBA Profiling & Parity Gate
```bash
# Baseline (pure Triton + NCCL)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SM80_CPP=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 128 --token-chunk 2048 --save-out ./parity_off.pt

# Optimized (SM80 C++ + Dual-Island DMA + Track A + B1, strict parity gate)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SM80_CPP=1 MAGI2_PIPE_A2A=1 MAGI2_MOE_INT8=1 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --token-chunk 8192 --moe-int8 --compare-out ./parity_off.pt --min-cosine 0.995
```

---

## Pitfalls & Verified Dead-Ends

See [docs/PITFALLS.md](docs/PITFALLS.md) for the complete list of hard-won 4× CMP 170HX findings, including:
- Why missing `CUDA_DEVICE_ORDER=PCI_BUS_ID` silently scrambles NV12 pairs and inverts NUMA pinning on heterogeneous-SM 170HX cards (`128/128/124/122`).
- Why dense `H256` Tensor Core MMA (`1.02 ms`), fused `W_down + atomic scatter` (`0.85 ms`), remote-NUMA D2H writes (`15.3 ms`), and `torch._grouped_mm` (`13.8–33.0 TFLOPS`) all lost in empirical microbenchmarks and were rejected.
- How we eliminated the 720p `cache=Fast` `4.8 GiB` VRAM spike and `2.7 s/step` CPU bottleneck.

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for full upstream attributions to [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2), `MAGI-2-ComfyUI` / `comfy-kitchen`, and sibling 4× CMP 170HX engines [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) and [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
