<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 Zero-Spill SM80 C++ EP=4/SP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-51%2F51%20%7C%2047%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  All-VRAM <b>Ulysses SP=4 + MoE EP=4</b> inference engine, a <b>3-TU zero-spill <code>sm_80</code> CUDA C++ engine</b> (<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>, <b>51/51 kernels · 47 C ABI exports</b>, <code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code> gate), and <b>Async Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA <code>all_to_all</code></b> for <b>MAGI-2</b> (<code>482B / 27B active audio-video DiT · W4A8 · 36/36 MoE resident in VRAM</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  <b>v0.2.0 (Default 4D Stack: Track A Pipe A2A + Track B1 INT8 MoE + Track B2 <code>u8×s8</code> Sage-2 w/ 2-step Flash warmup)</b> cuts <b>540p 16-step denoise from <code>141.7 s</code> → <code>97.6 s</code> (v0.1) → <code>79.7 s</code> (<b><code>1.78×</code> vs baseline</b>, <code>4.80 s/step</code>, <code>74.77 GiB</code>, <code>SSIM 0.9740 / PSNR 36.40 dB / Audio cos 0.9995</code>)</b> and <b>720p I2V (<code>cache=Fast</code>) from <code>335.0 s</code> → <code>216.1 s</code> (v0.1) → <code>184.2 s</code> (<b><code>1.82×</code> vs baseline</b>, <code>12.5 s</code> full / <code>1.17 s</code> HIT, <code>75.89 GiB</code>, <code>SSIM 0.9580 / PSNR 30.89 dB / Audio cos 0.9957</code>)</b>.
</p>

---

## Highlights & Key Engineering Wins

### v0.2.0: Default 4D Stack (Track A + B1 + B2) & 3-TU Zero-Spill SM80 Engine

- **3-TU Zero-Spill SM80 C++ Engine (`51/51` `__global__` kernels · `47` C ABI exports · `0 bytes stack / 0 bytes spill / 0 bytes lmem`)**:
  - `magi2_sm80_ext.cu` (Track A async Dual-Island A2A + fused norms/mHC/router/counting-sort), `magi2_moe_int8.cu` (Track B1 INT8 MoE), and `magi2_sage_attn.cu` (Track B2 `u8×s8` SageAttention-2) compile in parallel into `libmagi2_sm80.so` with an atomic link step; `build_sm80_ext.sh` fails automatically on any nonzero stack/spill/lmem.
- **Track A — 2-Chunk Attention + 4-Head MoE Async Dual-Island A2A Pipeline (lossless, `1.087×` 1-step)**:
  - Splits attention into 2 chunks (`8 Q + 1 KV` heads, preserving GQA 8:1 L2 reuse) and MoE into 4 heads, overlapping `dual_island_all_to_all_async` / `dual_island_all_to_all_wait` (~50% comm hidden) via a zero-sync runtime (64-slot event-fenced tile/e_ids rings, shared zero-alloc `_a2a_pool`, async `counts_pin` overlap).
  - **VRAM First-Block Cache**: 4-rank consensus keeps the first-block cache in VRAM on 540p (cutting `cache=Fast` miss overhead **20.6×** from `+1.03 s/step` → `+0.05 s/step`) while falling back cleanly to pinned CPU RAM at 720p (`75.89 GiB` peak, `-0.27 GiB` lower than v0.1).
- **Track B1 — Fused W4A8 INT8 MoE (default ON; `--no-moe-int8` to disable)**:
  - SM80 PTX `m16n8k32` INT8 MoE (`BM=128×BN=128` 3-stage 1-sync fused Gate/Up+SwiGLU7, `BM=64×BN=256` Down reaching **258 TOPS** by halving `H_i8` HBM traffic, and `uint4` 16-elem-group W4A8→INT8 unpack at **1,466 GB/s**), with per-token INT8 activation & per-channel weight scaling (**`1.33×`** vs cuBLAS BF16 in Tier-1).
- **Track B2 — SM80 `u8×s8` SageAttention-2 (`Sage H8`, default ON w/ `--sage-dense-steps 2`; `--attention-backend "Flash H8"` for `4C`)**:
  - Full INT8 `QK^T` + native SM80 unsigned×signed `mma.sync.m16n8k32.s32.u8.s8.s32` (`P ∈ [0,255]`, `V ∈ [-127,127]`) with exact sink + `K_mean` + `V_mean` compensation, exact tail-block padding masking, and 64-CTA parallel KV stats (`0.09 ms`).
  - Matches or edges out `Flash H8` at 720p (`184.2 s` vs `184.5 s`, `-0.27 GiB` lower VRAM than v0.1) while achieving **40-layer parity `v_video cos=0.99954 / v_audio cos=0.99972`** and **16-step 540p `SSIM 0.9740 / PSNR 36.40 dB / Audio cos 0.9995`**.
- **Stage 4 Parallel Multi-Clip Decode**: `--samples` validates unique outputs and distributes TurboVAED + EAR_VAE decode across all 4 ranks after NCCL teardown, avoiding a watchdog barrier across uneven decode durations.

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

### 0. v0.2.0 Same-Boot 4-GPU ABBA Matrix (`540p`, `valid=32,344`)

| Configuration | Step 2 Wall Time | vs v0.1 | Peak VRAM / GPU | 40-Layer Parity (`v_video` / `v_audio` cos) |
|---|---:|---:|---:|---|
| `4A` v0.1 reference (`SM80_CPP=1`, no pipeline) | `5,865.8 ms` | `1.000×` | `74.99 GiB` | Reference (repeat jitter `0.9998 / 0.9997`) |
| `4B` + Track A lossless (`Pipe A2A`) | `5,395.6 ms` | `1.087×` (`-470 ms`) | `75.15 GiB` | `0.999425` / `0.999644` |
| `4C` + Track A + B1 (`Flash H8 + INT8 MoE`) | **`4,817.2 ms`** | **`1.218×`** (`-1,049 ms`) | **`74.74 GiB`** | `0.999136` / `0.999625` |
| **`4D` Default (`u8×s8 Sage H8 + INT8 MoE`)** ⭐ | **`4,884.8 ms`** | **`1.201×`** (`-981 ms`) | **`74.78 GiB`** | **`0.999536` / `0.999719`** |

### 1. End-to-End Video + Audio Generation (16 Denoise Steps, 12.5 fps, 5 s)

| Workload | Baseline (Triton + NCCL) | `v0.1.0` (`Flash H8`) | **`v0.2.0` (`4C` Flash / `4D` Default)** | **Speedup vs Baseline** | Peak VRAM / GPU | End-to-End Fidelity vs v0.1 |
|---|---:|---:|---:|---:|---:|---|
| **540p T2V** (`896×512`, `cache=Off`) | `141.7 s` (`8.40 s/st`) | `97.6 s` (`5.86–6.08 s/st`) | **`79.5 s` (`4C`) / `79.7 s` (`4D`)** (`4.74–4.94 s/st`) | **`1.78×`** (`-62.0 s`) | **`74.77 GiB`** | **`4D`: SSIM `0.9740` · PSNR `36.40 dB` · Audio `0.9995`** |
| **540p T2V** (`cache=Fast`, VRAM Cache) | `~150 s` | `103.7 s` (`+1.03 s/st` miss) | **`81.2 s`** (`+0.05 s/st` miss, **20.6×** less) | **`~1.85×`** | `75.88 GiB` | SSIM `0.9567` · PSNR `31.39 dB` |
| **540p Cold Step 1** (Warmup / JIT) | `23.64 s` | `8.27 s` | **`6.72 s`** (`4C`) / **`6.81 s`** (`4D`) | **`3.52×`** | `74.72 GiB` | Precompiled 3-TU `.so` |
| **720p I2V** (`1280×720`, `63,319 tok`, `cache=Fast`) | `335.0 s` (`22.5 s` / `4.35 s` HIT) | `216.1 s` (`14.7 s` / `1.22 s` HIT) | **`184.5 s` (`4C`) / `184.2 s` (`4D`)** (`12.5 s` / **`1.17 s` HIT**) | **`1.82×`** (`-150.8 s`) | **`75.81–75.89 GiB`** | **`4D`: SSIM `0.9580` · PSNR `30.89 dB` · Audio `0.9957`** |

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

- **Physical Roofline Check**: At `4.82–4.88 s/step` (`540p`, v0.2), every major kernel sits at 95–99% of CMP 170HX's physical 270 W ceiling: `Flash H8` (`214.7 TFLOPS` vs `216.3 TF` cuBLAS), `W_down` INT8 (`258 TOPS`), `W4A8→INT8` unpack (`1,466 GB/s` HBM2e), `FWHT-256→INT8` (`1,338 GB/s`), and `Dual-Island Async A2A` (~50% overlapped). At 720p (`63,319` tokens), `u8×s8` Sage-2 (`184.2 s`) overtakes `Flash H8` (`184.5 s`) as $O(N^2)$ attention dominates $O(N)$ quantization overhead.
- **Numerical & Visual Parity**: Full 40-layer parity for default `4D` vs `v0.1`: `v_video cosine = 0.99954`, `v_audio cosine = 0.99972`; 16-step end-to-end `4D` vs `v0.1`: **540p `SSIM 0.9740 / PSNR 36.40 dB / Audio cos 0.9995`**, **720p I2V `SSIM 0.9580 / PSNR 30.89 dB / Audio cos 0.9957`**, with visually indistinguishable keyframes.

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

### 3. Verify Tier-1 Kernels (Single GPU, 20/20 Tests)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. Run 4-GPU Video + Audio Generation
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# Default v0.2.0 (4D: Track A Pipe A2A + Track B1 INT8 MoE + Track B2 u8xs8 Sage H8 w/ 2 warmup steps):
# 540p T2V (~79.7s denoise, SSIM 0.974 / PSNR 36.4 dB / Audio cos 0.9995)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# 720p I2V with default 4D + First-Block Cache (~184.2s denoise, 75.89 GiB peak VRAM)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Fast --output ./outputs/out_720p_i2v.mp4

# Optional v0.2.0 override flags:
#   --attention-backend "Flash H8"      use exact BF16 FlashAttention (4C mode, ~79.5s 540p / ~184.5s 720p)
#   --sage-dense-steps 2                leading exact Flash H8 steps before Sage H8 (default: 2)
#   --no-moe-int8                       disable INT8 MoE (use BF16 cuBLAS MoE; also MAGI2_MOE_INT8=0)
#   --no-pipe-a2a                       disable Track A async A2A pipeline (v0.1 lossless path)
#   --samples samples.json              multi-clip batch with Stage 4 parallel multi-GPU decode
#   --min-cosine 0.995                  profile_step.py parity gate (exit 1 on NaN / below threshold)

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

# Optimized (v0.2.0 default 4D: Track A Pipe A2A + B1 INT8 MoE + B2 u8xs8 Sage-2, strict parity gate)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SM80_CPP=1 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --token-chunk 8192 --compare-out ./parity_off.pt --min-cosine 0.995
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
