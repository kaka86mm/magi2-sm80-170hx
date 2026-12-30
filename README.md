<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 Zero-Spill SM80 C++ EP=4/SP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-70%2F70%20%7C%2062%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  All-VRAM <b>Ulysses SP=4 + MoE EP=4</b> inference engine, a <b>3-TU zero-spill <code>sm_80</code> CUDA C++ engine</b> (<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>, <b>70/70 compiled kernels · 62 C ABI exports · 29/29 Tier-1 tests</b>, <code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code> gate), and <b>Async Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA <code>all_to_all</code></b> for <b>MAGI-2</b> (<code>482B / 27B active audio-video DiT · W4A8 · 36/36 MoE resident in VRAM</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  <b>v0.3.0</b> pushes <b>540p 16-step denoise</b> from <code>141.7 s</code> → <code>97.6 s</code> (v0.1) → <code>79.7 s</code> (v0.2) → <b><code>73.6 s</code> Tier-1 Default</b> (<code>1.93×</code>, <code>4.37 s/st</code>, <code>SSIM 0.9450 / 29.5 dB / Audio 0.9920</code>) / <b><code>69.4 s</code> Tier-2 Block-Sparse</b> (<b><code>2.04×</code></b>, <code>4.10 s/st</code>), and slashes <b>720p I2V 16-step denoise</b> from <code>335.0 s</code> → <code>216.1 s</code> (v0.1) → <code>184.2 s</code> (v0.2) → <b><code>126.4 s</code> Tier-2 (<code>--sage-sparse --sage-top-p 0.92 --cache-mode Taylor</code>)</b> (<b><code>2.65×</code> vs baseline</b>, <code>9.44–9.58 s</code> full / <b><code>0.87 s</code> Taylor HIT</b>, <code>SSIM 0.9356 / 27.9 dB vs Flash H8 / Audio 0.9966</code>) + <b><code>8.3–8.9 s</code> 4-GPU spatial-strip Stage 4 VAE decode (<code>8.9 s</code> Tier-1 / <code>8.3 s</code> Tier-2, <code>~3.6–3.9×</code> vs 1-GPU)</b>.
</p>

---

## Highlights & Key Engineering Wins

### v0.3.0: 2-CTA Sage-2 v4, 4-Chunk Attention Pipeline, Native Block-Sparse, Taylor INT8 VRAM Cache, 4-GPU Strip Decode & Serve Daemon

- **3-TU Zero-Spill SM80 C++ Engine (`70/70` compiled SM80 entry kernels · `62` C ABI exports · `29/29` Tier-1 tests · `0 B` stack/spill/lmem)**:
  - All new v0.3 kernels pass `build_sm80_ext.sh`'s hard zero-spill/zero-lmem gate on `nvcc 12.4` for `sm_80`.
- **Track C1 — 2-CTA High-Occupancy `u8×s8` SageAttention-2 v4 + Zero-Copy Packed-QKV + 4-Chunk Attention Pipeline (default ON, `-460 ms/step` at 540p, `-1.19 s/step` at 720p)**:
  - `k_sm80_sage2_flash_attn_bn128_2cta_d128` (`BM=64×BN=128`, 128 threads, `2 CTAs/SM`, `64 KiB` SMEM, `255` regs, `0 B` spill) holds `Q` permanently in registers, replaces 64 XU-bound `cvt.rni.u32.f32` (`F2I`) instructions with IEEE-754 magic `+12582912.0f` (`FADD` on the 16-wide FP32 pipe), and software-pipelines `EX2` / `PV mma_u8s8` / `I2F` overlap → **`234.4 TOPS` at 720p-class (`60K tok`, `62.9 ms`, `1.33×`), `228.6 TOPS` at 540p (`18.74 ms`, `1.17×` over v0.2)**!
  - Splits attention into **4 chunks** (`4 Q` heads per chunk) with KV-first `kv_shared_reuse` workspace invariance (quantizing K/V once per GQA 8:1 group instead of 4×), cutting exposed `a2a_wait` from `740 → 576 ms/step` (`-164 ms/step`).
  - **Fidelity Matched to v0.2 Sage**: Default v0.3 Tier-1 beats v0.2 in speed while matching v0.2 Sage almost identically at 540p (**vs v0.2 Sage: `SSIM 0.9675 / 33.4 dB / Audio SpecCos 0.9999 / WavCos 0.9996`**; **vs `Flash H8`: `SSIM 0.9450 / 29.5 dB / Audio 0.9920`**), and achieves **720p `SSIM 0.9468 / PSNR 31.6 dB / Audio 0.9975`** (`WavCos 0.9942`) vs `Flash H8`.
- **Track C3 — Zero-Copy C++ W4A16 Dense Linear (default ON) & Optional H2S-Only FP8 A2A (`--a2a-fp8`)**:
  - `magi2_w4a16_linear_bf16` unpacks dense W4A16 weights once via a dedicated cuBLAS workspace handle (bit-exact `max_diff=0.000000, cos=1.000000`).
  - `MAGI2_A2A_FP8=h2s` compresses only linear H2S cross-island outputs into FP8 E4M3 grp128 (keeping S2H exact BF16 so Top-8 MoE routing and QK softmax stay exact: 40-layer `v_video cos = 0.9989`, `a2a_wait 576 → 548 ms`). Default OFF because 4-chunk pipelining already hides most BF16 A2A.
- **Track C4a — Native Block-Sparse Sage-2 v4 (`--sage-sparse`, opt-in Tier 2)**:
  - GPU block-mean pooling + top-p cumulative mass mask (`--sage-top-p 0.92`, `--sage-local-radius 16`, protected audio/text tail) feeding a 3-CTA `BN=64` sparse flash kernel (`168` regs, `0 B` spill, **`6.25×`** in 16K `[24c]` microbench: `4.42 → 0.71 ms`, 4K cos `0.9999`).
  - Keeps leading dense layers (`layer 0–1`) dense to preserve global layout/audio sync and eliminate First-Block Cache `h2` jitter → **`4,076.4 ms/step` at 540p (`1.192×` vs v0.2)** and **`9.5 s/step` at 720p (`1.31×` vs v0.2, `1.55×` vs v0.1 Flash)**.
- **Track C4b — INT8 VRAM First-Block Cache + 2nd-Order TaylorSeer (`--cache-mode Taylor` / `TaylorTurbo`)**:
  - Halves cache footprint (`371 MiB/buf` at 720p) with single-pass GPU `k_sm80_cache_rel_l1_i8` (`<1 ms`) and fused 2nd-order Newton-difference residual forecast `k_sm80_cache_taylor_add_i8_inplace` (`cos = 0.999999`).
  - On tight 720p VRAM headroom, automatically keeps `h2 + r0` on GPU (`743 MiB`) and spills older `r1/r2` history to pinned CPU RAM (staged only on HITs) → **4 TaylorSeer HITs at 720p (`0.87–0.89 s/step`)**, dropping 720p I2V denoise to **`126.4 s` (`2.65×` vs baseline, `SSIM 0.9356 / PSNR 27.9 dB` vs Flash H8 / `Audio 0.9966`)** with `peak_vram 76.68 GiB` and `169.3 s` full E2E wall (incl. text encode + load + strip decode)!
- **Track C4c — 4-GPU Spatial-Strip Stage 4 VAE Decode & `--serve-queue` Persistent Daemon**:
  - Automatically splits single-clip 720p (`>= 40K` tokens, or `--parallel-single-decode` for 540p) into 4 overlapping horizontal strips decoded across all 4 GPUs in parallel and blended with partition-of-unity vertical feathering (**`8.3–8.9 s` at 720p**, **`~3.6–3.9×` vs 1-GPU decode**, zero visible seam artifacts).
  - `--serve-queue <dir>` keeps `30/36` MoE layers VRAM-resident (`61.82 GiB/GPU` total resident DiT: `51.15 GiB` for 30/36 MoE + `10.56 GiB` non-MoE), encodes incoming `pending/*.json` requests on Rank 0 with W4A8 Qwen3.5-27B (`peak_vram = 66.91 GiB` steady across back-to-back jobs, zero VRAM leak, warm text encode `3.9 s`), denoises & tiled-decodes into `out/`, moves completed jobs to `done/`, and exits cleanly to `0 MiB` on `STOP` or `SIGTERM`.

### v0.2.0 & v0.1.0 Foundation (All Preserved in v0.3.0)

- **Track B1 — 2-CTA/SM W4A8 INT8 MoE (`334 TOPS` `W_down`, default ON)**:
  - SM80 PTX `m16n8k32` `BM=128×BN=128` 3-stage fused Gate/Up+SwiGLU7 + `BM=64×BN=256` 2-CTA/SM `W_down` (`126` regs, `0 B` spill, `0.244 ms / 334 TOPS` in microbench) + `uint4` W4A8→INT8 unpack (`1,466 GB/s`). Note: v0.3's experimental single-pass `grp256` MoE (`MAGI2_MOE_V2=1`) is kept opt-in (default OFF) because per-token `64×256` 2-CTA/SM `W_down` strictly wins on SM80 (see [docs/PITFALLS.md](docs/PITFALLS.md)).
- **Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA `all_to_all` (`1.41–1.43×` vs NCCL, bit-exact)**:
  - Dynamic NV12 peer & NUMA discovery, intra-island NVLink IPC overlapped with `2 MiB`-chunked local-NUMA D2H ∥ remote-NUMA H2D Copy-Engine DMA + 1-warp `ld.acquire.sys`/`st.release.sys` barrier, zero CPU proxy threads.
- **Zero-SMEM Warp-Butterfly Kronecker `H4⁴` FWHT-256 (`1,642 GB/s`), 3-Part BF16-TC Exact Router (`E=256`, `4.62×`), 1-Pass `cp.async` mHC `pre` (`5.77×`), 100% Hidden `shared+modality` FFN, and Resilient Prompt Enhancer (`pe_client.py`)**.

---

## Benchmarks (4× NVIDIA CMP 170HX 80GB @ `270 W` PL)

<p align="center">
  <img src="assets/benchmarks-en.svg" alt="MAGI-2 W4A8 Optimization Breakdown on 4x CMP 170HX" width="100%"/>
</p>

> [!NOTE]
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 512 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` SMs, `79.30 GiB` usable HBM2e @ `1,949 GB/s`, `270 W` power limit, Dual-NV12 islands `{0,1}` on NUMA 0 and `{2,3}` on NUMA 1, `4× PCIe Gen3 x16`). `CUDA_DEVICE_ORDER=PCI_BUS_ID`, PyTorch `2.14.0+cu126`, `nvcc 12.4`, `36/36` MoE layers VRAM-resident. All numbers below are real live 4-GPU measurements with identical prompts and `seed=42`.

### 0. v0.3.0 Same-Boot 4-GPU ABBA Matrix (`540p`, `valid=32,344`, `epb=32`)

| Configuration | Step 2 Wall Time | vs v0.2 (`5A`) | `attn_total` | `sage` | `a2a_wait` | 40-Layer Parity (`v_video` / `v_audio` cos) |
|---|---:|---:|---:|---:|---:|---|
| `5A` v0.2 `4D` reference | `4,860.1 ms` | `1.000×` | `2,624.0 ms` | `1,924.3 ms` | `740.4 ms` | Reference |
| `5B` + 2-CTA Sage-2 v4 | `4,507.3 ms` | `1.078×` (`-353 ms`) | `2,208.2 ms` | `1,546.5 ms` | `727.8 ms` | `0.999598` / `0.999489` |
| **`5D` v0.3 Tier-1 Default** (`+4-Chunk +W4A16`) ⭐ | **`4,399.8 ms`** | **`1.105×`** (`-460 ms`) | **`2,115.0 ms`** | `1,575.3 ms` | **`576.1 ms`** | **`0.997819` / `0.999403`** |
| `5E-h2s` + FP8 A2A (`h2s`-only) | `4,399.6 ms` | `1.105×` (`-461 ms`) | `2,122.5 ms` | `1,583.6 ms` | **`548.0 ms`** | `0.998931` / `0.999257` |
| `5F-95` + Block-Sparse (`top_p=0.95`) | `4,131.2 ms` | `1.176×` (`-729 ms`) | `1,842.5 ms` | `1,180.5 ms` | `667.3 ms` | `0.994716` / `0.997133` |
| **`5F-92` v0.3 Tier-2** (`top_p=0.92`, dense L0–1) ⚡ | **`4,076.4 ms`** | **`1.192×`** (`-784 ms`) | **`1,810.6 ms`** (`1.45×` vs `2,624 ms`) | **`1,081.3 ms`** | `771.2 ms` | **`0.995710` / `0.996218`** |

### 1. End-to-End Video + Audio Generation (16 Denoise Steps, 12.5 fps, 5 s Stereo)

| Workload | Baseline (Triton+NCCL) | `v0.1.0` | `v0.2.0` (`4D`) | **`v0.3.0` Tier-1 Default** | **`v0.3.0` Tier-2 (`--sage-sparse`)** | **Speedup vs Baseline** | E2E Fidelity vs `Flash H8` |
|---|---:|---:|---:|---:|---:|---:|---|
| **540p T2V** (`896×512`, `Off`) | `141.7 s` (`8.40 s/st`) | `97.6 s` (`5.86 s/st`) | `79.7 s` (`4.80 s/st`) | **`73.6 s`** (`4.37 s/st`, `74.80 GiB`) | **`69.4 s`** (`4.10 s/st`, `74.80 GiB`) | **`1.93×` / `2.04×`** | **T1**: SSIM `0.9450` · `29.5 dB` · Aud `0.9920`<br/>**T2**: SSIM `0.8886` · `26.6 dB` · Aud `0.9896` |
| **720p I2V** (`1280×720`, `63.3K tok`) | `335.0 s` (`22.5 s` / `4.35 s` HIT) | `216.1 s` (`14.7 s` / `1.22 s`) | `184.2 s` (`12.48 s` / `1.17 s`) | **`183.9 s`** (`11.29 s/st`, `76.67 GiB`) | **`126.4 s`** (`9.44–9.58 s` / **`0.87 s` HIT**, `76.68 GiB`) | **`1.82×` / `2.65×`** (`-208.6 s`) | **T1**: SSIM `0.9468` · `31.6 dB` · Aud `0.9975`<br/>**T2 (4 HITs)**: SSIM `0.9356` · `27.9 dB` · Aud `0.9966` |
| **720p Stage 4 VAE Decode** | `~32 s` (1 GPU) | `~32 s` | `~32 s` | **`8.9 s`** (4-GPU Strip) | **`8.3 s`** (4-GPU Strip) | **`~3.6–3.9×`** | Zero horizontal seam artifacts |

> **Cache-mode & profiling transparency**: 720p Tier-1 (`11.29 s/st` steady, `10.96–11.47 s/st`, vs v0.2 `12.48 s/st`) had `0` cache hits under strict `--cache-mode Fast` (`thr=0.065`), resulting in `183.9 s` total — beating v0.2's 2-HIT `184.2 s` even with 0 HITs; `--cache-mode Taylor` (`thr=0.095`) unlocks 4 TaylorSeer HITs (`0.87–0.89 s/step`, `126.4 s` denoise / `169.3 s` full E2E wall incl. text encode + load + strip decode, `peak_vram 76.68 GiB` via `3.2 GiB` hybrid pinned-CPU history spill). 540p Tier-2 (`69.4 s`, `4.10 s/st` steady) now runs cleanly with `--cache-mode Off` (apples-to-apples with Tier-1 `Off`).

### 2. Standalone 4-GPU `DualIslandA2A` vs NCCL `all_to_all_single` (`torch.equal == True`)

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

- **Physical Roofline Check**: At `4.37 s/step` (`540p`, v0.3 Tier-1) and `11.29 s/step` (`720p` dense), every major SM80 kernel operates near CMP 170HX's 270 W physical ceiling: 2-CTA Sage-2 v4 (**`234.4 TOPS`** at 720p, **`228.6 TOPS`** at 540p), 2-CTA INT8 `W_down` (**`334 TOPS`** microbench), `W4A8→INT8` unpack (**`1,466 GB/s`** HBM2e), `FWHT-256→INT8` (**`1,338 GB/s`**), and 4-Chunk Async Dual-Island A2A (**`~60%`** hidden). Adding Tier-2 block-sparse Sage-2 (`--sage-sparse`) + INT8 TaylorSeer (`--cache-mode Taylor`) breaks past the dense roofline to **`4.08 s/step`** (540p) and **`126.4 s`** total denoise (720p).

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

### 2. Build the Zero-Spill SM80 CUDA C++ Extension (3 TUs, 70 Kernels, 62 C ABI)
```bash
cd magi2_4gpu
bash build_sm80_ext.sh
# Fails automatically if ANY kernel reports >0 bytes stack frame, spill, or lmem!
```

### 3. Verify Tier-1 Kernels (Single GPU, 29/29 Tests)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. Run 4-GPU Video + Audio Generation
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# v0.3.0 Tier-1 Default (Dense 2-CTA Sage-2 v4 + 4-Chunk Pipe + INT8 MoE + W4A16 C++):
# 540p T2V (73.6s denoise, SSIM 0.9450 / PSNR 29.5 dB / Audio 0.9920)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# v0.3.0 Tier-2 Max-Speed (Native Block-Sparse Sage-2 + TaylorSeer INT8 VRAM Cache + 4-GPU Strip VAE):
# 720p I2V (126.4s denoise + 8.3s 4-GPU strip VAE decode, 2.65x vs baseline, SSIM 0.9356 vs Flash H8 / Audio 0.9966)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --cache-mode Taylor \
  --output ./outputs/out_720p_i2v.mp4

# Persistent Resident-DiT Queue Daemon (eliminates ~20s model reload between jobs):
bash magi2_4gpu/run_4gpu.sh \
  --no-enhance --resolution 540p --serve-queue ./queue_dir --output ./queue_dir/out
# Drop JSON specs into ./queue_dir/pending/*.json; touch ./queue_dir/STOP to exit cleanly (0 MiB).

# Key v0.3.0 CLI Flags:
#   --sage-sparse                       enable native block-sparse Sage-2 v4 (Tier 2; layers 0-1 stay dense)
#   --sage-top-p 0.92                   block-sparse cumulative probability mass threshold (default: 0.92)
#   --sage-local-radius 16              always-attended local KV block radius (default: 16)
#   --cache-mode Taylor|TaylorTurbo     INT8 VRAM First-Block Cache + 2nd-order TaylorSeer forecasting
#   --parallel-single-decode            force 4-GPU spatial-strip Stage 4 decode (auto ON for >=40K tok / 720p)
#   --a2a-fp8                           enable H2S-only FP8 E4M3 cross-island A2A compression
#   --attention-backend "Flash H8"      exact BF16 FlashAttention fallback
#   --serve-queue <dir>                 persistent resident-DiT daemon watching pending/*.json
```

### 5. Same-Boot ABBA Profiling & Parity Gate
```bash
# Baseline (v0.2 4D reference)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SAGE_V4=0 MAGI2_ATTN_4CHUNK=0 MAGI2_W4A16_CPP=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --save-out ./v03_parity_ref.pt

# v0.3.0 Tier-1 Default (strict parity gate)
CUDA_DEVICE_ORDER=PCI_BUS_ID \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --compare-out ./v03_parity_ref.pt --min-cosine 0.995
```

---

## Pitfalls & Verified Dead-Ends

See [docs/PITFALLS.md](docs/PITFALLS.md) for the complete list of hard-won 4× CMP 170HX findings, including:
- Why `CUDA_DEVICE_ORDER=PCI_BUS_ID` is mandatory on heterogeneous-SM 170HX cards (`122/128/128/124`).
- Why GA100's 4-wide XU/SFU pipe bottlenecked v0.2 Sage-2 at `176 TOPS` and how IEEE-754 magic `+12582912.0f` (`FADD`) unlocked **`234.4 TOPS`**.
- Why per-256-group fused INT8 MoE (`grp256`) regressed vs v0.2's 2-CTA/SM `64×256` `W_down` (`334 TOPS`, `126` regs) due to dual `int32+fp32` register pressure.
- Why compressing S2H cross-island A2A into FP8 breaks 36-layer Top-8 MoE routing (`cos 0.9708`), whereas H2S-only FP8 restores `cos 0.9989`.
- Why Layers 0–1 must remain dense under `--sage-sparse` to unlock TaylorSeer First-Block Cache hits, and why `parallel.is_main()` must be captured before `dist.destroy_process_group()`.

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for full upstream attributions to [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2), `MAGI-2-ComfyUI` / `comfy-kitchen`, and sibling 4× CMP 170HX engines [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) and [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
