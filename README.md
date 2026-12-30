<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 Zero-Spill SM80 C++ EP=4/SP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-94%2F94%20%7C%2073%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  All-VRAM <b>Ulysses SP=4 + MoE EP=4</b> inference engine, a <b>3-TU zero-spill <code>sm_80</code> CUDA C++ engine</b> (<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>, <b>94/94 compiled kernels · 73 C ABI exports · 39/39 Tier-1 tests</b>, <code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code> gate), and <b>Async Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA <code>all_to_all</code></b> for <b>MAGI-2</b> (<code>482B / 27B active audio-video DiT · W4A8 · 36/36 MoE resident in VRAM</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  <b>v0.5.0</b> pushes <b>540p 16-step denoise</b> from <code>141.7 s</code> → <code>97.6 s</code> (v0.1) → <code>79.7 s</code> (v0.2) → <code>73.6 s</code> (v0.3) → <code>72.6 s</code> (v0.4) → <b><code>69.8 s</code> Tier-1 Default</b> (<code>SSIM 0.9338 / 29.73 dB / Audio 0.9446</code>) / <b><code>62.4 s</code> Tier-2 (<code>--sage-sparse --sage-top-p 0.92</code>)</b> / <b><code>53.0 s</code> Tier-2 + <code>Taylor</code></b> (<b><code>2.03× / 2.27× / 2.67×</code> vs baseline</b>, <code>3.64–4.25 s/st</code>, full wall <code>86.6 s</code>), and <b>720p I2V 16-step denoise</b> to <b><code>179.6 s</code> Tier-1</b> (<code>SSIM 0.9622 / 29.83 dB / Audio 0.9962</code>) / <b><code>116.9 s</code> Tier-2 + <code>Taylor</code></b> (<b><code>2.87×</code></b>) / <b><code>114.3 s</code> with <code>--sage-step-schedule</code></b> (<b><code>2.93×</code></b> vs baseline), plus <b><code>5.6–6.3 s</code> (540p) / <code>8.0–8.4 s</code> (720p) Stage 4 VAE decode</b>.
</p>

---

## Highlights & Key Engineering Wins

### v0.5.0: Track E2-Winner 1-Pass `sim64_bf16` + 2D `G=8` Swizzle + Stride-72 `sOut`, Track E1 Zero-Extra-VRAM Split-Out, Track E3 Zero-Disk `/dev/shm` M2ST Stage 4 VAE, Track E4 Opt-In Sage Step Schedule

- **3-TU Zero-Spill SM80 C++ Engine (`94/94` compiled SM80 entry kernels · `73` C ABI exports · `39/39` Tier-1 tests · `0 B` stack/spill/lmem)**:
  - All v0.5 kernels pass `build_sm80_ext.sh`'s hard zero-spill/zero-lmem gate on `nvcc 12.4` for `sm_80`.
- **Track E2-Winner — 1-Pass `sim64_bf16` + 2D `G=8` L2-Swizzle + Stride-72 Bank-Conflict-Free `sOut` (`MAGI2_MOE_GU_SIM64=1` default ON; opt-out `--no-moe-gu-sim64`)**:
  - `k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<kIndirect>` (`mode=2` on `magi2_moe_gate_up_swiglu_fwht_i8_v32`, `BM=128×BN=64+64×BK=64`, 3-stage `cp_wait<1>()`, `48 KiB` SMEM vs `80 KiB` in `v3.1`, `126/128` regs, `0 B` spill, `2 CTAs/SM`) computes Gate AND Up in **1 pass over K** (eliminating `sGate` BF16 intermediate truncation — Gate stays FP32 until `swiglu7_f32(g, u)`), schedules CTAs with a **2D `G=8` L2-swizzle bijection** (all 32 N-blocks share 512 KiB of `A` and 8 consecutive M-tiles of the same expert share 2 MiB of `W_gu` in L2), pads `sOut` row stride `64 → 72` `uint16_t` (`18,432 B <= 24,576 B`) to **eliminate 8-way SMEM bank conflicts on `STS.32`**, and writes out via 4 coalesced `uint4` (`STG.128`) BF16 stores feeding `launch_fwht256_to_i8_pertok`.
  - Real 4-GPU 540p skewed MoE win: **`moe_gu` `949.5 → 817.1 ms` (`-132.4 ms/step`, `1.162×` faster!)**, 36-layer `moe_mlp` **`1,992.6 → 1,815.8 ms` (`-176.8 ms/step`)**, **`+0.00 GiB` extra VRAM**, higher accuracy (`[38a]` `cos_f32=0.999933`; 720p E2E SSIM `+0.0010` T1 / `+0.0026` T2 over v0.4.0!).
  - Experimental INT8-staged `MAGI2_MOE_V32=1` (`mode=0/1`, `-96 MiB` VRAM) and dedicated `_unpack_stream` `--moe-async-unpack` (`MAGI2_MOE_ASYNC_UNPACK=1`, `[39b]` 16/16 iters bit-exact) are kept opt-in (`0` default) because `sim64_bf16` strictly beats INT8 staging (XU-pipe quant stall) and default `async_unpack=0` preserves 720p VRAM headroom.
- **Track E1 — Zero-Extra-VRAM Tail-Split `linear_proj` & `merge_linear` (`MAGI2_SPLIT_OUT=1` default ON; opt-out `--no-split-out`)**:
  - Reorders input columns `K=8192 → (6144, 2048)` at load time on aligned Hadamard-256 blocks (12+4 attention heads / 3+1 MoE heads) via `k_sm80_h2s_perm_sigmoid_gate_chunk_strided` (`[36b]` bit-exact 4/4 chunks, `[37]` `cos=0.999995`), launching the 6144-col W4A8 projection immediately when Chunk/Head 2 H2S lands to overlap 100% of final Chunk/Head 3 H2S DMA!
  - Cuts `a2a_wait` from **`582.0 → 465.7 ms`** standalone (`-58.6 ms/step` on `v3.1`) and **`582.0 → 407.7 ms`** combined with `sim64_bf16` (**`-213.3 ms/step`** total!), with **0.00 GiB extra VRAM** and sequential `_fwd_split_k` freeing `x_012` before `x_3`.
  - Cross-island `INT8 grp128` A2A (`--a2a-i8 h2s|all`, choices `0|off|h2s|all`, default `off`) and `FP8 E4M3 h2s` (`--a2a-fp8`, default OFF) are kept strictly opt-in: exact BF16 A2A is preserved across BOTH Tier-1 and Tier-2 after hardware verification showed heavy-tailed DiT outliers push `INT8 grp128` below `0.995` (`0.9936`) and `FP8 h2s` degrades fine 44.1 kHz audio waveform phase (`lag0_cos 0.9255 → 0.1580`) for only `-16 ms/step` once `Split-Out` + `sim64_bf16` hide H2S DMA!
- **Track E3 — Zero-Disk `/dev/shm` `M2ST` BF16 Spatial-Strip Stage 4 VAE + Concurrent `AudioVAE` + Streaming `ffmpeg veryfast` (default ON; disk fallback `MAGI2_STRIP_SHM=0`)**:
  - Eliminates disk `.pt` serialization and duplicate `tobytes()` CPU copies: 4 ranks write `bfloat16` spatial strips directly to `/dev/shm` via zero-copy `.tofile()` with `M2ST` 28-byte header validation, dynamic free-space gating (`1.25× + 256 MiB`), and leak-proof `finally` cleanup (`SHM_CLEAN` verified across all runs).
  - Overlaps Rank-0 GPU `AudioVAE` decode (dedicated `set_device` + `torch.no_grad()`) concurrently with CPU strip blending, and streams RGB24 frames directly into `ffmpeg -preset veryfast` (`MAGI2_FFMPEG_PRESET`) with atomic `.tmp.mp4 → os.replace()`.
  - Cuts Stage 4 total decode + mux time by **`-30% to -34%`** (540p) and **`~3.8–4.0×`** vs 1-GPU baseline (720p): **720p** (`valid=63,319 >= 40,000`) **auto-enables 4-GPU `/dev/shm` `M2ST` BF16 spatial-strip decode** + concurrent `AudioVAE` + streaming `ffmpeg veryfast` (**`11.0–11.3 s → 8.0–8.4 s`**, `~3.8–4.0×` vs `~32 s`, zero horizontal seams); **540p** (`valid=32,344 < 40,000`) runs single-clip **Rank-0 BF16 TurboVAED + concurrent `AudioVAE` + streaming `ffmpeg veryfast`** by default (**`~8.5–9.0 s → 5.6–6.3 s`**, **`-30% to -34%`**), and supports 4-GPU strip mode via `--parallel-single-decode`.
- **Track E4 — Opt-In `--sage-step-schedule` & 540p `--cache-mode Taylor` Validation**:
  - `--sage-step-schedule` (requires `--sage-sparse`, opt-in) gently adapts `top_p`/`local_radius` after Step 4, cutting 720p Tier-2 denoise further from **`116.9 s → 114.3 s`** (`8.18–8.33 s/st` full / `0.85 s` HIT ×4, **`2.93×`** vs baseline, `SSIM 0.9275 / AudioCos 0.9906`).
  - 540p Tier-2 + `--cache-mode Taylor` (3 HITs @ `0.31 s`) reaches **`53.0 s` denoise + `5.6 s` decode = `86.6 s` total end-to-end wall (`2.67×` vs baseline)**.
  - 720p `empty_cache()` consolidation cuts non-fatal `expandable_segments` retries on 720p Tier-2 `Taylor` from `~41` (`v0.4.0`) down to **`18`** (`peak_vram = 76.62 GiB`).

### v0.4.0 Foundation: Champion 3-Stage INT8 MoE v3.1, Paired BN=128 Sage-2 v4.1 & Zero-Extra-VRAM Split-QKV

- **3-TU Zero-Spill SM80 C++ Engine (`81/81` compiled SM80 entry kernels · `67` C ABI exports · `35/35` Tier-1 tests · `0 B` stack/spill/lmem)**:
  - All new v0.4 kernels pass `build_sm80_ext.sh`'s hard zero-spill/zero-lmem gate on `nvcc 12.4` for `sm_80`.
- **Track D1-v3.1 — Champion 3-Stage Per-Token INT8 MoE (`MAGI2_MOE_V31=1` default ON; opt-out `--no-moe-v31`)**:
  - `k_sm80_moe_gate_up_swiglu_i8_v31<kIndirect>` (`BM=128×BN=128×BK=64`, 3-stage `cp_wait<1>()`, `80 KiB` SMEM, `2 CTAs/SM`, `128` regs, `0 B` spill) fuses inline indirect token gather via `__ldg(Tok_idx)` + in-SMEM `sGate` overwrite + 100%-coalesced 256-byte `uint4` writeback, eliminating `moe_gather` (`-37.5 ms/step`) and the intermediate `_moe_x_i8_scratch`/`_moe_x_sc_scratch` buffers.
  - `k_sm80_moe_down_scatter_i8_64x256_pertok<kScatter>` (`BM=64×BN=256×BK=64`, 3-stage `cp_wait<1>()`, `60 KiB` SMEM, `2 CTAs/SM`, `128` regs, `0 B` spill) adds an SMEM-staged warp-per-row 128-byte coalesced FP32 `atomicAdd` scatter epilogue, eliminating separate `moe_scatter` + the `Out_bf16` HBM round-trip + BF16 truncation rounding → **`moe_dn_i8 283.3 + moe_scatter 111.4 = 394.7 ms → 290.6–292.1 ms` (`-103 ms/step`)**, total 36-layer `moe_mlp` **`2,121.8 → 1,983.6–1,989.6 ms` (`-132 to -138 ms/step`)**, saves `~104 MiB` scratch VRAM (`epb=32`), and **improves E2E Tier-1 SSIM by `+0.0103` (540p) and `+0.0144` (720p)** by removing BF16 `W_down` truncation.
  - Tier-1 `[35b]` 540p single-batch microbench: `v0.2 1.04 ms → v3.1 0.95–0.98 ms` (`207.7–213.2 TOPS`); `[35a]` non-identity `e_ids` bit-exact BF16 + scatter `cos_f32=1.000000 / cos_v02=0.999999`.
  - Experimental `MAGI2_MOE_V3=1` (`BM=64` 2-stage + `grp256` + `MAGI2_MOE_V3_GPU_PLAN=1`, `epb=16`) is kept opt-in (default OFF) because champion 3-stage per-token `v3.1` strictly wins on SM80 (see [docs/PITFALLS.md](docs/PITFALLS.md)).
- **Track D2 — SageAttention-2 v4.1 Single-Pass KV Stats & Paired-Block `BN=128` Sparse (default ON)**:
  - Single-pass `(K_sum, V_sum, V_min, V_max) → (K_mean, V_mean, V_scale)` using exact `max|v-μ| = max(v_max-μ, μ-v_min)` cuts stat launches `4 → 2` (`-33%` V reads) plus a double-buffered `b_cur/b_nxt` PV MMA loop.
  - Templated 2-CTA `BM=64×BN=128` paired-block sparse kernel (`255` regs, `0 B` spill; per-call fallback `MAGI2_SAGE_SPARSE_BN64=1`) matches `BN=64` parity (`[33b] cos=1.000000`), hits **`6.62×`** in the `[33c]` 16K 4-head chunk microbench (`2.35 → 0.35 ms`), cuts 540p Tier-2 `sage_v4` **`1,093.5 → 1,027.2 ms` (`-66.3 ms/step`)**, and cuts 720p Tier-2 full-step latency **`9.48 → 8.96 s/step` (`-0.52 s/step`)**.
- **Track D3 — Zero-Extra-VRAM Split-QKV Projection & Post-`qkv_rest` `linear_g` Scheduling (`MAGI2_SPLIT_PROJ=qkv` default ON; opt-out `--no-split-proj`)**:
  - Splits `attention.linear_qkv` into Chunk 0 (Q0..3+K0+V0) + Rest so Chunk 0 DMA enqueues immediately without waiting for remaining heads, while keeping `mlp.split_linear` fused so `_aux_stream` shared FFN never contends with `moe_route`.
  - Schedules `linear_g` on `_aux_stream` AFTER `qkv_rest` + Chunk 0/1 DMA enqueue (`attn_linear_g: 37.2 → 7.5 ms`), and pops `non_moe_qbuf` per layer + `empty_cache()` post-load to fix a `+2.15 GiB` load-time leak (`rank0 allocated: 72.05 → 72.06 GiB`, `+0.01 GiB` net).

### v0.3.0 Foundation: 2-CTA Sage-2 v4, 4-Chunk Attention Pipeline, Native Block-Sparse, Taylor INT8 VRAM Cache, 4-GPU Strip Decode & Serve Daemon

- **3-TU Zero-Spill SM80 C++ Engine (`70/70` compiled kernels at v0.3.0 · `0 B` stack/spill/lmem)**.
- **Track C1 — 2-CTA High-Occupancy `u8×s8` SageAttention-2 v4 + Zero-Copy Packed-QKV + 4-Chunk Attention Pipeline (default ON, `-460 ms/step` at 540p, `-1.19 s/step` at 720p)**:
  - `k_sm80_sage2_flash_attn_bn128_2cta_d128` (`BM=64×BN=128`, 128 threads, `2 CTAs/SM`, `64 KiB` SMEM, `255` regs, `0 B` spill) holds `Q` permanently in registers, replaces 64 XU-bound `cvt.rni.u32.f32` (`F2I`) instructions with IEEE-754 magic `+12582912.0f` (`FADD` on the 16-wide FP32 pipe), and software-pipelines `EX2` / `PV mma_u8s8` / `I2F` overlap → **`234.4 TOPS` at 720p-class (`60K tok`, `62.9 ms`, `1.33×`), `228.6 TOPS` at 540p (`18.74 ms`, `1.17×` over v0.2)**.
  - Splits attention into **4 chunks** (`4 Q` heads per chunk) with KV-first `kv_shared_reuse` workspace invariance, cutting exposed `a2a_wait` from `740 → 576 ms/step` (`-164 ms/step`).
- **Track C3 — Zero-Copy C++ W4A16 Dense Linear (default ON) & Optional H2S-Only FP8 A2A (`--a2a-fp8`)**:
  - `magi2_w4a16_linear_bf16` unpacks dense W4A16 weights once via a dedicated cuBLAS workspace handle (bit-exact `max_diff=0.000000, cos=1.000000`).
  - `MAGI2_A2A_FP8=h2s` compresses only linear H2S cross-island outputs into FP8 E4M3 grp128 (keeping S2H exact BF16: 40-layer `v_video cos = 0.9989`). Default OFF.
- **Track C4a — Native Block-Sparse Sage-2 v4 (`--sage-sparse`, opt-in Tier 2)**:
  - GPU block-mean pooling + top-p cumulative mass mask (`--sage-top-p 0.92`, `--sage-local-radius 16`, protected audio/text tail) feeding a 3-CTA `BN=64` sparse flash kernel (`168` regs, `0 B` spill, **`6.25×`** in 16K `[24c]` microbench: `4.42 → 0.71 ms`). Keeps Layers 0–1 dense to preserve global layout/audio sync and eliminate First-Block Cache `h2` jitter → **`4,076.4 ms/step` at 540p** and **`9.5 s/step` at 720p**.
- **Track C4b — INT8 VRAM First-Block Cache + 2nd-Order TaylorSeer (`--cache-mode Taylor` / `TaylorTurbo`)**:
  - Halves cache footprint (`371 MiB/buf` at 720p) with single-pass GPU `k_sm80_cache_rel_l1_i8` (`<1 ms`) and fused 2nd-order Newton-difference residual forecast `k_sm80_cache_taylor_add_i8_inplace` (`cos = 0.999999`). Keeps `h2 + r0` on GPU (`743 MiB`) and spills older `r1/r2` history to pinned CPU RAM → **4 TaylorSeer HITs at 720p (`0.87–0.89 s/step`)**, `peak_vram 76.68 GiB`, `169.3 s` full E2E wall.
- **Track C4c — 4-GPU Spatial-Strip Stage 4 VAE Decode & `--serve-queue` Persistent Daemon**:
  - Splits single-clip 720p (`>= 40K` tokens, or `--parallel-single-decode` for 540p) into 4 overlapping horizontal strips decoded across all 4 GPUs in parallel with partition-of-unity vertical feathering (`8.3–8.9 s` at v0.3, zero visible seam artifacts).
  - `--serve-queue <dir>` keeps `30/36` MoE layers VRAM-resident (`61.82 GiB/GPU`, `peak_vram = 66.91 GiB` steady across back-to-back jobs, zero VRAM leak, warm text encode `3.9 s`) and exits cleanly to `0 MiB` on `STOP` or `SIGTERM`.

### v0.2.0 & v0.1.0 Foundation (All Preserved in v0.5.0)

- **Track B1 — 2-CTA/SM W4A8 INT8 MoE (`334 TOPS` `W_down`, default ON)**:
  - SM80 PTX `m16n8k32` `BM=128×BN=128` 3-stage fused Gate/Up+SwiGLU7 + `BM=64×BN=256` 2-CTA/SM `W_down` (`126` regs, `0 B` spill, `0.244 ms / 334 TOPS` in microbench) + `uint4` W4A8→INT8 unpack (`1,466 GB/s`).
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

### 0. v0.5.0 Same-Boot 4-GPU ABBA Matrix (540p, `valid=32,344, epb=32`)

| Configuration | Step 2 Wall | vs `8A` (v0.4 ref) | `attn_total` | `sage_v4` | `moe_mlp` | `moe_gu` | `a2a_wait` | `peak_vram` | 40L Parity (`v_vid` / `v_aud` cos) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `8A` v0.4.0 Tier-1 ref (`V31=1, SPLIT_OUT=0, SIM64=0`) | `4,328.1 ms` | `1.000×` | `2,172.3 ms` | `1,629.8 ms` | `1,992.6 ms` | `949.5 ms` | `582.0 ms` | `74.75 GiB` | Reference |
| `8D` + `Split-Out` (`v3.1`, `SIM64=0`, BF16 A2A) | `4,269.5 ms` | `1.014×` (`-58.6 ms`) | `2,142.1 ms` | `1,652.7 ms` | `1,964.3 ms` | `947.7 ms` | `465.7 ms` | `74.75 GiB` | `0.9986 / 0.9997` |
| `8C_v05_t1` **`v0.5.0` Tier-1 Default** (`sim64_bf16` stride-72 + `Split-Out`, BF16 A2A) ⭐ | **`4,114.8 ms`** | **`1.052×`** (`-213.3 ms`) | **`2,135.6 ms`** | `1,674.8 ms` | **`1,815.8 ms`** | **`817.1 ms`** | **`407.7 ms`** | **`74.75 GiB`** | **`0.9989 / 0.9997`** |
| `8G0` v0.4.0 Tier-2 Sparse `0.92` ref (`SPLIT_OUT=0, SIM64=0`) | `3,894.7 ms` | `1.111×` (`-433.4 ms`) | `1,720.6 ms` | `1,032.4 ms` | `2,010.7 ms` | `944.3 ms` | `736.7 ms` | `74.75 GiB` | `0.9879 / 0.9969` |
| `8G1_sim64` **`v0.5.0` Tier-2** (`--sage-sparse --sage-top-p 0.92`, `sim64_bf16` + `Split-Out`, BF16 A2A) ⚡ | **`3,658.8 ms`** | **`1.183×`** (`-669.3 ms`; `-235.9 ms` vs `8G0`) | **`1,681.5 ms`** | `1,050.1 ms` | **`1,813.9 ms`** | **`804.6 ms`** | **`593.6 ms`** | **`74.75 GiB`** | **`0.9926 / 0.9962`** |
| `8B0` / `8B1` Opt-in `MoE v3.2` INT8 staging (`mode=0` / `mode=1`) | `4,426.9` / `4,411.9 ms` | `0.978×` / `0.981×` (`-96 MiB` VRAM) | — | — | — | `1,086.6` / `1,047.0 ms` | — | `74.66 GiB` | Opt-in (`-96 MiB` VRAM) |
| `8E` Opt-in `INT8 grp128 h2s` + `Split-Out` | `4,258.8 ms` | `1.016×` | `2,143.9 ms` | `1,664.6 ms` | `1,950.4 ms` | `960.2 ms` | `428.7 ms` | `74.75 GiB` | `0.9936` (`<0.995`; default OFF) |

### 1. End-to-End Video + Audio Generation (16 Denoise Steps, 12.5 fps, 5 s Stereo, `seed=42`)

| Workload | Baseline (Triton+NCCL) | `v0.1.0` | `v0.2.0` (`4D`) | `v0.3.0` (T1 / T2) | `v0.4.0` (T1 / T2) | **`v0.5.0` Tier-1 Default** | **`v0.5.0` Tier-2 (`--sage-sparse --sage-top-p 0.92`)** | **Speedup vs Baseline** | **E2E Fidelity vs `Flash H8`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **540p T2V** (`896×512`, `Off`) | `141.7 s` (`8.40 s/st`) | `97.6 s` (`5.86 s/st`) | `79.7 s` (`4.80 s/st`) | `73.6 s` / `69.4 s` | `72.6 s` / `66.3 s` | **`69.8 s`** (`4.14–4.25 s/st`, `74.73 GiB`) | **`62.4 s`** (`3.64–3.67 s/st`, `74.74 GiB`); +`Taylor`: **`53.0 s`** (`3.70–3.71 s/st` / `0.31 s` HIT ×3, `75.48 GiB`, wall **`86.6 s`**) | **`2.03×` / `2.27×` / `2.67×`** | **v0.4**: T1 SSIM `0.9553` · `30.85 dB` · Aud `0.9928`; T2 SSIM `0.8735` · `26.19 dB` · Aud `0.9858`<br/>**v0.5.0 T1**: **SSIM `0.9338`** · `29.73 dB` · **AudioCos `0.9446`** (`env 0.9975`)<br/>**v0.5.0 T2**: **AudioCos `0.9255`** (`env 0.9890`; crisp visual quality, minor background/camera-zoom trajectory shift on unconstrained T2V → pixelwise SSIM `0.7376`) |
| **720p I2V** (`1280×720`, `63.3K tok`) | `335.0 s` (`22.5 s` / `4.35 s` HIT) | `216.1 s` (`14.7 s` / `1.22 s`) | `184.2 s` (`12.48 s` / `1.17 s`) | `183.9 s` / `126.4 s` | `181.0 s` / `120.8 s` | **`179.6 s`** (`Fast, 0 HITs`, `10.81–11.06 s/st`, `76.61 GiB`) | **`116.9 s`** (`8.62–8.89 s` full / `0.90 s` HIT ×4, `76.62 GiB`, wall `155.7 s`); +`--sage-step-schedule`: **`114.3 s`** (`8.18–8.33 s` full / `0.85 s` HIT ×4, wall `156.1 s`) | **`1.87×` / `2.87×` / `2.93×`** | **v0.4**: T1 SSIM `0.9612` · `30.91 dB` · Aud `0.9978`; T2 SSIM `0.9292–0.9293` · `25.72 dB` · Aud `0.9922–0.9959`<br/>**v0.5.0 T1**: **SSIM `0.9622`** (+0.0010 vs v0.4) · `29.83 dB` · **AudioCos `0.9962`** (`env 0.9998`)<br/>**v0.5.0 T2 + `Taylor`**: **SSIM `0.9318`** (+0.0026 vs v0.4) · `25.60 dB` · **AudioCos `0.9885`** (`env 0.9991`)<br/>**v0.5.0 T2 + `--sage-step-schedule`**: **SSIM `0.9275`** · `25.58 dB` · **AudioCos `0.9906`** (`env 0.9990`) |
| **Stage 4 VAE + AudioVAE + Streaming MP4 Decode (540p / 720p)** | `~32 s` (720p 1-GPU) | `~32 s` | `~32 s` | `8.9 s` / `8.3 s` | `540p ~8.5–9.0 s` / `720p 11.0–11.3 s` (disk `.pt`) | **540p single-clip Rank-0 BF16 TurboVAED** + concurrent `AudioVAE` + streaming `ffmpeg veryfast`: **`5.6–6.3 s`** (`-30% to -34%`; `--parallel-single-decode` enables 4-GPU strips) | **720p auto 4-GPU `/dev/shm` `M2ST` BF16 spatial-strip decode** + concurrent `AudioVAE` + streaming `ffmpeg veryfast`: **`8.0–8.4 s`** (`3.8–4.0×` vs `~32 s` 1-GPU; `valid=63,319 >= 40,000`, zero horizontal seams, `SHM_CLEAN`) | **`~3.8–4.0×`** (720p) / **`-30% to -34%`** (540p) | 540p `valid=32,344 < 40,000` default single-clip; 720p auto strip mode; `/dev/shm` `M2ST` BF16 strips + concurrent `AudioVAE` + streaming `ffmpeg veryfast` |

> **Allocator & fidelity transparency**: 540p runs produce **0 allocator retry warnings** (Tier-1 and Tier-2). At 720p, Tier-1 `Fast` (`76.61 GiB / 79.30 GiB`) logs `46` non-fatal `expandable_segments` retries, while Tier-2 `Taylor` (`peak_vram = 76.62 GiB`) dropped from `~41` retries in `v0.4.0` down to **`18`** after `empty_cache()` consolidation (`0` retries on HIT steps, 100% functional). 540p Tier-2 + `Taylor` (`3` HITs @ `0.31 s`, `75.48 GiB`) reaches `53.0 s` denoise + `5.6 s` decode = **`86.6 s`** total end-to-end wall (`2.67×` vs baseline). **Fidelity honesty**: unconstrained T2V (`540p`) shows a minor background/camera-zoom trajectory shift under `--sage-sparse --sage-top-p 0.92` (pixelwise SSIM `0.7376` vs baseline, `AudioCos 0.9255 / env 0.9890`), whereas I2V-anchored 720p holds SSIM `0.9622` (T1) / `0.9318` (T2 + `Taylor`) / `0.9275` (T2 + `--sage-step-schedule`). `MAGI2_A2A_FP8=h2s` was rejected for production after hardware verification showed fine 44.1 kHz audio waveform phase correlation collapsing (`lag0_cos 0.9255 → 0.1580`) for only `-16 ms/step` once `Split-Out + sim64_bf16` hide H2S DMA; exact BF16 A2A stays default on both Tier-1 and Tier-2.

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

- **Physical Roofline Check**: At `4.11 s/step` (`540p` v0.5 Tier-1 Default) / `3.66 s/step` (`540p` v0.5 Tier-2) and `10.81–11.06 s/step` (`720p` v0.5 Tier-1) / `8.62–8.89 s/step` (`720p` v0.5 Tier-2 + `0.90 s` HIT) / `8.18–8.33 s/step` (Tier-2 + `--sage-step-schedule`), every major SM80 kernel operates near CMP 170HX's 270 W physical ceiling: 2-CTA Sage-2 v4 (`234.4 TOPS` at 720p, `228.6 TOPS` at 540p), paired-block `BN=128` Sage-2 v4.1 (`6.62×` in 16K `[33c]`), 1-pass `sim64_bf16` MoE Gate/Up (`48 KiB` SMEM, stride-72 bank-conflict-free `sOut`, 2D `G=8` L2-swizzle), 2-CTA INT8 `W_down` (`334 TOPS` microbench), `W4A8→INT8` unpack (`1,466 GB/s` HBM2e), `FWHT-256→INT8` (`1,338 GB/s`), and 4-Chunk Async Dual-Island A2A with Tail-Split `Split-Out` overlap (`~60%` hidden). `sim64_bf16` + `Split-Out` cut Step 2 wall to `4,114.8 ms` (`-213.3 ms/step`) at 540p, while Tier-2 block-sparse + INT8 TaylorSeer + zero-disk `M2ST` Stage 4 breaks past the dense roofline to `3.66 s/step` (540p) and `116.9 s` denoise + `8.0–8.4 s` decode (720p).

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

### 2. Build the Zero-Spill SM80 CUDA C++ Extension (3 TUs, 94 Kernels, 73 C ABI)
```bash
cd magi2_4gpu
bash build_sm80_ext.sh
# Fails automatically if ANY kernel reports >0 bytes stack frame, spill, or lmem!
```

### 3. Verify Tier-1 Kernels (Single GPU, 39/39 Tests)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. Run 4-GPU Video + Audio Generation
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# v0.5.0 Tier-1 Default (1-pass sim64_bf16 + Tail-Split Split-Out + Champion 3-Stage MoE v3.1):
# 540p T2V (69.8s denoise, 4.14-4.25 s/st, SSIM 0.9338 / 29.73 dB / Audio 0.9446, 74.73 GiB)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# v0.5.0 Tier-2 Max-Speed (sim64_bf16 + Split-Out + Paired BN=128 Block-Sparse Sage-2 v4.1 + TaylorSeer):
# 720p I2V (116.9s denoise + 8.0-8.4s 4-GPU /dev/shm M2ST strip VAE decode, 2.87x vs baseline,
#           SSIM 0.9318 / 25.60 dB / AudioCos 0.9885; add --sage-step-schedule for 114.3s / 2.93x)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --cache-mode Taylor \
  --output ./outputs/out_720p_i2v.mp4

# 540p Tier-2 + TaylorSeer (53.0s denoise, 3.70-3.71 s/st / 0.31s HIT x3, 86.6s total wall, 2.67x vs baseline):
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --cache-mode Taylor \
  --output ./outputs/out_540p_taylor.mp4

# Persistent Resident-DiT Queue Daemon (eliminates ~20s model reload between jobs):
bash magi2_4gpu/run_4gpu.sh \
  --no-enhance --resolution 540p --serve-queue ./queue_dir --output ./queue_dir/out
# Drop JSON specs into ./queue_dir/pending/*.json; touch ./queue_dir/STOP to exit cleanly (0 MiB).

# Key v0.5.0 CLI Flags:
#   --no-moe-gu-sim64                   opt out of 1-pass sim64_bf16 Gate/Up (MAGI2_MOE_GU_SIM64=1 default ON)
#   --no-split-out                      opt out of Tail-Split linear_proj/merge_linear (MAGI2_SPLIT_OUT=1 default ON)
#   --sage-step-schedule                opt-in adaptive top_p/local_radius after Step 4 (requires --sage-sparse)
#   --moe-v32                           opt-in experimental INT8-staged MoE v3.2 (mode=0/1, -96 MiB VRAM; default OFF)
#   --moe-async-unpack                  opt-in dedicated _unpack_stream async W_down unpack (default OFF)
#   --a2a-i8 h2s|all                    opt-in INT8 grp128 cross-island A2A (choices: 0|off|h2s|all, default: off; 0.9936 < 0.995 gate)
#   --no-moe-v31                        opt out of champion 3-stage per-token INT8 MoE v3.1 (default ON)
#   --no-split-proj                     opt out of Split-QKV projection (MAGI2_SPLIT_PROJ=qkv, default ON)
#   --sage-sparse                       enable paired BN=128 block-sparse Sage-2 v4.1 (Tier 2; layers 0-1 stay dense)
#   --sage-top-p 0.92                   block-sparse cumulative probability mass threshold (default: 0.92)
#   --sage-local-radius 16              always-attended local KV block radius (default: 16)
#   --cache-mode Taylor|TaylorTurbo     INT8 VRAM First-Block Cache + 2nd-order TaylorSeer forecasting
#   --parallel-single-decode            force 4-GPU spatial-strip Stage 4 decode (auto ON for >=40K tok / 720p)
#   --a2a-fp8                           enable H2S-only FP8 E4M3 cross-island A2A compression (default OFF)
#   --attention-backend "Flash H8"      exact BF16 FlashAttention fallback
#   --serve-queue <dir>                 persistent resident-DiT daemon watching pending/*.json
#
# Key v0.5.0 Env Vars:
#   MAGI2_MOE_GU_SIM64=1                1-pass sim64_bf16 MoE Gate/Up (default)
#   MAGI2_SPLIT_OUT=1                   Tail-Split linear_proj/merge_linear (default)
#   MAGI2_STRIP_SHM=1                   zero-disk /dev/shm M2ST BF16 Stage 4 strips (default; 0 falls back to disk M2ST .bin)
#   MAGI2_FFMPEG_PRESET=veryfast        streaming ffmpeg preset (default)
#   MAGI2_MOE_V32=0                     experimental INT8-staged MoE v3.2 (opt-in 1)
#   MAGI2_A2A_I8=off                    cross-island INT8 grp128 A2A (modes: off|h2s|all; opt-in; default off)
#   MAGI2_MOE_ASYNC_UNPACK=0            dedicated _unpack_stream async W_down unpack (opt-in 1)
#   MAGI2_SAGE_STEP_SCHEDULE=0          adaptive sage top_p/local_radius after Step 4 (opt-in 1)
#   MAGI2_MOE_V31=1                     champion 3-stage per-token INT8 MoE (default)
#   MAGI2_SPLIT_PROJ=qkv                Split-QKV only (default); all or 0 also supported
#   MAGI2_SAGE_SPARSE_BN64=0            paired BN=128 sparse kernel (default); 1 forces legacy BN=64 fallback
```

### 5. Same-Boot ABBA Profiling & Parity Gate
```bash
# Baseline 8A (v0.4.0 reference: Split-Out OFF, sim64_bf16 OFF)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SPLIT_OUT=0 MAGI2_MOE_GU_SIM64=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --save-out ./v05_parity_ref.pt

# v0.5.0 Tier-1 Default (strict parity gate)
CUDA_DEVICE_ORDER=PCI_BUS_ID \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --compare-out ./v05_parity_ref.pt --min-cosine 0.995

# v0.5.0 Tier-2 (sim64_bf16 + Split-Out, paired BN=128 block-sparse, top_p=0.92)
CUDA_DEVICE_ORDER=PCI_BUS_ID \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --sage-sparse --sage-top-p 0.92 \
  --compare-out ./v05_parity_ref.pt --min-cosine 0.985
```

---

## Pitfalls & Verified Dead-Ends

See [docs/PITFALLS.md](docs/PITFALLS.md) for the complete list of hard-won 4× CMP 170HX findings, including:
- Why `CUDA_DEVICE_ORDER=PCI_BUS_ID` is mandatory on heterogeneous-SM 170HX cards (`122/128/128/124`).
- Why GA100's 4-wide XU/SFU pipe bottlenecked v0.2 Sage-2 at `176 TOPS` and how IEEE-754 magic `+12582912.0f` (`FADD`) unlocked **`234.4 TOPS`**.
- Why experimental `MoE v3` (`BM=64` 2-stage + `grp256` + blind `GPU_PLAN=1` + `epb=16`) lost (`2,418 ms` vs `2,122 ms`), while champion 3-stage per-token `MoE v3.1` won (`-138 ms/step` AND higher SSIM by removing BF16 `W_down` truncation).
- Why `MAGI2_SPLIT_PROJ=qkv` beats `all` (avoiding `aux_s` SM contention with `moe_route`), and how per-layer `non_moe_qbuf` `pop()` + post-load `empty_cache()` fixed a `+2.15 GiB` load-time leak.
- Why Gaussian microbenchmarks invert on heavy-tailed DiT activations (`INT8 grp128` `0.9936` vs `FP8` `0.9989`), and why `MAGI2_A2A_FP8=h2s` was rejected after collapsing 44.1 kHz audio waveform phase (`lag0_cos 0.9255 → 0.1580`) for only `-16 ms/step`.
- Why GA100's XU-pipe quant stall made INT8-staged `MoE v3.2` lose (`4,412–4,427 ms`) while 1-pass `sim64_bf16` + 2D `G=8` swizzle + stride-72 `sOut` bank-conflict fix cut `moe_gu` `-132.4 ms/step` (stride-72 alone worth `-43.7 ms/step`).
- Why zero-copy `/dev/shm` `M2ST` strip IPC needs dynamic free-space gating, `set_device` + `torch.no_grad()` in the background `AudioVAE` thread, and leak-proof `finally` cleanup.
- Why `MAGI2_MOE_ASYNC_UNPACK=1` requires a dedicated `_unpack_stream` (never share `_copy_stream` with inter-layer H2D prefetch), and why Layers 0–1 must remain dense under `--sage-sparse` to unlock TaylorSeer First-Block Cache hits.

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for full upstream attributions to [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2), `MAGI-2-ComfyUI` / `comfy-kitchen`, and sibling 4× CMP 170HX engines [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) and [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
