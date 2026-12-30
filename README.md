<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 Zero-Spill SM80 C++ EP=4/SP=4 on 4x CMP 170HX 80GB" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-105%2F105%20%7C%2080%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  All-VRAM <b>Ulysses SP=4 + MoE EP=4</b> inference engine, a <b>3-TU zero-spill <code>sm_80</code> CUDA C++ engine</b> (<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>, <b>105/105 compiled kernels · 80 C ABI exports · 45/45 Tier-1 tests</b>, <code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code> gate), and <b>Async Dual-Island NV12-P2P + 4-Slot Full-Duplex Copy-Engine DMA <code>all_to_all</code></b> for <b>MAGI-2</b> (<code>482B / 27B active audio-video DiT · W4A8 · 36/36 MoE resident in VRAM</code>) on four <b>NVIDIA CMP 170HX 80GB</b> GPUs at <b>270 W</b>.<br/>
  <b>v0.6.0</b> pushes <b>540p 16-step denoise</b> from <code>141.7 s</code> → <code>97.6 s</code> (v0.1) → <code>79.7 s</code> (v0.2) → <code>73.6 s</code> (v0.3) → <code>72.6 s</code> (v0.4) → <code>69.8 s</code> (v0.5) to <b><code>68.9 s</code> Tier-1 Default</b> (<code>SSIM 0.9619 / 32.72 dB / Audio 0.9457</code>) / <b><code>61.9 s</code> Tier-2 Recommended</b> (<code>--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse</code>, <code>Audio 0.9986 / env 0.9998</code>) / <b><code>52.1 s</code> Tier-2 + <code>Taylor</code></b> (<b><code>2.06× / 2.29× / 2.72×</code> vs baseline</b>), and <b>720p I2V 16-step denoise</b> to <b><code>181.2 s</code> Tier-1 Default</b> (<code>34+1 Single-Slot</code>, <code>74.90 GiB</code> = <code>-1.71 GiB</code>, <b><code>0</code> allocator retries</b>, <code>SSIM 0.9675 / 31.83 dB / Audio 0.9947</code>) / <b><code>118.3 s</code> Tier-2 Recommended</b> (<code>0.81 s</code> GPU 4-buffer HIT ×4, <code>75.67 GiB</code> = <code>-0.95 GiB</code>, <b><code>0</code> retries</b>, <code>2.83×</code>) / <b><code>114.8 s</code> Tier-2 Turbo</b> (<code>--sage-dense-steps 1</code>, <b><code>2.92×</code></b> vs baseline), plus <b><code>5.7–6.2 s</code> (540p) / <code>8.1–8.8 s</code> (720p: <code>8.1 s</code> Tier-2 <code>d=2</code>, <code>8.4 s</code> Tier-2 <code>d=1</code>, <code>8.8 s</code> Tier-1 Fast) Stage 4 VAE decode</b>.
</p>

---

## Highlights & Key Engineering Wins

### v0.6.0: Ping-Pong Async <code>W_gu/W_dn</code> Unpack, Track F1 Modality-Aware Mixed-Precision A2A, Track F2 Single-Slot Persistent Offload, Track F5b Sparse Mask Reuse, Track F5a <code>--sage-dense-steps 1</code>

- **3-TU Zero-Spill SM80 C++ Engine (`105/105` compiled SM80 entry kernels · `80` C ABI exports · `45/45` Tier-1 tests · `0 bytes stack / 0 bytes spill / 0 bytes lmem`)**:
  - All v0.6 kernels pass `build_sm80_ext.sh`'s hard zero-spill/zero-lmem gate on `nvcc 12.4` for `sm_80`; the `80` C ABI exports are `55` in `magi2_sm80_ext.cu` + `18` in `magi2_moe_int8.cu` + `7` in `magi2_sage_attn.cu`.
- **Ping-Pong Async `W_gu` + `W_dn` Unpack (`MAGI2_MOE_ASYNC_UNPACK=1`, default ON in v0.6.0; opt-out `--no-moe-async-unpack`)**:
  - Overlaps `unpack(W_dn[bi])` with `W_gu[bi]` AND `unpack(W_gu[bi+1])` with `W_dn[bi]` on a dedicated `_unpack_stream` (`_ev_unpack_start/done`, `_ev_gu_free/done`).
  - Cuts `moe_mlp_total` by **`-27.2 to -31.9 ms/step`** across Tier-1 (`9B`: `1,822.5 → 1,795.3 ms`) and Tier-2 (`9H`: `1,828.1 → 1,796.2 ms`), **bit-exact**, with **`0 GiB` extra VRAM** (`peak_vram` unchanged `74.75 GiB`).
- **Track F1 — Modality-Aware Mixed-Precision Cross-Island A2A (`--a2a-fp8-mixed h2s|all`, `MAGI2_A2A_FP8_MIXED`, default `off`; opt-in for Tier-2)**:
  - Compresses ONLY the contiguous video token span per rank into FP8 E4M3 grp128 while preserving **100% of audio & text tokens in exact BF16** across all 4 ranks (`magi2_a2a_run_fp8_mixed` / `magi2_a2a_run_async_fp8_mixed`, symmetric `global_max_wire` DMA loop, rank-symmetric `span_key = (step_idx, rows, valid)`).
  - **Solves v0.5's audio-phase collapse**: unguarded full-tensor A2A quantization crushed 44.1 kHz audio `lag0_cos` to `0.1580`; Track F1 restores **`Audio lag0_cos = 0.9986` (`env20ms_cos = 0.9998`)** at 540p (`h2s`) and **`0.9900` (`env 0.9993`)** at 720p (`h2s` + Taylor) while cutting Tier-2 `a2a_wait` by `-64.9 ms` (`h2s`) to `-136.7 ms` (`all`).
  - Recommended Tier-2 setting: `--a2a-fp8-mixed h2s` (keeps S2H QKV & MoE router inputs exact BF16; gives both higher SSIM and higher AudioCos than `all`).
- **Track F2 — Zero-Retry Single-Slot Persistent Offload (`MAGI2_SINGLE_SLOT_OFFLOAD=1`, default ON; opt-out `--no-single-slot-offload`)**:
  - Replaces per-layer double-buffered H2D allocation with ONE persistent `1.705 GiB` GPU offload slot synchronized via `_ev_offload_ready`/`_ev_offload_free`, putting 720p (`~63.3K` tokens) at **`34/36` resident + 1 slot = `35` VRAM layers** (`-1.71 GiB` peak VRAM: `76.61 → 74.90 GiB` Tier-1 Fast, `76.62 → 75.67 GiB` Tier-2 Taylor).
  - Eliminates all `46` (T1) / `18` (T2) `expandable_segments` allocator retries at 720p and unlocks **4-buffer GPU-resident INT8 TaylorSeer** (720p HIT latency `0.90 s → 0.81 s`). Zero overhead at 540p (`36/36` resident).
- **Track F5b — Cross-Step Sparse Block-Mask Bitset Save/Reuse (`--sage-mask-reuse`, `MAGI2_SAGE_MASK_REUSE=1`, default `START=2`, `INTERVAL=2`)**:
  - Packs `ActiveKIdx` into a 1-bit-per-K-block bitset (`63.2 KiB`/chunk @ 540p, `~9.4 MiB` total @ 540p / `~40 MiB` @ 720p) via `k_sm80_sage_v4_pack_block_mask` and unpacks via warp-parallel `__ballot_sync`/`__popc` (`k_sm80_sage_v4_unpack_block_mask`).
  - **100% bit-exact (`torch.equal`)** in Tier-1 `[43a]`; saves **`-0.12 to -0.15 ms/chunk`** (`[43b]`) and **`-31.4 ms/step` Step 2 wall** (`3,665.7 → 3,634.3 ms`) with **`attn_total: 1,669.3 → 1,621.3 ms` (`-48.0 ms`)** (`9F → 9G`) for `+0.01 GiB` VRAM.
- **Track F5a — Opt-In `--sage-dense-steps 1` Turbo Knob**:
  - Skipping the 2nd Flash H8 dense warmup step saves **`-3.5 s`** at 720p (`118.3 → 114.8 s` denoise, `2.92×` vs baseline, `SSIM 0.9073`, `AudioCos 0.9841 / env 0.9988`). Default remains `--sage-dense-steps 2` (`SSIM 0.9336`, `AudioCos 0.9900`).
- **Hardware-Evaluated Opt-In / Rejected Tracks (Documented Honestly)**:
  - **Track F3 (`--moe-w4-fused`) & Track F4 (`--w4a8-cpp`)**: Implemented, zero-spill (`126–128` regs, `0 B` spill), bit-exact (`[40a] max_abs=0.0`, `[42a] cos=0.99999`), ALU E4M3 decode + warp-shuffle codebook + 1-pass `D=6144/8192` FWHT (`1,441–1,505 GB/s`). Kept **opt-in OFF** because on GA100 (`sm_80`) repeating 16-entry codebook lookups across `8–64` M-tiles saturates the 4-wide MIO pipe (`130–198 TOPS` vs 2-pass decode+TC GEMM at `215–406 TOPS`, `0.62×` / `0.44–0.65×`).
  - **Track F5c (`flash-linear-attention` / `fla-core` for `Qwen3.5-27B`)**: Tested `fla-core==0.6.2` on `transformers 5.17.0` and uninstalled after proving `+67 s` cold Triton JIT tax and `8.7–8.8 s` warm vs `7.6–8.0 s` without `fla` (`stream_layers=True` is PCIe/NVMe I/O-bound reading `16.6 GiB`, not compute-bound).

### v0.5.0 Foundation: Track E2-Winner 1-Pass `sim64_bf16` + 2D `G=8` Swizzle + Stride-72 `sOut`, Track E1 Zero-Extra-VRAM Split-Out, Track E3 Zero-Disk `/dev/shm` M2ST Stage 4 VAE, Track E4 Opt-In Sage Step Schedule

- **3-TU Zero-Spill SM80 C++ Engine (`94/94` compiled SM80 entry kernels · `73` C ABI exports · `39/39` Tier-1 tests · `0 B` stack/spill/lmem at v0.5.0)**:
  - All v0.5 kernels passed `build_sm80_ext.sh`'s hard zero-spill/zero-lmem gate on `nvcc 12.4` for `sm_80`.
- **Track E2-Winner — 1-Pass `sim64_bf16` + 2D `G=8` L2-Swizzle + Stride-72 Bank-Conflict-Free `sOut` (`MAGI2_MOE_GU_SIM64=1` default ON; opt-out `--no-moe-gu-sim64`)**:
  - `k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<kIndirect>` (`mode=2` on `magi2_moe_gate_up_swiglu_fwht_i8_v32`, `BM=128×BN=64+64×BK=64`, 3-stage `cp_wait<1>()`, `48 KiB` SMEM vs `80 KiB` in `v3.1`, `126/128` regs, `0 B` spill, `2 CTAs/SM`) computes Gate AND Up in **1 pass over K** (eliminating `sGate` BF16 intermediate truncation — Gate stays FP32 until `swiglu7_f32(g, u)`), schedules CTAs with a **2D `G=8` L2-swizzle bijection** (all 32 N-blocks share 512 KiB of `A` and 8 consecutive M-tiles of the same expert share 2 MiB of `W_gu` in L2), pads `sOut` row stride `64 → 72` `uint16_t` (`18,432 B <= 24,576 B`) to **eliminate 8-way SMEM bank conflicts on `STS.32`**, and writes out via 4 coalesced `uint4` (`STG.128`) BF16 stores feeding `launch_fwht256_to_i8_pertok`.
  - Real 4-GPU 540p skewed MoE win: **`moe_gu` `949.5 → 817.1 ms` (`-132.4 ms/step`, `1.162×` faster!)**, 36-layer `moe_mlp` **`1,992.6 → 1,815.8 ms` (`-176.8 ms/step`)**, **`+0.00 GiB` extra VRAM**, higher accuracy (`[38a]` `cos_f32=0.999933`; 720p E2E SSIM `+0.0010` T1 / `+0.0026` T2 over v0.4.0!).
  - Experimental INT8-staged `MAGI2_MOE_V32=1` (`mode=0/1`, `-96 MiB` VRAM) stays opt-in; the dedicated `_unpack_stream` async `W_down` unpack (`--moe-async-unpack`, `MAGI2_MOE_ASYNC_UNPACK=1`, `[39b]` 16/16 iters bit-exact) was kept opt-in in v0.5.0 and **promoted to default ON (`1`) in v0.6.0** as Ping-Pong Async `W_gu` + `W_dn` Unpack.
- **Track E1 — Zero-Extra-VRAM Tail-Split `linear_proj` & `merge_linear` (`MAGI2_SPLIT_OUT=1` default ON; opt-out `--no-split-out`)**:
  - Reorders input columns `K=8192 → (6144, 2048)` at load time on aligned Hadamard-256 blocks (12+4 attention heads / 3+1 MoE heads) via `k_sm80_h2s_perm_sigmoid_gate_chunk_strided` (`[36b]` bit-exact 4/4 chunks, `[37]` `cos=0.999995`), launching the 6144-col W4A8 projection immediately when Chunk/Head 2 H2S lands to overlap 100% of final Chunk/Head 3 H2S DMA!
  - Cuts `a2a_wait` from **`582.0 → 465.7 ms`** standalone (`-58.6 ms/step` on `v3.1`) and **`582.0 → 407.7 ms`** combined with `sim64_bf16` (**`-213.3 ms/step`** total!), with **0.00 GiB extra VRAM** and sequential `_fwd_split_k` freeing `x_012` before `x_3`.
  - Cross-island `INT8 grp128` A2A (`--a2a-i8 h2s|all`, choices `0|off|h2s|all`, default `off`) and unguarded `FP8 E4M3 h2s` (`--a2a-fp8`, default OFF) stay opt-in; exact BF16 A2A remains default unless the modality-aware Track F1 flag is enabled. Hardware verification showed heavy-tailed DiT outliers push `INT8 grp128` below `0.995` (`0.9936`), and unguarded `FP8 h2s` collapsed 44.1 kHz audio waveform phase (`lag0_cos 0.9255 → 0.1580`) — fixed in v0.6.0 by Track F1's video-only span quantization.
- **Track E3 — Zero-Disk `/dev/shm` `M2ST` BF16 Spatial-Strip Stage 4 VAE + Concurrent `AudioVAE` + Streaming `ffmpeg veryfast` (default ON; disk fallback `MAGI2_STRIP_SHM=0`)**:
  - Eliminates disk `.pt` serialization and duplicate `tobytes()` CPU copies: 4 ranks write `bfloat16` spatial strips directly to `/dev/shm` via zero-copy `.tofile()` with `M2ST` 28-byte header validation, dynamic free-space gating (`1.25× + 256 MiB`), and leak-proof `finally` cleanup (`SHM_CLEAN` verified across all runs).
  - Overlaps Rank-0 GPU `AudioVAE` decode (dedicated `set_device` + `torch.no_grad()`) concurrently with CPU strip blending, and streams RGB24 frames directly into `ffmpeg -preset veryfast` (`MAGI2_FFMPEG_PRESET`) with atomic `.tmp.mp4 → os.replace()`.
  - Cuts Stage 4 total decode + mux time by **`-30% to -34%`** (540p) and **`~3.8–4.0×`** vs 1-GPU baseline (720p): **720p** (`valid=63,319 >= 40,000`) auto-enables 4-GPU `/dev/shm` `M2ST` BF16 spatial-strip decode + concurrent `AudioVAE` + streaming `ffmpeg veryfast` (**`11.0–11.3 s → 8.1–8.8 s`** in v0.6.0, `~3.8–4.0×` vs `~32 s`, zero horizontal seams); **540p** (`valid=32,344 < 40,000`) runs single-clip **Rank-0 BF16 TurboVAED + concurrent `AudioVAE` + streaming `ffmpeg veryfast`** by default (**`5.7–6.2 s`** in v0.6.0, **`-30% to -34%`**), and supports 4-GPU strip mode via `--parallel-single-decode`.
- **Track E4 — Opt-In `--sage-step-schedule` & 540p `--cache-mode Taylor` Validation**:
  - `--sage-step-schedule` (requires `--sage-sparse`, opt-in) gently adapts `top_p`/`local_radius` after Step 4, cutting 720p Tier-2 denoise in v0.5.0 from **`116.9 s → 114.3 s`** (`8.18–8.33 s/st` full / `0.85 s` HIT ×4, **`2.93×`** vs baseline, `SSIM 0.9275 / AudioCos 0.9906`).
  - 540p Tier-2 + `--cache-mode Taylor` (3 HITs @ `0.31 s`) reached **`53.0 s` denoise + `5.6 s` decode = `86.6 s` total end-to-end wall (`2.67×` vs baseline)** in v0.5.0.

### v0.4.0 Foundation: Champion 3-Stage INT8 MoE v3.1, Paired BN=128 Sage-2 v4.1 & Zero-Extra-VRAM Split-QKV

- **3-TU Zero-Spill SM80 C++ Engine (`81/81` compiled SM80 entry kernels · `67` C ABI exports · `35/35` Tier-1 tests · `0 B` stack/spill/lmem at v0.4.0)**:
  - All new v0.4 kernels passed `build_sm80_ext.sh`'s hard zero-spill/zero-lmem gate on `nvcc 12.4` for `sm_80`.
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

### v0.2.0 & v0.1.0 Foundation (All Preserved in v0.6.0)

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
> **Testbed & Methodology**: Dual-socket Intel Xeon E5-2687W v4 (48 threads, 512 GiB RAM) + **4× NVIDIA CMP 170HX 80GB** (`122/128/128/124` SMs, `79.30 GiB` usable HBM2e @ `1,949 GB/s`, `270 W` power limit, Dual-NV12 islands `{0,1}` on NUMA 0 and `{2,3}` on NUMA 1, `4× PCIe Gen3 x16`). `CUDA_DEVICE_ORDER=PCI_BUS_ID`, PyTorch `2.14.0+cu126`, `nvcc 12.4`, `36/36` MoE layers VRAM-resident at 540p (`34+1=35` single-slot at 720p). All numbers below are real live 4-GPU measurements with identical prompts and `seed=42`.

### 0. v0.6.0 Same-Boot 4-GPU 540p ABBA Isolation Matrix (`9A–9H`, `valid=32,344, epb=32`)

| Configuration | Step 2 Wall | vs `9A` | `attn_total` | `moe_mlp` | `a2a_wait` | `peak_vram` | 40L Parity (`v_vid` / `v_aud` cos) |
|---|---:|---:|---:|---:|---:|---:|---|
| `9A` v0.5.0 Tier-1 ref (`ASYNC_UNPACK=0`, all v0.6 tracks off) | `4,145.7 ms` | `1.000×` | `2,158.6 ms` | `1,822.5 ms` | `434.6 ms` | `74.75 GiB` | Reference |
| `9B` `9A` + Ping-Pong Async Unpack (`MAGI2_MOE_ASYNC_UNPACK=1`, bit-exact) | **`4,142.0 ms`** | `1.001×` | `2,174.4 ms` | **`1,795.3 ms`** (`-27.2 ms`) | `416.2 ms` | `74.75 GiB` | `0.9977 / 0.9994` |
| `9C` `9A` + Track F1 mixed `h2s` | `4,154.0 ms` | `0.998×` | — | — | **`377.7 ms`** (`-56.9 ms`) | `74.75 GiB` | `0.9995 / 0.9996` (dense attention hides A2A) |
| `9D` `9A` + Track F1 mixed `all` | `4,153.2 ms` | `0.998×` | — | — | **`336.0 ms`** (`-98.6 ms`) | `74.75 GiB` | `0.9991 / 0.9990` (dense attention hides A2A) |
| `9E` v0.5.0 Tier-2 Sparse `0.92` ref | `3,687.0 ms` | `1.124×` | `1,696.0 ms` | `1,826.9 ms` | `600.7 ms` | `74.75 GiB` | `0.9959 / 0.9969` |
| `9F` `9E` + Track F1 mixed `h2s` | **`3,665.7 ms`** | **`1.131×`** (`-21.3 ms` vs `9E`) | `1,669.3 ms` | `1,811.4 ms` | `535.8 ms` | `74.75 GiB` | `0.9951 / 0.9970` |
| `9G` `9F` + Track F5b Sparse Mask Reuse | **`3,634.3 ms`** | **`1.141×`** (`-52.7 ms` vs `9E`) | **`1,621.3 ms`** | — | `532.1 ms` | `74.76 GiB` | `0.9981 / 0.9960` |
| `9H` **`9G` + Track F1 mixed `all` + Ping-Pong Async Unpack — NEW RECORD** ⭐ | **`3,598.0 ms`** | **`1.152×`** (`-89.0 ms` vs `9E`) | **`1,615.7 ms`** | **`1,796.2 ms`** | **`464.0 ms`** (`-136.7 ms`) | **`74.76 GiB`** | **`0.9978 / 0.9965`** |

> **Track F2 single-slot offload smoke** (`9A` with `--resident-moe-layers 34`): `peak_vram = 73.05 GiB` (`-1.70 GiB`), `cos = 0.9989 / 0.9997`; 540p stays `36/36` resident, while 720p uses `34+1 = 35` VRAM layers. Track F5b is 100% bit-exact (`torch.equal`) in Tier-1 `[43a]`, saves `-0.12 to -0.15 ms/chunk` (`[43b]`) and `-31.4 ms/step` Step 2 wall (`3,665.7 → 3,634.3 ms`) with `attn_total: 1,669.3 → 1,621.3 ms` (`-48.0 ms`) (`9F → 9G`) for `+0.01 GiB` VRAM. Track F1 restores `Audio lag0_cos = 0.9986` (`env20ms_cos = 0.9998`) at 540p (`h2s`) and `0.9900` (`env 0.9993`) at 720p (`h2s` + Taylor), versus `0.1580` for unguarded full-tensor FP8 A2A.

### 1. 6-Generation End-to-End Video + Audio Generation (16 Denoise Steps, 12.5 fps, 5 s Stereo, `seed=42`)

| Workload | Baseline (Triton+NCCL) | `v0.1.0` | `v0.2.0` (`4D`) | `v0.3.0` (T1 / T2) | `v0.4.0` (T1 / T2) | `v0.5.0` (T1 / T2 / Taylor) | **`v0.6.0` Tier-1 Default** | **`v0.6.0` Tier-2 Recommended** | **Speedup vs Baseline** | **E2E Fidelity vs `Flash H8`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **540p T2V** (`896×512`, `Off`) | `141.7 s` (`8.40 s/st`) | `97.6 s` (`5.86 s/st`) | `79.7 s` (`4.80 s/st`) | `73.6 s` / `69.4 s` | `72.6 s` / `66.3 s` | `69.8 s` / `62.4 s` / `53.0 s` | **`68.9 s`** (`4.08–4.20 s/st`, `74.73 GiB`, **`2.06×`**) | **`61.9 s`** (`3.60–3.66 s/st`, `74.75 GiB`, **`2.29×`**); +`Taylor`: **`52.1 s`** (`3.63–3.68 s/st`, `0.31 s` HIT ×3, `75.49 GiB`, decode `5.8 s`, wall **`86.4 s`**, **`2.72×`**) | **`2.06×` / `2.29×` / `2.72×`** | **v0.6.0 T1 Default** (`Ping-Pong ON`, `Off`): **SSIM `0.9619`** · `32.72 dB` · **Audio `0.9457`** (`env 0.9975`)<br/>**v0.6.0 T2 Recommended** (`--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse`, `Off`): **SSIM `0.8898`** · `26.88 dB` · **Audio `0.9986`** (`env 0.9998`)<br/>**v0.6.0 T2 + `Taylor`** (`--a2a-fp8-mixed all --sage-mask-reuse --cache-mode Taylor`): SSIM `0.7452` · `21.50 dB` · **Audio `0.9370`** (`env 0.9919`, vs v0.5's `0.2207`) |
| **720p I2V** (`1280×720`, `63.3K tok`) | `335.0 s` (`22.5 s` / `4.35 s` HIT) | `216.1 s` (`14.7 s` / `1.22 s`) | `184.2 s` (`12.48 s` / `1.17 s`) | `183.9 s` / `126.4 s` | `181.0 s` / `120.8 s` | `179.6 s` / `116.9 s` / `114.3 s` | **`181.2 s`** (`34+1` Single-Slot + `Ping-Pong`, `Fast`; `10.83–11.32 s/st`, **`74.90 GiB` = `-1.71 GiB`**, **0 retries**, **`1.85×`**) | **`118.3 s`** (`34+1` + `--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --cache-mode Taylor`, `d=2`; `8.74–8.93 s` full / **`0.81 s` GPU 4-buf HIT ×4**, **`75.67 GiB` = `-0.95 GiB`**, **0 retries**, decode `8.1 s`, **`2.83×`**); Turbo `--sage-dense-steps 1`: **`114.8 s`** (wall `155.0 s`, decode `8.4 s`, **`2.92×`**) | **`1.85×` / `2.83×` / `2.92×`** | **v0.6.0 T1 Default**: **SSIM `0.9675`** · **`31.83 dB`** · **Audio `0.9947`** (`env 0.9998`)<br/>**v0.6.0 T2 Recommended**: **SSIM `0.9336`** · **`26.08 dB`** · **Audio `0.9900`** (`env 0.9993`)<br/>**v0.6.0 T2 Turbo** (`--sage-dense-steps 1`): SSIM `0.9073` · `24.77 dB` · **Audio `0.9841`** (`env 0.9988`) |
| **Stage 4 VAE + AudioVAE + Streaming MP4 Decode (540p / 720p)** | `~32 s` (720p 1-GPU) | `~32 s` | `~32 s` | `8.9 s` / `8.3 s` | `540p ~8.5–9.0 s` / `720p 11.0–11.3 s` (disk `.pt`) | `540p 5.6–6.3 s` / `720p 8.0–8.4 s` (`/dev/shm` `M2ST`, `SHM_CLEAN`) | **`5.7–6.2 s`** (540p single-clip Rank-0 BF16 TurboVAED + concurrent `AudioVAE` + streaming `ffmpeg veryfast`) | **`8.1–8.8 s`** (720p 4-GPU `/dev/shm` `M2ST` strip decode + concurrent `AudioVAE` + streaming `ffmpeg veryfast`, `SHM_CLEAN`; `8.1 s` Tier-2 `d=2`, `8.4 s` Tier-2 `d=1`, `8.8 s` Tier-1 Fast) | **`~3.8–4.0×`** (720p) / **`-30% to -34%`** (540p) | 540p `valid=32,344 < 40,000` default single-clip; 720p auto strip mode; `/dev/shm` `M2ST` BF16 strips + concurrent `AudioVAE` + streaming `ffmpeg veryfast` |

> **Thermal wall, VRAM & fidelity transparency**: At 720p, the single-run `v0.6.0` T1/T2 thermal wall (`181.2 / 118.3 s`) is within ~1% of `v0.5.0` (`179.6 / 116.9 s`), because both are already pinned at the 270 W thermal/power ceiling — but v0.6.0 slashes peak VRAM by **`-1.71 / -0.95 GiB`** (`74.90 / 75.67 GiB`), eliminates **all `46` (T1) / `18` (T2) `expandable_segments` allocator retries** (`0` retries), cuts 720p TaylorSeer HIT latency **`0.90 s → 0.81 s`** via 4-buffer GPU-resident INT8 TaylorSeer, and raises **SSIM + PSNR + AudioCos across the board** (`0.9675 / 31.83 dB / 0.9947` T1, `0.9336 / 26.08 dB / 0.9900` T2, `0.9073 / 24.77 dB / 0.9841` T2 Turbo). Track F1's `h2s` mode is the recommended Tier-2 setting: it keeps S2H QKV & MoE router inputs exact BF16 and compresses only the contiguous video token span, restoring 540p `Audio lag0_cos = 0.9986` (`env20ms_cos = 0.9998`) and 720p `0.9900` (`env 0.9993`) instead of v0.5's `0.1580` audio-phase collapse. Track F3 (`--moe-w4-fused`) and Track F4 (`--w4a8-cpp`) remain opt-in OFF on GA100 because repeated 16-entry codebook lookups saturate the 4-wide MIO pipe (`130–198 TOPS` vs `215–406 TOPS` 2-pass decode+TC GEMM); Track F5c `fla-core==0.6.2` was tested and uninstalled after `+67 s` cold Triton JIT tax and `8.7–8.8 s` warm vs `7.6–8.0 s` without `fla`.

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

- **Physical Roofline Check**: At `3.60–3.66 s/step` (`540p` v0.6.0 Tier-2 Recommended) / `4.08–4.20 s/step` (`540p` v0.6.0 Tier-1 Default) and `8.74–8.93 s/step` (`720p` v0.6.0 Tier-2 Recommended + `0.81 s` HIT) / `10.83–11.32 s/step` (`720p` v0.6.0 Tier-1 Default), every major SM80 kernel operates near CMP 170HX's 270 W physical ceiling: 2-CTA Sage-2 v4 (`234.4 TOPS` at 720p, `228.6 TOPS` at 540p), paired-block `BN=128` Sage-2 v4.1 (`6.62×` in 16K `[33c]`), 1-pass `sim64_bf16` MoE Gate/Up (`48 KiB` SMEM, stride-72 bank-conflict-free `sOut`, 2D `G=8` L2-swizzle) with Ping-Pong Async `W_gu/W_dn` Unpack (`-27.2 to -31.9 ms/step`), 2-CTA INT8 `W_down` (`334 TOPS` microbench), `W4A8→INT8` unpack (`1,466 GB/s` HBM2e), `FWHT-256→INT8` (`1,338 GB/s`), and 4-Chunk Async Dual-Island A2A with Tail-Split `Split-Out` overlap (`~60%` hidden) plus modality-aware mixed-precision video-span A2A (`a2a_wait 464.0 ms` in `9H`). `9H` hits **`3,598.0 ms`** (`1.152×` vs `9A`, `-89.0 ms` vs `9E`), while Tier-2 block-sparse + Sparse Mask Reuse + INT8 TaylorSeer + zero-disk `M2ST` Stage 4 breaks past the dense roofline to `3.60–3.66 s/step` (540p) and `118.3 s` denoise + `8.1–8.8 s` decode (720p), with `--sage-dense-steps 1` reaching `114.8 s` (`2.92×`).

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

### 2. Build the Zero-Spill SM80 CUDA C++ Extension (3 TUs, 105 Kernels, 80 C ABI)
```bash
cd magi2_4gpu
bash build_sm80_ext.sh
# Fails automatically if ANY kernel reports >0 bytes stack frame, spill, or lmem!
```

### 3. Verify Tier-1 Kernels (Single GPU, 45/45 Tests)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. Run 4-GPU Video + Audio Generation
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# v0.6.0 Tier-1 Default (Ping-Pong Async W_gu/W_dn Unpack + Single-Slot Offload ON):
# 540p T2V (68.9s denoise, 4.08-4.20 s/st, SSIM 0.9619 / 32.72 dB / Audio 0.9457, 74.73 GiB, 2.06x)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# v0.6.0 Tier-2 Recommended (--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s + mask reuse):
# 540p T2V (61.9s denoise, 3.60-3.66 s/st, SSIM 0.8898 / 26.88 dB / Audio 0.9986 env 0.9998, 74.75 GiB, 2.29x)
# Note: --sage-mask-reuse enables Track F5b cross-step block-mask bitset reuse (see flag table).
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --cache-mode Off \
  --output ./outputs/out_540p_t2.mp4

# v0.6.0 Tier-2 Recommended + Taylor (720p I2V: 118.3s denoise + 8.1s 4-GPU /dev/shm M2ST strip decode (8.1-8.8s overall),
#   0.81s GPU 4-buf HIT x4, 75.67 GiB = -0.95 GiB, 0 retries, 2.83x, SSIM 0.9336 / 26.08 dB / Audio 0.9900)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --cache-mode Taylor \
  --output ./outputs/out_720p_i2v.mp4

# v0.6.0 Tier-2 Turbo (--sage-dense-steps 1): 114.8s denoise, wall 155.0s, decode 8.4s, 2.92x,
#   SSIM 0.9073 / 24.77 dB / Audio 0.9841 (env 0.9988)
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --sage-dense-steps 1 --cache-mode Taylor \
  --output ./outputs/out_720p_turbo.mp4

# 540p Tier-2 + Taylor (52.1s denoise, 3.63-3.68 s/st / 0.31s HIT x3, 75.49 GiB, decode 5.8s, 86.4s wall, 2.72x):
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed all --sage-mask-reuse --cache-mode Taylor \
  --output ./outputs/out_540p_taylor.mp4

# Persistent Resident-DiT Queue Daemon (eliminates ~20s model reload between jobs):
bash magi2_4gpu/run_4gpu.sh \
  --no-enhance --resolution 540p --serve-queue ./queue_dir --output ./queue_dir/out
# Drop JSON specs into ./queue_dir/pending/*.json; touch ./queue_dir/STOP to exit cleanly (0 MiB).
```

#### Key v0.6.0 CLI Flags & Environment Variables

| CLI Flag | Env Var | Default | Notes |
|---|---|---:|---|
| `--a2a-fp8-mixed {0,off,h2s,all}` / `--no-a2a-fp8-mixed` | `MAGI2_A2A_FP8_MIXED` | `off` | Video-span-only FP8 E4M3 grp128; audio/text stay exact BF16. Recommend `h2s` for Tier-2. |
| `--sage-mask-reuse` / `--sage-mask-reuse-interval` / `--sage-mask-reuse-start` | `MAGI2_SAGE_MASK_REUSE` / `MAGI2_SAGE_MASK_REUSE_INTERVAL` / `MAGI2_SAGE_MASK_REUSE_START` | `0` (`INTERVAL=2`, `START=2`) | Track F5b 1-bit/K-block bitset reuse; 100% bit-exact, `-31.4 ms/step` Step 2 wall in `9G`. |
| `--no-single-slot-offload` | `MAGI2_SINGLE_SLOT_OFFLOAD` | `1` (ON) | Track F2 persistent `1.705 GiB` offload slot; `34+1=35` layers at 720p, `-1.71 GiB`. |
| `--moe-async-unpack` / `--no-moe-async-unpack` | `MAGI2_MOE_ASYNC_UNPACK` | **`1`** (ON in v0.6.0) | Ping-Pong Async `W_gu`/`W_dn` Unpack on `_unpack_stream`; bit-exact, `0 GiB` extra VRAM. |
| `--sage-dense-steps` | — | `2` | Opt-in `1` skips 2nd Flash H8 warmup step: `-3.5 s` at 720p (`118.3 → 114.8 s`). |
| `--moe-w4-fused` / `--no-moe-w4-fused` | `MAGI2_MOE_W4_FUSED` | `0` (OFF) | Track F3 experimental fused on-the-fly W4A8 MoE; kept OFF on GA100 (MIO saturation). |
| `--w4a8-cpp` / `--no-w4a8-cpp` | `MAGI2_W4A8_CPP` | `0` (OFF) | Track F4 native C++ W4A8 INT8 dense linear; kept OFF on GA100 (MIO saturation). |
| `--no-moe-gu-sim64` | `MAGI2_MOE_GU_SIM64` | `1` (ON) | Opt out of 1-pass `sim64_bf16` Gate/Up. |
| `--no-split-out` | `MAGI2_SPLIT_OUT` | `1` (ON) | Opt out of Tail-Split `linear_proj`/`merge_linear`. |
| `--sage-step-schedule` | `MAGI2_SAGE_STEP_SCHEDULE` | `0` (OFF) | Opt-in adaptive `top_p`/`local_radius` after Step 4 (requires `--sage-sparse`). |
| `--moe-v32` | `MAGI2_MOE_V32` | `0` (OFF) | Experimental INT8-staged MoE v3.2 (`mode=0/1`, `-96 MiB` VRAM). |
| `--a2a-i8 h2s|all` | `MAGI2_A2A_I8` | `off` | Opt-in INT8 grp128 cross-island A2A (`0|off|h2s|all`; `0.9936 < 0.995` gate). |
| `--no-moe-v31` | `MAGI2_MOE_V31` | `1` (ON) | Opt out of champion 3-stage per-token INT8 MoE v3.1. |
| `--no-split-proj` | `MAGI2_SPLIT_PROJ` | `qkv` | Opt out of Split-QKV projection (`all` or `0` also supported). |
| `--sage-sparse` | `MAGI2_SAGE_SPARSE` | `0` (OFF) | Paired `BN=128` block-sparse Sage-2 v4.1 (Tier-2; Layers 0–1 stay dense). |
| `--sage-top-p 0.92` | `MAGI2_SAGE_TOP_P` | `0.92` | Block-sparse cumulative probability mass threshold. |
| `--sage-local-radius 16` | `MAGI2_SAGE_LOCAL_RADIUS` | `16` | Always-attended local KV block radius. |
| `--cache-mode Taylor|TaylorTurbo` | — | `Off` | INT8 VRAM First-Block Cache + 2nd-order TaylorSeer forecasting. |
| `--parallel-single-decode` | — | auto | Force 4-GPU spatial-strip Stage 4 decode (auto ON for `>=40K` tok / 720p). |
| `--a2a-fp8` | `MAGI2_A2A_FP8` | `off` | Legacy unguarded H2S-only FP8 A2A; default OFF (use Track F1 mixed instead). |
| `--attention-backend "Flash H8"` | — | — | Exact BF16 FlashAttention fallback. |
| `--serve-queue <dir>` | — | — | Persistent resident-DiT daemon watching `pending/*.json`. |
| — | `MAGI2_STRIP_SHM` | `1` | Zero-disk `/dev/shm` `M2ST` BF16 Stage 4 strips (`0` falls back to disk `M2ST` `.bin`). |
| — | `MAGI2_FFMPEG_PRESET` | `veryfast` | Streaming `ffmpeg` preset. |
| — | `MAGI2_SAGE_SPARSE_BN64` | `0` | Paired `BN=128` sparse kernel (default); `1` forces legacy `BN=64` fallback. |

### 5. Same-Boot ABBA Profiling & Parity Gate
```bash
# Full v0.6 deploy gate: build zero-spill extension + Tier-1 45/45 + same-boot 9A-9H ABBA matrix
# (env-driven; requires MAGI2_REMOTE_HOST / MAGI2_REMOTE_DIR on a 4x CMP 170HX host)
bash magi2_4gpu/deploy_v06_test.sh

# 9A baseline (v0.5.0 Tier-1 reference: all v0.6 tracks off)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_A2A_FP8_MIXED=0 MAGI2_SAGE_MASK_REUSE=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --save-out ./v06_parity_ref.pt

# v0.6.0 Tier-1 Default (strict parity gate, bit-exact Ping-Pong Async Unpack)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_MOE_ASYNC_UNPACK=1 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --compare-out ./v06_parity_ref.pt --min-cosine 0.995

# v0.6.0 Tier-2 Recommended (--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s + mask reuse)
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_A2A_FP8_MIXED=h2s MAGI2_SAGE_MASK_REUSE=1 MAGI2_SAGE_MASK_REUSE_START=0 MAGI2_SAGE_MASK_REUSE_INTERVAL=2 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --sage-sparse --sage-top-p 0.92 \
  --compare-out ./v06_parity_ref.pt --min-cosine 0.985
```

---

## Pitfalls & Verified Dead-Ends

See [docs/PITFALLS.md](docs/PITFALLS.md) for the complete list of hard-won 4× CMP 170HX findings (entries `## 1`–`## 29`), including:
- Why `CUDA_DEVICE_ORDER=PCI_BUS_ID` is mandatory on heterogeneous-SM 170HX cards (`122/128/128/124`).
- Why GA100's 4-wide XU/SFU pipe bottlenecked v0.2 Sage-2 at `176 TOPS` and how IEEE-754 magic `+12582912.0f` (`FADD`) unlocked **`234.4 TOPS`**.
- Why GA100's **4-wide MIO pipe codebook saturation law** makes in-loop W4A8 GEMM (`130–198 TOPS`) lose to 2-pass decode + TC GEMM (`215–406 TOPS`) for DiT `M ≥ 128` (`## 25`), and why Ping-Pong Async `W_gu/W_dn` Unpack replaced it for `-27.2 to -31.9 ms/step` bit-exact.
- Why Track F1 modality-aware mixed-precision A2A compresses ONLY the contiguous video token span, fixes the `rem0/rem1` vs `tx_r/rx_r` buffer addressing bug, and restores 44.1 kHz audio phase (`0.1580 → 0.9986`, `## 26`).
- Why a distributed collective must never be gated on Python `id(ctx)` (`pymalloc` address reuse deadlock on Step 4), and the deterministic rank-symmetric `span_key = (step_idx, rows, valid)` fix (`## 27`).
- Why Track F2 single-slot persistent offload slashes `-1.71 GiB` peak VRAM with `0` allocator retries and unlocks 4-buffer GPU TaylorSeer (`0.90 → 0.81 s`), and why `reset_cache()` must sync `current_stream`/`_ev_offload_free` before clearing `_offload_slot_layer` (`## 28`).
- Why Track F5c `fla-core==0.6.2` on `Qwen3.5-27B` added `+67 s` cold Triton JIT tax (`75.0 s` cold / `8.7–8.8 s` warm vs `7.6–8.0 s` baseline) on an I/O-bound `stream_layers=True` encoder reading `16.6 GiB` over PCIe (`## 29`).
- Why `MAGI2_MOE_ASYNC_UNPACK=1` requires a dedicated `_unpack_stream` (never share `_copy_stream` with inter-layer H2D prefetch), and why Layers 0–1 must remain dense under `--sage-sparse` to unlock TaylorSeer First-Block Cache hits.

---

## License & Acknowledgments

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for full upstream attributions to [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2), `MAGI-2-ComfyUI` / `comfy-kitchen`, and sibling 4× CMP 170HX engines [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) and [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx).
