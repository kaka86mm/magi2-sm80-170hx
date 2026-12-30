<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 零溢出 SM80 C++ EP=4/SP=4（4× CMP 170HX 80GB）" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-94%2F94%20%7C%2073%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向四卡 <b>NVIDIA CMP 170HX 80GB</b>（<code>270 W</code> 功耗墙、双岛 <code>Dual-NV12</code>）的 <b>MAGI-2</b>（<code>482B / 27B 激活音视频 DiT · W4A8 · 36/36 MoE 全常驻显存</code>）全显存 <b>Ulysses SP=4 + MoE EP=4</b> 推理引擎、<b>3 编译单元零溢出 <code>sm_80</code> C++ 引擎</b>（<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>，<b>94/94 编译内核 · 73 个 C ABI 导出 · 39/39 Tier-1 门禁</b>，<code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code>）与 <b>异步双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA <code>all_to_all</code></b>。<br/>
  <b>v0.5.0</b> 将 <b>540p 16 步去噪</b>从 <code>141.7 s</code> → <code>97.6 s</code>（v0.1）→ <code>79.7 s</code>（v0.2）→ <code>73.6 s</code>（v0.3）→ <code>72.6 s</code>（v0.4）进一步压至 <b><code>69.8 s</code> Tier-1 默认</b>（<code>SSIM 0.9338 / 29.73 dB / 音频 0.9446</code>）/ <b><code>62.4 s</code> Tier-2（<code>--sage-sparse --sage-top-p 0.92</code>）</b> / <b><code>53.0 s</code> Tier-2 + <code>Taylor</code></b>（<b>较基线 <code>2.03× / 2.27× / 2.67×</code></b>，<code>3.64–4.25 s/步</code>，完整墙钟 <code>86.6 s</code>），并将 <b>720p I2V 16 步去噪</b>压至 <b>Tier-1 <code>179.6 s</code></b>（<code>SSIM 0.9622 / 29.83 dB / 音频 0.9962</code>）/ <b>Tier-2 + <code>Taylor</code> <code>116.9 s</code></b>（<b><code>2.87×</code></b>）/ <b>叠加 <code>--sage-step-schedule</code> <code>114.3 s</code></b>（<b><code>2.93×</code></b> vs 基线），外加 <b>540p <code>5.6–6.3 s</code> / 720p <code>8.0–8.4 s</code> Stage 4 VAE 解码</b>。
</p>

---

## 核心技术亮点

### v0.5.0：Track E2-Winner 单遍 `sim64_bf16` + 2D `G=8` Swizzle + 步长 72 `sOut`、Track E1 零额外显存 Split-Out、Track E3 零磁盘 `/dev/shm` M2ST Stage 4 VAE、Track E4 可选 Sage 步调度

- **3-TU 零溢出 SM80 C++ 引擎（`94/94` 编译内核 · `73` 个 C ABI 导出 · `39/39` Tier-1 自检全过 · `0 B` 栈/溢出/lmem）**：
  - 全部 v0.5 内核均在 `nvcc 12.4` `sm_80` 下通过 `build_sm80_ext.sh` 的硬零溢出/零 lmem 门禁。
- **Track E2-Winner — 单遍 `sim64_bf16` + 2D `G=8` L2-Swizzle + 步长 72 无 Bank 冲突 `sOut`（`MAGI2_MOE_GU_SIM64=1` 默认开启；可用 `--no-moe-gu-sim64` 关闭）**：
  - `k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<kIndirect>`（`magi2_moe_gate_up_swiglu_fwht_i8_v32` 上 `mode=2`，`BM=128×BN=64+64×BK=64`，3-stage `cp_wait<1>()`，`48 KiB` SMEM（`v3.1` 为 `80 KiB`），`126/128` 寄存器，`0 B` 溢出，`2 CTA/SM`）在**单遍 K** 内同时计算 Gate 与 Up（消除 `sGate` BF16 中间截断——Gate 保持 FP32 直至 `swiglu7_f32(g, u)`），并以 **2D `G=8` L2-swizzle 双射**调度 CTA（全部 32 个 N-block 共享 512 KiB 的 `A`，同一专家的 8 个连续 M-tile 共享 2 MiB 的 `W_gu` 驻留 L2），同时将 `sOut` 行步长从 `64 → 72` 个 `uint16_t` 填充（`18,432 B <= 24,576 B`）以**消除 `STS.32` 上的 8 路 SMEM bank 冲突**，并通过 4 次合并 `uint4`（`STG.128`）BF16 写回馈入 `launch_fwht256_to_i8_pertok`。
  - 四卡 540p 偏斜 MoE 实测收益：**`moe_gu` `949.5 → 817.1 ms`（`-132.4 ms/步`，`1.162×` 加速！）**，36 层 `moe_mlp` **`1,992.6 → 1,815.8 ms`（`-176.8 ms/步`）**，**额外显存 `+0.00 GiB`**，精度更高（`[38a]` `cos_f32=0.999933`；720p 端到端 SSIM 相对 v0.4.0 提升 T1 `+0.0010` / T2 `+0.0026`！）。
  - 实验性 INT8-staged `MAGI2_MOE_V32=1`（`mode=0/1`，显存 `-96 MiB`）与独立 `_unpack_stream` 的 `--moe-async-unpack`（`MAGI2_MOE_ASYNC_UNPACK=1`，`[39b]` 16/16 轮位级一致）保持按需开启（默认 `0`），因为 `sim64_bf16` 严格优于 INT8 staging（XU 管线量化停顿），且默认 `async_unpack=0` 保留 720p 显存余量。
- **Track E1 — 零额外显存尾分片 `linear_proj` 与 `merge_linear`（`MAGI2_SPLIT_OUT=1` 默认开启；可用 `--no-split-out` 关闭）**：
  - 加载期在对齐 Hadamard-256 块上重排输入列 `K=8192 → (6144, 2048)`（12+4 个注意力头 / 3+1 个 MoE 头），通过 `k_sm80_h2s_perm_sigmoid_gate_chunk_strided` 实现（`[36b]` 4/4 分块位级一致，`[37]` `cos=0.999995`），当 Chunk/Head 2 H2S 落地时立即启动 6144 列 W4A8 投影，100% 重叠最后 Chunk/Head 3 的 H2S DMA！
  - 单独启用即把 `a2a_wait` 从 **`582.0 → 465.7 ms`**（`v3.1` 上 `-58.6 ms/步`），与 `sim64_bf16` 组合后 **`582.0 → 407.7 ms`**（总计 **`-213.3 ms/步`**！），**0.00 GiB 额外显存**，且顺序 `_fwd_split_k` 在 `x_3` 之前释放 `x_012`。
  - 跨岛 `INT8 grp128` A2A（`--a2a-i8 h2s|all`，可选值 `0|off|h2s|all`，默认 `off`）与 `FP8 E4M3 h2s`（`--a2a-fp8`，默认关闭）严格保持按需开启：经实机验证，重尾 DiT 离群值会把 `INT8 grp128` 压到 `0.995` 门禁以下（`0.9936`），而 `FP8 h2s` 在 `Split-Out` + `sim64_bf16` 隐藏 H2S DMA 后仅省 `-16 ms/步`，却破坏 44.1 kHz 细粒度音频波形相位（`lag0_cos 0.9255 → 0.1580`），因此 Tier-1 与 Tier-2 均保留精确 BF16 A2A 默认开启！
- **Track E3 — 零磁盘 `/dev/shm` `M2ST` BF16 空间分条 Stage 4 VAE + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`（默认开启；磁盘回退 `MAGI2_STRIP_SHM=0`）**：
  - 消除磁盘 `.pt` 序列化与重复 `tobytes()` CPU 拷贝：4 个 rank 通过零拷贝 `.tofile()` 直接向 `/dev/shm` 写入 `bfloat16` 空间分条，带 `M2ST` 28 字节头校验、动态剩余空间门控（`1.25× + 256 MiB`）与防泄漏 `finally` 清理（所有运行均验证 `SHM_CLEAN`）。
  - 将 Rank-0 GPU `AudioVAE` 解码（独立 `set_device` + `torch.no_grad()`）与 CPU 分条融合并发重叠，并将 RGB24 帧直接流式喂入 `ffmpeg -preset veryfast`（`MAGI2_FFMPEG_PRESET`），以原子 `.tmp.mp4 → os.replace()` 落盘。
  - Stage 4 总解码 + 封装耗时降低 **`-30% 至 -34%`**（540p）与 **`~3.8–4.0×`**（720p，相对单卡基线）：**720p**（`valid=63,319 >= 40,000`）**自动启用 4 卡 `/dev/shm` `M2ST` BF16 空间分条解码** + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`（**`11.0–11.3 s → 8.0–8.4 s`**，相对单卡 `~32 s` 约 `3.8–4.0×`，零横向接缝）；**540p**（`valid=32,344 < 40,000`）默认走单片段 **Rank-0 BF16 TurboVAED + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`**（**`~8.5–9.0 s → 5.6–6.3 s`**，**`-30% 至 -34%`**），并可通过 `--parallel-single-decode` 启用 4 卡分条模式。
- **Track E4 — 可选 `--sage-step-schedule` 与 540p `--cache-mode Taylor` 实测**：
  - `--sage-step-schedule`（需搭配 `--sage-sparse`，按需开启）在 Step 4 之后温和调整 `top_p`/`local_radius`，将 720p Tier-2 去噪进一步从 **`116.9 s → 114.3 s`**（全算 `8.18–8.33 s/步` / `0.85 s` HIT ×4，**`2.93×`** vs 基线，`SSIM 0.9275 / AudioCos 0.9906`）。
  - 540p Tier-2 + `--cache-mode Taylor`（3 次 HIT @ `0.31 s`）达到 **去噪 `53.0 s` + 解码 `5.6 s` = 端到端总墙钟 `86.6 s`（`2.67×` vs 基线）**。
  - 720p `empty_cache()` 归并整理将 720p Tier-2 `Taylor` 的非致命 `expandable_segments` 重试从 `~41`（`v0.4.0`）降至 **`18`**（`peak_vram = 76.62 GiB`）。

### v0.4.0 基石：冠军 3-Stage INT8 MoE v3.1、成对 BN=128 Sage-2 v4.1 与零额外显存 Split-QKV

- **3-TU 零溢出 SM80 C++ 引擎（`81/81` 编译内核 · `67` 个 C ABI 导出 · `35/35` Tier-1 自检全过 · `0 B` 栈/溢出/lmem）**：
  - 全部 v0.4 新增内核均在 `nvcc 12.4` `sm_80` 下通过 `build_sm80_ext.sh` 的硬零溢出/零 lmem 门禁。
- **Track D1-v3.1 — 冠军 3-Stage Per-Token INT8 MoE（`MAGI2_MOE_V31=1` 默认开启；可用 `--no-moe-v31` 关闭）**：
  - `k_sm80_moe_gate_up_swiglu_i8_v31<kIndirect>`（`BM=128×BN=128×BK=64`，3-stage `cp_wait<1>()`，`80 KiB` SMEM，`2 CTA/SM`，`128` 寄存器，`0 B` 溢出）通过 `__ldg(Tok_idx)` 融合内联间接 token gather + SMEM 内 `sGate` 覆写 + 100% 合并的 256 字节 `uint4` 写回，消除 `moe_gather`（`-37.5 ms/步`）以及中间 `_moe_x_i8_scratch`/`_moe_x_sc_scratch` 缓冲。
  - `k_sm80_moe_down_scatter_i8_64x256_pertok<kScatter>`（`BM=64×BN=256×BK=64`，3-stage `cp_wait<1>()`，`60 KiB` SMEM，`2 CTA/SM`，`128` 寄存器，`0 B` 溢出）加入 SMEM 中转的 warp-per-row 128 字节合并 FP32 `atomicAdd` scatter 尾声，消除独立 `moe_scatter` + `Out_bf16` HBM 往返 + BF16 截断舍入 → **`moe_dn_i8 283.3 + moe_scatter 111.4 = 394.7 ms → 290.6–292.1 ms`（`-103 ms/步`）**，36 层 `moe_mlp` 总计 **`2,121.8 → 1,983.6–1,989.6 ms`（`-132 至 -138 ms/步`）**，节省约 `104 MiB` 临时显存（`epb=32`），并且因消除 BF16 `W_down` 截断使 **端到端 Tier-1 SSIM 提升 `+0.0103`（540p）与 `+0.0144`（720p）**。
  - Tier-1 `[35b]` 540p 单批微基准：`v0.2 1.04 ms → v3.1 0.95–0.98 ms`（`207.7–213.2 TOPS`）；`[35a]` 非恒等 `e_ids` 位级一致 BF16 + scatter `cos_f32=1.000000 / cos_v02=0.999999`。
  - 实验性 `MAGI2_MOE_V3=1`（`BM=64` 2-stage + `grp256` + `MAGI2_MOE_V3_GPU_PLAN=1`，`epb=16`）保留为按需开启（默认关闭），因冠军 3-stage per-token `v3.1` 在 SM80 上严格胜出（详见 [docs/PITFALLS.md](docs/PITFALLS.md)）。
- **Track D2 — SageAttention-2 v4.1 单遍 KV 统计与成对块 `BN=128` 稀疏（默认开启）**：
  - 单遍 `(K_sum, V_sum, V_min, V_max) → (K_mean, V_mean, V_scale)`，利用精确恒等式 `max|v-μ| = max(v_max-μ, μ-v_min)` 将统计启动次数 `4 → 2`（`V` 读取 `-33%`）并加入双缓冲 `b_cur/b_nxt` PV MMA 循环。
  - 模板化 2-CTA `BM=64×BN=128` 成对块稀疏核（`255` 寄存器、`0 B` 溢出；每次调用可用 `MAGI2_SAGE_SPARSE_BN64=1` 回退）与 `BN=64` 对齐（`[33b] cos=1.000000`），在 `[33c]` 16K 4 头分块微基准达到 **`6.62×`**（`2.35 → 0.35 ms`），将 540p Tier-2 `sage_v4` 从 **`1,093.5 → 1,027.2 ms`（`-66.3 ms/步`）**，并将 720p Tier-2 单步延迟从 **`9.48 → 8.96 s/步`（`-0.52 s/步`）**。
- **Track D3 — 零额外显存 Split-QKV 投影与 `qkv_rest` 后调度 `linear_g`（`MAGI2_SPLIT_PROJ=qkv` 默认开启；可用 `--no-split-proj` 关闭）**：
  - 将 `attention.linear_qkv` 拆为 Chunk 0（Q0..3+K0+V0）+ Rest，使 Chunk 0 DMA 无需等待剩余头即可立即入队，同时保持 `mlp.split_linear` 融合，避免 `_aux_stream` 共享 FFN 与 `moe_route` 竞争。
  - 将 `linear_g` 在 `_aux_stream` 上排在 `qkv_rest` + Chunk 0/1 DMA 入队之后（`attn_linear_g: 37.2 → 7.5 ms`），并按层 `pop` `non_moe_qbuf` + 加载后 `empty_cache()` 修复 `+2.15 GiB` 加载期泄漏（`rank0 allocated: 72.05 → 72.06 GiB`，净增 `+0.01 GiB`）。

### v0.3.0 基石：2-CTA Sage-2 v4、4-Chunk 注意力流水、原生块稀疏、Taylor INT8 显存缓存、4 卡分条解码与驻留守护模式

- **3-TU 零溢出 SM80 C++ 引擎（v0.3.0 为 `70/70` 编译内核 · `0 B` 栈/溢出/lmem）**。
- **Track C1 — 高占空比 2-CTA `u8×s8` SageAttention-2 v4 + 零拷贝 Packed-QKV + 4-Chunk 注意力流水（默认开启，540p `-460 ms/步`，720p `-1.19 s/步`）**：
  - `k_sm80_sage2_flash_attn_bn128_2cta_d128`（`BM=64×BN=128`、128 线程、`2 CTA/SM`、`64 KiB` SMEM、`255` 寄存器、`0 B` 溢出）将 `Q` 永久驻留寄存器，用 IEEE-754 魔数 `+12582912.0f`（16-wide FP32 `FADD`）替代 64 条堵塞 4-wide XU/SFU 管线的 `cvt.rni.u32.f32`（`F2I`），并软件流水重叠 `EX2` / `PV mma_u8s8` / `I2F` → 实测 **720p 级（`60K tok`）达 `234.4 TOPS`（`62.9 ms`，`1.33×`）、540p 达 `228.6 TOPS`（`18.74 ms`，较 v0.2 提速 `1.17×`）**。
  - 将注意力拆分为 **4 块**（每块 `4 Q` 头）配合 KV-first 复用布局，将暴露通信等待 `a2a_wait` 从 `740 → 576 ms/步`（再省 `-164 ms/步`）。
- **Track C3 — 零拷贝 C++ W4A16 稠密线性层（默认开启）与可选仅 H2S FP8 A2A（`--a2a-fp8`）**：
  - `magi2_w4a16_linear_bf16` 使用独立 cuBLAS 工作区句柄单次解包（位级精确 `max_diff=0.000000, cos=1.000000`）。
  - `MAGI2_A2A_FP8=h2s` 仅对跨岛 H2S 线性输出启用 FP8 E4M3 grp128 压缩（S2H 保持精确 BF16，40 层 `v_video cos = 0.9989`；默认关闭）。
- **Track C4a — 原生块稀疏 Sage-2 v4（`--sage-sparse`，可选 Tier-2）**：
  - GPU 块均值池化 + top-p 累积质量掩码（`--sage-top-p 0.92`、`--sage-local-radius 16`、音文尾部强制全保护）驱动 3-CTA `BN=64` 稀疏核（`168` 寄存器、`0 B` 溢出，16K `[24c]` 微基准 **`6.25×`**：`4.42 → 0.71 ms`）。固定保持 Layer 0–1 稠密以兼顾全局构图/音画对齐与 First-Block Cache `h2` 稳定性 → **540p `4,076.4 ms/步`**、**720p `9.5 s/步`**。
- **Track C4b — INT8 显存首块缓存 + 二阶 TaylorSeer 残差预测（`--cache-mode Taylor` / `TaylorTurbo`）**：
  - 缓存显存占用减半（720p 仅 `371 MiB/份`），单遍 GPU `k_sm80_cache_rel_l1_i8`（`<1 ms`）+ 融合二阶牛顿前向差分 `k_sm80_cache_taylor_add_i8_inplace`（`cos = 0.999999`）。保留 `h2 + r0` 在显存（`743 MiB`），旧历史 `r1/r2` 驻留 pinned CPU 内存 → **720p 实测 4 次 TaylorSeer HIT（`0.87–0.89 s/步`）**，`peak_vram 76.68 GiB`，完整端到端墙钟 `169.3 s`。
- **Track C4c — 4 卡空间分条并行 Stage 4 VAE 解码与 `--serve-queue` 驻留守护模式**：
  - 单片段 720p（`>= 40K` tokens 自动触发，540p 可加 `--parallel-single-decode`）按横向重叠条带分配至 4 卡并行解码并按单位分解线性羽化拼接（v0.3 为 `8.3–8.9 s`，零横向接缝）。
  - `--serve-queue <dir>` 常驻 `30/36` 层 MoE 权重（`61.82 GiB/卡`，连续双任务 `peak_vram = 66.91 GiB` 零显存泄漏，热文本编码 `3.9 s`），收到 `STOP` 或 `SIGTERM` 干净释放至 `0 MiB`。

### v0.2.0 与 v0.1.0 核心基石（v0.5.0 完整保留）

- **Track B1 — 2-CTA/SM W4A8 INT8 MoE（`W_down` 实测 `334 TOPS`，默认开启）**：
  - SM80 PTX `m16n8k32` `BM=128×BN=128` 3-stage 融合 Gate/Up+SwiGLU7 + `BM=64×BN=256` 2-CTA/SM `W_down`（`126` 寄存器、`0 B` 溢出、微基准 `0.244 ms / 334 TOPS`）+ `uint4` W4A8→INT8 解包（`1,466 GB/s`）。
- **双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA `all_to_all`（较 NCCL `1.41–1.43×`，位级一致）**、**零 SMEM Kronecker `H4⁴` FWHT-256（`1,642 GB/s`）**、**精确 3-Part BF16-TC MoE 路由（`E=256`，`4.62×`）**、**单遍 `cp.async` mHC `pre`（`5.77×`）**、**100% 隐藏 `shared+modality` FFN** 与 **提示词增强器（`pe_client.py`）**。

---

## 实测基准（4× NVIDIA CMP 170HX 80GB @ `270 W`）

<p align="center">
  <img src="assets/benchmarks-zh.svg" alt="MAGI-2 W4A8 在 4× CMP 170HX 上的多代优化实测对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与方法论**：双路 Intel Xeon E5-2687W v4（48 线程，512 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SMs，`79.30 GiB` 可用 HBM2e 实测带宽 `1,949 GB/s`，`270 W` 功耗墙，双 NV12 岛 `{0,1}` 挂 NUMA 0、`{2,3}` 挂 NUMA 1，`4× PCIe Gen3 x16`）。强制 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，PyTorch `2.14.0+cu126`，`nvcc 12.4`，`36/36` 层 MoE 全部常驻显存。以下均为同提示词、`seed=42` 的四卡端到端实机实测值。

### 0. v0.5.0 同机四卡 ABBA 实测矩阵（`540p`，`valid=32,344`，`epb=32`）

| 配置 | Step 2 单步耗时 | 相对 `8A`（v0.4 参考） | `attn_total` | `sage_v4` | `moe_mlp` | `moe_gu` | `a2a_wait` | `peak_vram` | 40 层全网对齐（`v_vid` / `v_aud` cos） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `8A` v0.4.0 Tier-1 参考基线（`V31=1, SPLIT_OUT=0, SIM64=0`） | `4,328.1 ms` | `1.000×` | `2,172.3 ms` | `1,629.8 ms` | `1,992.6 ms` | `949.5 ms` | `582.0 ms` | `74.75 GiB` | 参考基线 |
| `8D` + `Split-Out`（`v3.1`，`SIM64=0`，BF16 A2A） | `4,269.5 ms` | `1.014×`（`-58.6 ms`） | `2,142.1 ms` | `1,652.7 ms` | `1,964.3 ms` | `947.7 ms` | `465.7 ms` | `74.75 GiB` | `0.9986 / 0.9997` |
| `8C_v05_t1` **`v0.5.0` Tier-1 默认**（`sim64_bf16` stride-72 + `Split-Out`，BF16 A2A）⭐ | **`4,114.8 ms`** | **`1.052×`**（`-213.3 ms`） | **`2,135.6 ms`** | `1,674.8 ms` | **`1,815.8 ms`** | **`817.1 ms`** | **`407.7 ms`** | **`74.75 GiB`** | **`0.9989 / 0.9997`** |
| `8G0` v0.4.0 Tier-2 稀疏 `0.92` 参考（`SPLIT_OUT=0, SIM64=0`） | `3,894.7 ms` | `1.111×`（`-433.4 ms`） | `1,720.6 ms` | `1,032.4 ms` | `2,010.7 ms` | `944.3 ms` | `736.7 ms` | `74.75 GiB` | `0.9879 / 0.9969` |
| `8G1_sim64` **`v0.5.0` Tier-2**（`--sage-sparse --sage-top-p 0.92`，`sim64_bf16` + `Split-Out`，BF16 A2A）⚡ | **`3,658.8 ms`** | **`1.183×`**（`-669.3 ms`；相对 `8G0` `-235.9 ms`） | **`1,681.5 ms`** | `1,050.1 ms` | **`1,813.9 ms`** | **`804.6 ms`** | **`593.6 ms`** | **`74.75 GiB`** | **`0.9926 / 0.9962`** |
| `8B0` / `8B1` 可选 `MoE v3.2` INT8 staging（`mode=0` / `mode=1`） | `4,426.9` / `4,411.9 ms` | `0.978×` / `0.981×`（显存 `-96 MiB`） | — | — | — | `1,086.6` / `1,047.0 ms` | — | `74.66 GiB` | 按需开启（显存 `-96 MiB`） |
| `8E` 可选 `INT8 grp128 h2s` + `Split-Out` | `4,258.8 ms` | `1.016×` | `2,143.9 ms` | `1,664.6 ms` | `1,950.4 ms` | `960.2 ms` | `428.7 ms` | `74.75 GiB` | `0.9936`（`<0.995`；默认关闭） |

### 1. 端到端音视频生成（16 步去噪，12.5 fps，5 秒立体声，`seed=42`）

| 测试场景 | 基线 (Triton+NCCL) | `v0.1.0` | `v0.2.0` (`4D`) | `v0.3.0`（T1 / T2） | `v0.4.0`（T1 / T2） | **`v0.5.0` Tier-1 默认** | **`v0.5.0` Tier-2（`--sage-sparse --sage-top-p 0.92`）** | **相对基线加速** | 相对 `Flash H8` 音画保真 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **540p T2V**（`896×512`，`Off`） | `141.7 s`（`8.40 s/步`） | `97.6 s`（`5.86 s/步`） | `79.7 s`（`4.80 s/步`） | `73.6 s` / `69.4 s` | `72.6 s` / `66.3 s` | **`69.8 s`**（`4.14–4.25 s/步`，`74.73 GiB`） | **`62.4 s`**（`3.64–3.67 s/步`，`74.74 GiB`）；+`Taylor`：**`53.0 s`**（`3.70–3.71 s/步` / `0.31 s` HIT ×3，`75.48 GiB`，墙钟 **`86.6 s`**） | **`2.03×` / `2.27×` / `2.67×`** | **v0.4**：T1 SSIM `0.9553` · `30.85 dB` · 音频 `0.9928`；T2 SSIM `0.8735` · `26.19 dB` · 音频 `0.9858`<br/>**v0.5.0 T1**：**SSIM `0.9338`** · `29.73 dB` · **AudioCos `0.9446`**（`env 0.9975`）<br/>**v0.5.0 T2**：**AudioCos `0.9255`**（`env 0.9890`；画面锐利，无约束 T2V 存在轻微背景/镜头变焦轨迹偏移 → 逐像素 SSIM `0.7376`） |
| **720p I2V**（`1280×720`，`63.3K tok`） | `335.0 s`（`22.5 s` / `4.35 s` HIT） | `216.1 s`（`14.7 s` / `1.22 s`） | `184.2 s`（`12.48 s` / `1.17 s`） | `183.9 s` / `126.4 s` | `181.0 s` / `120.8 s` | **`179.6 s`**（`Fast, 0 HITs`，`10.81–11.06 s/步`，`76.61 GiB`） | **`116.9 s`**（全算 `8.62–8.89 s` / `0.90 s` HIT ×4，`76.62 GiB`，墙钟 `155.7 s`）；+`--sage-step-schedule`：**`114.3 s`**（全算 `8.18–8.33 s` / `0.85 s` HIT ×4，墙钟 `156.1 s`） | **`1.87×` / `2.87×` / `2.93×`** | **v0.4**：T1 SSIM `0.9612` · `30.91 dB` · 音频 `0.9978`；T2 SSIM `0.9292–0.9293` · `25.72 dB` · 音频 `0.9922–0.9959`<br/>**v0.5.0 T1**：**SSIM `0.9622`**（较 v0.4 `+0.0010`）· `29.83 dB` · **AudioCos `0.9962`**（`env 0.9998`）<br/>**v0.5.0 T2 + `Taylor`**：**SSIM `0.9318`**（较 v0.4 `+0.0026`）· `25.60 dB` · **AudioCos `0.9885`**（`env 0.9991`）<br/>**v0.5.0 T2 + `--sage-step-schedule`**：**SSIM `0.9275`** · `25.58 dB` · **AudioCos `0.9906`**（`env 0.9990`） |
| **Stage 4 VAE + AudioVAE + 流式 MP4 解码（540p / 720p）** | `~32 s`（720p 单卡） | `~32 s` | `~32 s` | `8.9 s` / `8.3 s` | `540p ~8.5–9.0 s` / `720p 11.0–11.3 s`（磁盘 `.pt`） | **540p 单片段 Rank-0 BF16 TurboVAED** + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`：**`5.6–6.3 s`**（`-30% 至 -34%`；加 `--parallel-single-decode` 可启用 4 卡分条） | **720p 自动 4 卡 `/dev/shm` `M2ST` BF16 空间分条解码** + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`：**`8.0–8.4 s`**（相对单卡 `~32 s` 约 `3.8–4.0×`；`valid=63,319 >= 40,000`，零横向接缝，`SHM_CLEAN`） | **`~3.8–4.0×`**（720p）/ **`-30% 至 -34%`**（540p） | 540p `valid=32,344 < 40,000` 默认单片段；720p 自动分条；`/dev/shm` `M2ST` BF16 分条 + 并发 `AudioVAE` + 流式 `ffmpeg veryfast` |

> **显存分配器与保真口径说明**：540p 运行（Tier-1 与 Tier-2）均 **0 条分配器重试告警**。720p 下 Tier-1 `Fast`（`76.61 GiB / 79.30 GiB`）会记录 `46` 次非致命 `expandable_segments` 重试；Tier-2 `Taylor`（`peak_vram = 76.62 GiB`）经 `empty_cache()` 归并整理后，非致命重试从 `v0.4.0` 的 `~41` 次降至 **`18`**（HIT 步为 `0`，功能 100% 正常）。540p Tier-2 + `Taylor`（`3` 次 HIT @ `0.31 s`，`75.48 GiB`）达到去噪 `53.0 s` + 解码 `5.6 s` = 端到端总墙钟 **`86.6 s`**（`2.67×` vs 基线）。**保真诚实口径**：无约束 T2V（`540p`）在 `--sage-sparse --sage-top-p 0.92` 下存在轻微背景/镜头变焦轨迹偏移（逐像素 SSIM `0.7376` vs 基线，`AudioCos 0.9255 / env 0.9890`）；而 I2V 锚定的 720p 保持 SSIM `0.9622`（T1）/ `0.9318`（T2 + `Taylor`）/ `0.9275`（T2 + `--sage-step-schedule`）。`MAGI2_A2A_FP8=h2s` 经实机验证会在 `Split-Out + sim64_bf16` 隐藏 H2S DMA 后仅省 `-16 ms/步`，却使 44.1 kHz 细粒度音频波形相位相关性崩塌（`lag0_cos 0.9255 → 0.1580`），因此生产拒绝启用；Tier-1 与 Tier-2 均保留精确 BF16 A2A 默认开启。

### 2. 独立 4 卡 `DualIslandA2A` vs NCCL `all_to_all_single`（`torch.equal == True`）

| 负载（4 等分总字节） | 单卡跨岛流量 | NCCL `all_to_all_single` | **双岛 DMA（`local_wr`）** | **加速比** | 单卡跨岛带宽 |
|---|---:|---:|---:|---:|---:|
| `Attn K/V` 540p（`15.8 MiB`） | `7.53 MiB` | `1.249 ms` | **`1.052 ms`**（`1 MiB` 块） | **`1.19×`** | `7.51 GB/s` |
| `Attn O / MoE H` 540p（`126.3 MiB`） | `60.25 MiB` | `9.562 ms` | **`6.786 ms`**（`2 MiB` 块） | **`1.41×`** | `9.31 GB/s` |
| **融合 `QKV` 540p（`157.9 MiB`）** | `75.31 MiB` | `12.060 ms`（3 次） | **`8.443 ms`**（1 次） | **`1.43×`** | `9.35 GB/s` |
| `Attn O / MoE H` 720p（`247.3 MiB`） | `117.94 MiB` | `18.543 ms` | **`12.982 ms`**（`2 MiB` 块） | **`1.43×`** | **`9.53 GB/s`** |

---

## 架构概览

<p align="center">
  <img src="assets/architecture.svg" alt="4× CMP 170HX 双岛 NV12 + 4 槽全双工 DMA 通信与重叠架构" width="100%"/>
</p>

- **物理屋顶盘点**：在 `4.11 s/步`（540p v0.5 Tier-1 默认）/ `3.66 s/步`（540p v0.5 Tier-2）与 `10.81–11.06 s/步`（720p v0.5 Tier-1）/ `8.62–8.89 s/步`（720p v0.5 Tier-2 + `0.90 s` HIT）/ `8.18–8.33 s/步`（Tier-2 + `--sage-step-schedule`）下，全部核心算子贴近 CMP 170HX `270 W` 物理天花板：2-CTA Sage-2 v4（720p **`234.4 TOPS`**、540p **`228.6 TOPS`**）、成对块 `BN=128` Sage-2 v4.1（16K `[33c]` **`6.62×`**）、单遍 `sim64_bf16` MoE Gate/Up（`48 KiB` SMEM、步长 72 无 bank 冲突 `sOut`、2D `G=8` L2-swizzle）、2-CTA INT8 `W_down`（微基准 **`334 TOPS`**）、`W4A8→INT8` 解包（**`1,466 GB/s`** HBM2e）、`FWHT-256→INT8`（**`1,338 GB/s`**）与 4-Chunk 异步双岛 A2A 配合尾分片 `Split-Out` 重叠（约 **`60%`** 隐藏）。`sim64_bf16` + `Split-Out` 将 540p Step 2 单步压至 `4,114.8 ms`（`-213.3 ms/步`）；叠加 Tier-2 块稀疏 + INT8 TaylorSeer + 零磁盘 `M2ST` Stage 4 后突破稠密屋顶，达到 540p **`3.66 s/步`** 与 720p 去噪 **`116.9 s`** + 解码 **`8.0–8.4 s`**。

---

## 快速上手

### 1. 前置条件与目录布局
```bash
# 预期目录布局（可通过 MAGI2_ROOT / MAGI2_MODELS_DIR 环境变量配置）：
#   $MAGI2_ROOT/
#     ├── MAGI-2/              # https://github.com/SandAI-org/MAGI-2
#     ├── MAGI-2-ComfyUI/      # ComfyUI MAGI-2 W4A8 后端（需安装 comfy-kitchen）
#     ├── magi2_4gpu/          # 本仓库的 magi2_4gpu/ 目录
#     └── venv/                # Python 3.12 + PyTorch (CUDA 12.x) + triton + comfy-kitchen + ffmpeg
```

### 2. 编译零溢出 SM80 CUDA C++ 动态库（3 TU / 94 内核 / 73 C ABI）
```bash
cd magi2_4gpu
bash build_sm80_ext.sh
# 任一内核出现 >0 字节栈帧、溢出或 lmem 即自动失败！
```

### 3. 单卡 Tier-1 算子精度与速度自检（39/39 项）
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. 4 卡音视频生成
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# 4 卡 v0.5.0 Tier-1 默认全栈（单遍 sim64_bf16 + 尾分片 Split-Out + 冠军 3-Stage MoE v3.1）：
#    540p T2V（69.8s 去噪，4.14-4.25 s/步，SSIM 0.9338 / 29.73 dB / 音频 0.9446，74.73 GiB）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# 4 卡 v0.5.0 Tier-2 极速档（sim64_bf16 + Split-Out + 成对 BN=128 块稀疏 Sage-2 v4.1 + TaylorSeer）：
#    720p I2V（116.9s 去噪 + 8.0-8.4s 4 卡 /dev/shm M2ST 分条 VAE 解码，较基线 2.87×，
#              SSIM 0.9318 / 25.60 dB / AudioCos 0.9885；加 --sage-step-schedule 可达 114.3s / 2.93×）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --cache-mode Taylor \
  --output ./outputs/out_720p_i2v.mp4

# 540p Tier-2 + TaylorSeer（去噪 53.0s，3.70-3.71 s/步 / 0.31s HIT ×3，总墙钟 86.6s，较基线 2.67×）：
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --cache-mode Taylor \
  --output ./outputs/out_540p_taylor.mp4

# 驻留守护进程队列模式（免去每次约 20s 模型加载；投递 JSON 到 pending/，touch STOP 干净退出归零）：
bash magi2_4gpu/run_4gpu.sh \
  --no-enhance --resolution 540p --serve-queue ./queue_dir --output ./queue_dir/out

# 主要 v0.5.0 参数：
#   --no-moe-gu-sim64                   关闭单遍 sim64_bf16 Gate/Up（MAGI2_MOE_GU_SIM64=1 默认开启）
#   --no-split-out                      关闭尾分片 linear_proj/merge_linear（MAGI2_SPLIT_OUT=1 默认开启）
#   --sage-step-schedule                开启 Step 4 后自适应 top_p/local_radius（需 --sage-sparse，按需开启）
#   --moe-v32                           开启实验性 INT8-staged MoE v3.2（mode=0/1，显存 -96 MiB；默认关闭）
#   --moe-async-unpack                  开启独立 _unpack_stream 异步 W_down 解包（默认关闭）
#   --a2a-i8 h2s|all                    开启跨岛 INT8 grp128 A2A（可选值：0|off|h2s|all，默认：off；0.9936 < 0.995 门禁）
#   --no-moe-v31                        关闭冠军 3-stage per-token INT8 MoE v3.1（默认开启）
#   --no-split-proj                     关闭 Split-QKV 投影（MAGI2_SPLIT_PROJ=qkv，默认开启）
#   --sage-sparse                       开启成对 BN=128 块稀疏 Sage-2 v4.1（Tier-2；自动保持 Layer 0-1 稠密）
#   --sage-top-p 0.92                   块稀疏累积概率质量阈值（默认 0.92）
#   --sage-local-radius 16              局部强制保留块半径（默认 16）
#   --cache-mode Taylor|TaylorTurbo     INT8 显存首块缓存 + 二阶 TaylorSeer 残差外推
#   --parallel-single-decode            强制单片段 4 卡空间分条解码（>=40K tok / 720p 自动开启）
#   --a2a-fp8                           开启仅 H2S 跨岛 FP8 E4M3 压缩传输（默认关闭）
#   --attention-backend "Flash H8"      回退精确 BF16 FlashAttention
#   --serve-queue <dir>                 常驻 DiT 守护进程，监听 pending/*.json
#
# 主要 v0.5.0 环境变量：
#   MAGI2_MOE_GU_SIM64=1                单遍 sim64_bf16 MoE Gate/Up（默认）
#   MAGI2_SPLIT_OUT=1                   尾分片 linear_proj/merge_linear（默认）
#   MAGI2_STRIP_SHM=1                   零磁盘 /dev/shm M2ST BF16 Stage 4 分条（默认；0 回退磁盘 M2ST .bin）
#   MAGI2_FFMPEG_PRESET=veryfast        流式 ffmpeg 预设（默认）
#   MAGI2_MOE_V32=0                     实验性 INT8-staged MoE v3.2（按需设为 1）
#   MAGI2_A2A_I8=off                    跨岛 INT8 grp128 A2A（模式：off|h2s|all；按需开启；默认 off）
#   MAGI2_MOE_ASYNC_UNPACK=0            独立 _unpack_stream 异步 W_down 解包（按需设为 1）
#   MAGI2_SAGE_STEP_SCHEDULE=0          Step 4 后自适应 sage top_p/local_radius（按需设为 1）
#   MAGI2_MOE_V31=1                     冠军 3-stage per-token INT8 MoE（默认）
#   MAGI2_SPLIT_PROJ=qkv                仅拆分 QKV（默认）；亦支持 all 或 0
#   MAGI2_SAGE_SPARSE_BN64=0            成对 BN=128 稀疏核（默认）；1 强制回退旧 BN=64
```

### 5. 同机同启动 ABBA 剖析与精度门禁
```bash
# 基线 8A（v0.4.0 参考：Split-Out 关、sim64_bf16 关）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SPLIT_OUT=0 MAGI2_MOE_GU_SIM64=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --save-out ./v05_parity_ref.pt

# v0.5.0 Tier-1 默认（严格精度门禁）
CUDA_DEVICE_ORDER=PCI_BUS_ID \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --compare-out ./v05_parity_ref.pt --min-cosine 0.995

# v0.5.0 Tier-2（sim64_bf16 + Split-Out，成对 BN=128 块稀疏，top_p=0.92）
CUDA_DEVICE_ORDER=PCI_BUS_ID \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --sage-sparse --sage-top-p 0.92 \
  --compare-out ./v05_parity_ref.pt --min-cosine 0.985
```

---

## 踩坑记录与证伪实验

详细踩坑记录与证伪实验清单请参阅 [docs/PITFALLS.md](docs/PITFALLS.md)，包括：
- 为何异构 SM 的 170HX 卡（`122/128/128/124`）必须设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。
- 为何 GA100 的 4-wide XU/SFU 管线将 v0.2 Sage-2 堵在 `176 TOPS`，而 IEEE-754 魔数 `+12582912.0f`（`FADD`）解锁 **`234.4 TOPS`**。
- 为何实验性 `MoE v3`（`BM=64` 2-stage + `grp256` + 盲调度 `GPU_PLAN=1` + `epb=16`）落败（`2,418 ms` vs `2,122 ms`），而冠军 3-stage per-token `MoE v3.1` 既赢速度（`-138 ms/步`）又因消除 BF16 `W_down` 截断提升 SSIM。
- 为何 `MAGI2_SPLIT_PROJ=qkv` 优于 `all`（避免 `aux_s` 与 `moe_route` 争抢 SM），以及按层 `pop()` `non_moe_qbuf` + 加载后 `empty_cache()` 如何修复 `+2.15 GiB` 加载期泄漏。
- 为何高斯微基准会在重尾 DiT 激活上反转（`INT8 grp128` `0.9936` vs `FP8` `0.9989`），以及为何 `MAGI2_A2A_FP8=h2s` 仅省 `-16 ms/步` 却让 44.1 kHz 音频波形相位崩塌（`lag0_cos 0.9255 → 0.1580`）而被拒绝。
- 为何 GA100 XU 管线量化停顿使 INT8-staged `MoE v3.2` 落败（`4,412–4,427 ms`），而单遍 `sim64_bf16` + 2D `G=8` swizzle + 步长 72 `sOut` 消除 bank 冲突使 `moe_gu` 降低 `-132.4 ms/步`（仅步长 72 就值 `-43.7 ms/步`）。
- 为何零拷贝 `/dev/shm` `M2ST` 分条 IPC 需要动态剩余空间门控、后台 `AudioVAE` 线程独立 `set_device` + `torch.no_grad()` 与防泄漏 `finally` 清理。
- 为何 `MAGI2_MOE_ASYNC_UNPACK=1` 必须使用独立 `_unpack_stream`（绝不与层间 H2D 预取共用 `_copy_stream`），以及为何 `--sage-sparse` 下必须保持 Layer 0–1 稠密才能解锁 TaylorSeer First-Block Cache 命中。

---

## 开源协议与致谢

本项目采用 [Apache License 2.0](LICENSE) 开源，完整上游归属说明见 [NOTICE](NOTICE)。特别鸣谢 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)、`MAGI-2-ComfyUI` / `comfy-kitchen` 以及同系列 4× CMP 170HX 引擎项目 [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) 与 [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx)。
