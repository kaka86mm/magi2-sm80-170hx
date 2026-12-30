<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 零溢出 SM80 C++ EP=4/SP=4（4× CMP 170HX 80GB）" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-51%2F51%20%7C%2047%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向四卡 <b>NVIDIA CMP 170HX 80GB</b>（<code>270 W</code> 功耗墙、双岛 <code>Dual-NV12</code>）的 <b>MAGI-2</b>（<code>482B / 27B 激活音视频 DiT · W4A8 · 36/36 MoE 全常驻显存</code>）全显存 <b>Ulysses SP=4 + MoE EP=4</b> 推理引擎、<b>3 编译单元零溢出 <code>sm_80</code> C++ 引擎</b>（<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>，<b>51/51 内核 · 47 个 C ABI 导出</b>，<code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code> 硬门禁）与 <b>异步双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA <code>all_to_all</code></b> 通信后端。<br/>
  <b>v0.2.0（默认 4D 全栈：Track A 异步双岛流水 + Track B1 INT8 MoE + Track B2 <code>u8×s8</code> Sage-2 含前 2 步 Flash 预热）</b>将 <b>540p 16 步去噪从 <code>141.7 s</code> → <code>97.6 s</code>（v0.1）→ <code>79.7 s</code>（<b>较基线 <code>1.78×</code></b>，<code>4.80 s/步</code>，<code>74.77 GiB</code>，<code>SSIM 0.9740 / PSNR 36.40 dB / 音频 cos 0.9995</code>）</b>，<b>720p I2V（<code>cache=Fast</code>）从 <code>335.0 s</code> → <code>216.1 s</code>（v0.1）→ <code>184.2 s</code>（<b>较基线 <code>1.82×</code></b>，全算 <code>12.5 s</code> / HIT <code>1.17 s</code>，<code>75.89 GiB</code>，<code>SSIM 0.9580 / PSNR 30.89 dB / 音频 cos 0.9957</code>）</b>。
</p>

---

## 核心技术亮点

### v0.2.0：默认 4D 全栈（Track A + B1 + B2）与 3-TU 零溢出 SM80 引擎

- **3-TU 零溢出 SM80 C++ 引擎（`51/51` `__global__` 内核 · `47` 个 C ABI 导出 · `0 bytes stack / 0 bytes spill / 0 bytes lmem`）**：
  - `magi2_sm80_ext.cu`（Track A 异步双岛 A2A + 融合归一化/mHC/路由/计数排序）、`magi2_moe_int8.cu`（Track B1 INT8 MoE）、`magi2_sage_attn.cu`（Track B2 `u8×s8` SageAttention-2）并行编译并原子链接为 `libmagi2_sm80.so`；`build_sm80_ext.sh` 遇任何非零栈/溢出/lmem 自动失败。
- **Track A — 2-Chunk Attention + 4-Head MoE 异步双岛 A2A 流水（无损，`1.087×` 单步）**：
  - 将注意力拆为 2 块（`8 Q + 1 KV` 保住 GQA 8:1 L2 复用）、MoE 拆为 4 头，通过 `dual_island_all_to_all_async` / `dual_island_all_to_all_wait` 掩盖约 50% 跨卡通信，配合零同步运行时（64 槽事件围栏 tile/`e_ids` 环形缓冲、零分配共享 `_a2a_pool`、异步 `counts_pin` 重叠）。
  - **显存首块缓存（VRAM First-Block Cache）**：4 卡 `MIN` 共识决定放置位置，540p 常驻显存将 `cache=Fast` 未命中额外开销降 **20.6×**（`+1.03 s/步 → +0.05 s/步`），720p 自动稳妥回落 pinned CPU 内存（峰值显存 `75.89 GiB`，比 v0.1 低 `0.27 GiB`）。
- **Track B1 — 融合 W4A8 INT8 MoE（默认开启；`--no-moe-int8` 可关闭）**：
  - 基于 SM80 PTX `m16n8k32`（`BM=128×BN=128` 3-stage 1-sync 融合 Gate/Up+SwiGLU7、`BM=64×BN=256` Down 减半 `H_i8` HBM 访存达 **258 TOPS**、`uint4` 16 元素组向量化 W4A8→INT8 解包达 **1,466 GB/s**），逐 token INT8 激活 + 逐通道权重缩放（Tier-1 较 cuBLAS BF16 快 **`1.33×`**）。
- **Track B2 — SM80 `u8×s8` SageAttention-2（`Sage H8`，默认开启且 `--sage-dense-steps 2`；`--attention-backend "Flash H8"` 切 `4C`）**：
  - 全 INT8 `QK^T` + SM80 原生无符号×有符号 `mma.sync.m16n8k32.s32.u8.s8.s32`（`P ∈ [0,255]`、`V ∈ [-127,127]`），精确 sink + `K_mean` + `V_mean` 补偿、尾部精确 padding 掩码及 64-CTA 并行统计（`0.09 ms`）。
  - 720p 下速度追平并微幅反超 `Flash H8`（`184.2 s` vs `184.5 s`），40 层全网对齐达 **`v_video cos=0.99954 / v_audio cos=0.99972`**，540p 16 步端到端达 **`SSIM 0.9740 / PSNR 36.40 dB / 音频 cos 0.9995`**。
- **Stage 4 多片段并行解码**：`--samples` 校验输出路径去重，并在 NCCL 进程组销毁后将 TurboVAED + EAR_VAE 解码分发至 4 卡并行，避免长短不一解码期间的 NCCL watchdog barrier。

### v0.1 基础能力

- **双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA `all_to_all`（较 NCCL 提速 `1.41–1.43×`，位级严格一致）**：
  - 动态探测每卡 NV12 对偶（`cudaDeviceCanAccessPeer`）与所属 NUMA 节点（`/sys/bus/pci/devices/<bdf>/numa_node`）。
  - 岛内通信走独立 `s_nvlink` 流 NVLink IPC 直传（`~0.2 ms`），与跨岛 4 槽 `2 MiB` 分块全双工 Copy-Engine DMA（`s_d2h` 本地 NUMA `/dev/shm` 写入 ∥ `s_h2d` 远端 NUMA 读取 + 单 warp `ld.acquire.sys`/`st.release.sys` 栅栏，零 CPU 代理线程）完全并发重叠。
  - 注意力 `Q + K + V` 融合 `v[inv_perm]` 打包为**单次 `all_to_all`**（每步通信次数从 `120 → 40` 次）。
- **零共享内存 Warp-Butterfly Kronecker `H4⁴` SwiGLU7 + FWHT-256（微基准 `3.05×`，端到端 `2.68×`）**：
  - 利用 `H4 = J - 2·anti_diag` 代数结构，将 `256` 维 ConvRot Hadamard 折叠为纯寄存器 + warp shuffle 蝶形运算（仅 `34` 寄存器、`0 B` SMEM、`0 B` 溢出、零 `H256` 矩阵访存），实测吞吐达 **`1,642 GB/s`**（`0.254 ms` vs Triton `0.776 ms`）。
- **4 流降序 LPT 负载均衡 `cuBLAS` BF16-TC MoE GEMM + `epb=32` 零分配路径**：
  - 持久化 4 流 `cublasHandle_t` 池（总工作区仅 `16 MiB`），按专家 token 数降序 LPT 调度 + 纯 GPU `cudaEvent` 扇出/扇入零主机同步，在 122-SM 硅片上实测达 **`174 TFLOPS` (`W_gate_up`) / `198 TFLOPS` (`W_down`)**。
  - 将默认 `experts_per_batch` 调为 `32`（`hot_limit=48,000`），彻底消灭 8× 切片与 288 次 `512 MiB` 动态 `W_down` 分配，同时将 `720p` 峰值显存稳控在 **`76.16 GiB`**。
- **精确 3-Part BF16-TC MoE 路由（`E=256, top_k=8`，微基准 `5.03×`，端到端 `4.62×`）**：
  - 将 FP32 路由权重拆分为 `(W_hi, W_mid, W_lo)` 三段 BF16（覆盖完整 24-bit FP32 尾数）+ 单 warp 寄存器 Top-8 归约（`43` 寄存器、`0` 溢出、Top-8 精确一致率 `99.9991%`），`moe_route` 从 `181.2 ms → 39.2 ms/步`，临时缓冲复用 MoE 空闲 scratch **零额外显存**。
- **单遍 `cp.async` + 2-Part BF16-TC mHC `pre`（端到端 `5.77×`，`0 MiB` 额外显存）**：
  - 借鉴 `dsv41-tp4-nvlink-170hx` 的 `sm80_prefill_mhc.cu`：单遍读取 `[T, 24576]` 并同步计算 `mma.sync.m16n8k16` 与 `sum_sq`（`54` 寄存器、`0` 溢出），原地替换 FP32 权重（`343.3 ms → 59.5 ms/步`）。
- **100% 掩盖 `shared + modality` FFN + 零溢出 Attention / RMSNorm 融合**：
  - 将未分块（`token_chunk=8192`）的 `shared + modality` FFN 提交至 `_aux_stream`，与 `moe_comm` PCIe DMA 并发执行，将 **`137 ms/步`** 计算完全隐藏在通信空窗期内（暴露耗时 `~0 ms`）。
  - 融合多模态 `RMSNorm`（`12.8×`）、`qk_norm + inv_perm + RoPE`（`6.4×`）、直出 HND 解包、`Flash H8` sink 缩放（零 FP32 临时分配）及 `h2s + perm + sigmoid_gate`（`6.2×`）。
- **修复版 GPU 分块首块残差缓存 + 弹性提示词增强器**：
  - 将原版 720p 下触发 `4.8 GiB` 显存尖峰与 `2.7 s/步` CPU 瓶颈的首块缓存，重写为 1024 行分块 GPU 计算 + 持久化 pinned 内存复用（720p 缓存命中步 `4.35 s → 1.22 s`，额外显存仅 `480 MiB`）。
  - 内置 `pe_client.py`，对接官方 MAGI-2 T2V/I2V 提示词模板，支持任意 OpenAI 兼容 / LiteLLM 网关（流式响应 + `json_object` 自动降级）。

---

## 实测基准（4× NVIDIA CMP 170HX 80GB @ `270 W`）

<p align="center">
  <img src="assets/benchmarks-zh.svg" alt="MAGI-2 W4A8 在 4× CMP 170HX 上的优化实测对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与方法论**：双路 Intel Xeon E5-2687W v4（48 线程，512 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SMs，`79.30 GiB` 可用 HBM2e 实测带宽 `1,949 GB/s`，`270 W` 功耗墙，双 NV12 岛 `{0,1}` 挂 NUMA 0、`{2,3}` 挂 NUMA 1，`4× PCIe Gen3 x16`）。强制 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，PyTorch `2.14.0+cu126`，`nvcc 12.4`，`36/36` 层 MoE 全部常驻显存。以下均为同提示词、`seed=42` 的四卡端到端实机实测值。

### 0. v0.2.0 同机四卡 ABBA 实测矩阵（`540p`，`valid=32,344`）

| 配置 | Step 2 单步耗时 | 相对 v0.1 | 峰值显存/卡 | 40 层全网对齐（`v_video` / `v_audio` cos） |
|---|---:|---:|---:|---|
| `4A` v0.1 参考基线（`SM80_CPP=1`，无流水） | `5,865.8 ms` | `1.000×` | `74.99 GiB` | 参考（重跑基底抖动 `0.9998 / 0.9997`） |
| `4B` + Track A 无损流水（`Pipe A2A`） | `5,395.6 ms` | `1.087×`（`-470 ms`） | `75.15 GiB` | `0.999425` / `0.999644` |
| `4C` + Track A + B1（`Flash H8 + INT8 MoE`） | **`4,817.2 ms`** | **`1.218×`**（`-1,049 ms`） | **`74.74 GiB`** | `0.999136` / `0.999625` |
| **`4D` 默认全栈（`u8×s8 Sage H8 + INT8 MoE`）** ⭐ | **`4,884.8 ms`** | **`1.201×`**（`-981 ms`） | **`74.78 GiB`** | **`0.999536` / `0.999719`** |

### 1. 端到端音视频生成（16 步去噪，12.5 fps，5 秒立体声）

| 测试场景 | 优化前（Triton + NCCL） | `v0.1.0`（`Flash H8`） | **`v0.2.0`（`4C` Flash / `4D` 默认）** | **相对基线加速** | 峰值显存/卡 | 相对 v0.1 音画保真 |
|---|---:|---:|---:|---:|---:|---|
| **540p T2V**（`896×512`，`cache=Off`） | `141.7 s`（`8.40 s/步`） | `97.6 s`（`5.86–6.08 s/步`） | **`79.5 s` (`4C`) / `79.7 s` (`4D`)**（`4.74–4.94 s/步`） | **`1.78×`**（`-62.0 s`） | **`74.77 GiB`** | **`4D`: SSIM `0.9740` · PSNR `36.40 dB` · 音频 `0.9995`** |
| **540p T2V**（`cache=Fast`，显存缓存） | `~150 s` | `103.7 s`（未命中 `+1.03 s/步`） | **`81.2 s`**（未命中 `+0.05 s/步`，降 **20.6×**） | **`~1.85×`** | `75.88 GiB` | SSIM `0.9567` · PSNR `31.39 dB` |
| **540p 冷启第 1 步**（JIT/预热） | `23.64 s` | `8.27 s` | **`6.72 s`** (`4C`) / **`6.81 s`** (`4D`) | **`3.52×`** | `74.72 GiB` | 3-TU 预编译 `.so` |
| **720p I2V**（`1280×720`，`63,319 tok`，`cache=Fast`） | `335.0 s`（`22.5 s` / `4.35 s` HIT） | `216.1 s`（`14.7 s` / `1.22 s` HIT） | **`184.5 s` (`4C`) / `184.2 s` (`4D`)**（`12.5 s` / **`1.17 s` HIT**） | **`1.82×`**（`-150.8 s`） | **`75.81–75.89 GiB`** | **`4D`: SSIM `0.9580` · PSNR `30.89 dB` · 音频 `0.9957`** |

### 2. 40 层逐算子实测账本（`540p`，`valid=32,344`，同启动 ABBA；v0.2 = 3 TU / 47 C ABI 导出，0 B 溢出）

| 算子 / 阶段 | 调用次数 | 基线（`SM80_CPP=0`） | **优化后（`SM80_CPP=1`）** | **加速比** | 寄存器 / 溢出 |
|---|---:|---:|---:|---:|---:|
| **单步剖析总计** | 40 层 | `8,372.7 ms` | **`5,951.7 ms`**（无剖析 `5.86 s`） | **`1.41×`** | **17/17 0 B** |
| `attn_flash_h8`（PyTorch FA2） | 40 | `1,692.3 ms` | `1,664.9 ms`（~87% 算力峰值） | `1.02×` | 内置 FA2 |
| `attn_comm` + `moe_comm` | 232 → 152 | `1,734.1 ms` | **`1,407.2 ms`**（Rank 3 实测 `1,226 ms`） | **`1.23×`**\* | `11 r / 0 B` |
| `moe_grouped_mm` | 4,832 → 2,398 | `1,525.0 ms` | **`1,385.9 ms`**（`174/198 TF`） | **`1.10×`** | 4 流 LPT cuBLAS |
| `moe_swiglu_had`（FWHT-256 `H4⁴`） | 2,416 → 1,199 | `745.0 ms` | **`278.4 ms`**（`1,642 GB/s`） | **`2.68×`** | `34 r / 0 B` |
| `moe_unpack`（`uint4` + LUT） | 576 → 2,304 | `415.0 ms` | **`206.1 ms`**（`1,617 GB/s`） | **`2.01×`** | `27 r / 0 B` |
| `moe_glue`（scatter/gather/排序） | — | `767.1 ms` | **`331.1 ms`** | **`2.32×`** | `32 r / 0 B` |
| `mhc_pre`（单遍 2-part MMA） | 80 | `343.3 ms` | **`59.5 ms`** | **`5.77×`** | `54 r / 0 B` |
| `moe_route`（`E=256`，3-part TC） | 36 | `181.2 ms` | **`39.2 ms`**（`99.9991%` 一致） | **`4.62×`** | `43 r / 0 B` |
| `moe_shared_mod`（DMA 并发掩盖） | 36 | `137.4 ms` | **`~0 ms`**（完全隐藏） | **完全隐藏** | `_aux_stream` |
| `attn_norms / rope / gate` | 40 | `~423 ms` | **`~250 ms`** | **`1.69×`** | `26–64 r / 0 B` |

*\*注：独立 4 卡 `DualIslandA2A` 微基准较 NCCL 快 `1.41–1.43×`；整步剖析中 Rank 0（122 SM）的通信事件包含了异构卡（122/124/128 SM）及 Rank 3 音文尾部算力差异带来的约 `150–180 ms` 同步等待。*

### 3. 独立 4 卡 `DualIslandA2A` vs NCCL `all_to_all_single`（`torch.equal == True`）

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

- **物理屋顶盘点**：v0.2 的 `4.82–4.88 s/步`（540p）下，全部核心算子已触及 CMP 170HX 270 W 物理屋顶：`Flash H8`（`214.7 TFLOPS` vs cuBLAS `216.3 TF`）、INT8 `W_down`（`258 TOPS`）、`W4A8→INT8` 解包（`1,466 GB/s` HBM2e）、`FWHT-256→INT8`（`1,338 GB/s`）与异步双岛 A2A（~50% 重叠隐藏）。720p（`63,319` tokens）下 `u8×s8` Sage-2（`184.2 s`）正式反超 `Flash H8`（`184.5 s`）。
- **精度与画质验证**：默认 `4D` 相对 v0.1 的 40 层全网对齐达 **`v_video cos = 0.99954`、`v_audio cos = 0.99972`**；16 步端到端实测 **540p `SSIM 0.9740 / PSNR 36.40 dB / 音频 cos 0.9995`**、**720p I2V `SSIM 0.9580 / PSNR 30.89 dB / 音频 cos 0.9957`**，关键帧目检与基线肉眼一致。

---

## 快速上手

```bash
# 1. 编译零溢出 SM80 CUDA C++ 动态库（自动检测并拒绝任何非零栈/寄存器溢出）
cd magi2_4gpu && bash build_sm80_ext.sh

# 2. 单卡 Tier-1 算子精度与速度自检（20/20 项）
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py

# 3. 4 卡 v0.2.0 默认 4D 全栈（Track A 流水 + INT8 MoE + u8xs8 Sage H8 前2步Flash预热）：
#    540p T2V（~79.7s 去噪，SSIM 0.974 / PSNR 36.4 dB / 音频 cos 0.9995）
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# 4. 4 卡 720p I2V 默认 4D + 首块缓存（~184.2s 去噪，峰值显存 75.89 GiB）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Fast --output ./outputs/out_720p_i2v.mp4

# 可选回退/调优参数：
#   --attention-backend "Flash H8"      切换精确 BF16 FlashAttention（4C 模式，540p ~79.5s / 720p ~184.5s）
#   --sage-dense-steps 2                Sage H8 前置精确 Flash 步数（默认 2）
#   --no-moe-int8                       关闭 INT8 MoE（回退 BF16 cuBLAS MoE；或 MAGI2_MOE_INT8=0）
#   --no-pipe-a2a                       关闭 Track A 异步 A2A 流水（回退 v0.1 无损路径）
#   --samples samples.json              多片段批处理 + Stage 4 多卡并行解码
#   --min-cosine 0.995                  profile_step.py 对齐门禁（NaN / 低于阈值即退出码 1）
```

详细踩坑记录与证伪实验清单请参阅 [docs/PITFALLS.md](docs/PITFALLS.md)。

---

## 开源协议与致谢

本项目采用 [Apache License 2.0](LICENSE) 开源，完整上游归属说明见 [NOTICE](NOTICE)。特别鸣谢 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)、`MAGI-2-ComfyUI` / `comfy-kitchen` 以及同系列 4× CMP 170HX 引擎项目 [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) 与 [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx)。
