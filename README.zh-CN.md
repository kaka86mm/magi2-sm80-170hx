<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 零溢出 SM80 C++ EP=4/SP=4（4× CMP 170HX 80GB）" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-70%2F70%20%7C%2062%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向四卡 <b>NVIDIA CMP 170HX 80GB</b>（<code>270 W</code> 功耗墙、双岛 <code>Dual-NV12</code>）的 <b>MAGI-2</b>（<code>482B / 27B 激活音视频 DiT · W4A8 · 36/36 MoE 全常驻显存</code>）全显存 <b>Ulysses SP=4 + MoE EP=4</b> 推理引擎、<b>3 编译单元零溢出 <code>sm_80</code> C++ 引擎</b>（<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>，<b>70/70 编译内核 · 62 个 C ABI 导出 · 29/29 Tier-1 门禁</b>，<code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code>）与 <b>异步双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA <code>all_to_all</code></b>。<br/>
  <b>v0.3.0</b> 将 <b>540p 16 步去噪</b>从 <code>141.7 s</code> → <code>97.6 s</code>（v0.1）→ <code>79.7 s</code>（v0.2）进一步压缩至 <b><code>73.6 s</code> Tier-1 默认</b>（<code>1.93×</code>，<code>4.37 s/步</code>，<code>SSIM 0.9450 / 29.5 dB / 音频 0.9920</code>）/ <b><code>69.4 s</code> Tier-2 块稀疏</b>（<b><code>2.04×</code></b>，<code>4.10 s/步</code>），并将 <b>720p I2V 16 步去噪</b>从 <code>335.0 s</code> → <code>216.1 s</code>（v0.1）→ <code>184.2 s</code>（v0.2）大幅压至 <b><code>126.4 s</code> Tier-2（<code>--sage-sparse --sage-top-p 0.92 --cache-mode Taylor</code>）</b>（<b>较基线 <code>2.65×</code></b>，全算 <code>9.44–9.58 s</code> / <b>Taylor HIT <code>0.87 s</code></b>，<code>SSIM 0.9356 / 27.9 dB vs Flash H8 / 音频 0.9966</code>）+ <b><code>8.3–8.9 s</code> 4 卡空间分条并行 Stage 4 VAE 解码（Tier-1 <code>8.9 s</code> / Tier-2 <code>8.3 s</code>，较单卡 <code>~3.6–3.9×</code>）</b>。
</p>

---

## 核心技术亮点

### v0.3.0：2-CTA Sage-2 v4、4-Chunk 注意力流水、原生块稀疏、Taylor INT8 显存缓存、4 卡分条解码与驻留守护模式

- **3-TU 零溢出 SM80 C++ 引擎（`70/70` 编译内核 · `62` 个 C ABI 导出 · `29/29` Tier-1 自检全过 · `0 B` 栈/溢出/lmem）**：
  - 全部 v0.3 新增内核均在 `nvcc 12.4` `sm_80` 下通过 `build_sm80_ext.sh` 的硬零溢出/零 lmem 门禁。
- **Track C1 — 高占空比 2-CTA `u8×s8` SageAttention-2 v4 + 零拷贝 Packed-QKV + 4-Chunk 注意力流水（默认开启，540p `-460 ms/步`，720p `-1.19 s/步`）**：
  - `k_sm80_sage2_flash_attn_bn128_2cta_d128`（`BM=64×BN=128`、128 线程、`2 CTA/SM`、`64 KiB` SMEM、`255` 寄存器、`0 B` 溢出）将 `Q` 永久驻留寄存器，用 IEEE-754 魔数 `+12582912.0f`（16-wide FP32 `FADD`）替代 64 条堵塞 4-wide XU/SFU 管线的 `cvt.rni.u32.f32`（`F2I`），并软件流水重叠 `EX2` / `PV mma_u8s8` / `I2F` → 实测 **720p 级（`60K tok`）达 `234.4 TOPS`（`62.9 ms`，`1.33×`）、540p 达 `228.6 TOPS`（`18.74 ms`，较 v0.2 提速 `1.17×`）**！
  - 将注意力拆分为 **4 块**（每块 `4 Q` 头）配合 KV-first 复用布局（每组 GQA 8:1 仅量化一次 K/V），将暴露通信等待 `a2a_wait` 从 `740 → 576 ms/步`（再省 `-164 ms/步`）。
  - **保真与 v0.2 Sage 一致**：v0.3 Tier-1 默认速度全面胜出，同时 540p 与 v0.2 Sage 几乎完全对齐（**vs v0.2 Sage：`SSIM 0.9675 / 33.4 dB / 音频频谱 cos 0.9999 / 波形 cos 0.9996`**；**vs `Flash H8`：`SSIM 0.9450 / 29.5 dB / 音频 0.9920`**），720p 对比 `Flash H8` 达到 **`SSIM 0.9468 / PSNR 31.6 dB / 音频 0.9975`**（`波形 cos 0.9942`）。
- **Track C3 — 零拷贝 C++ W4A16 稠密线性层（默认开启）与可选仅 H2S FP8 A2A（`--a2a-fp8`）**：
  - `magi2_w4a16_linear_bf16` 使用独立 cuBLAS 工作区句柄单次解包（位级精确 `max_diff=0.000000, cos=1.000000`）。
  - `MAGI2_A2A_FP8=h2s` 仅对跨岛 H2S 线性输出启用 FP8 E4M3 grp128 压缩（S2H 保持精确 BF16 保护 Top-8 路由与 QK softmax，40 层 `v_video cos = 0.9989`，`a2a_wait 576 → 548 ms`；因 4-Chunk 流水已掩盖绝大部分 BF16 通信，默认关闭供按需开启）。
- **Track C4a — 原生块稀疏 Sage-2 v4（`--sage-sparse`，可选 Tier-2）**：
  - GPU 块均值池化 + top-p 累积质量掩码（`--sage-top-p 0.92`、`--sage-local-radius 16`、音文尾部强制全保护）驱动 3-CTA `BN=64` 稀疏核（`168` 寄存器、`0 B` 溢出，16K `[24c]` 微基准 **`6.25×`**：`4.42 → 0.71 ms`，4K cos `0.9999`）。
  - 固定保持前 2 层（Layer 0–1）走稠密注意力，兼顾全局构图/音画对齐与 First-Block Cache `h2` 稳定性 → **540p 单步压至 `4,076.4 ms`（较 v0.2 `1.192×`）**、**720p 单步压至 `9.5 s`（较 v0.2 `1.31×`，较 v0.1 Flash `1.55×`）**。
- **Track C4b — INT8 显存首块缓存 + 二阶 TaylorSeer 残差预测（`--cache-mode Taylor` / `TaylorTurbo`）**：
  - 缓存显存占用减半（720p 仅 `371 MiB/份`），单遍 GPU `k_sm80_cache_rel_l1_i8`（`<1 ms`）+ 融合二阶牛顿前向差分 `k_sm80_cache_taylor_add_i8_inplace`（`cos = 0.999999`）。
  - 720p 紧显存场景自动保留 `h2 + r0` 在显存（`743 MiB`），将旧历史 `r1/r2` 驻留 pinned CPU 内存仅在命中时瞬时上卡 → **720p 实测命中 4 步 TaylorSeer HIT（`0.87–0.89 s/步`）**，整段 720p I2V 去噪直降至 **`126.4 s`（较基线 `2.65×`，相对 Flash H8 `SSIM 0.9356 / PSNR 27.9 dB / 音频 0.9966`）**，`peak_vram 76.68 GiB`，含文本编码/加载/分条解码的完整端到端墙钟 `169.3 s`！
- **Track C4c — 4 卡空间分条并行 Stage 4 VAE 解码与 `--serve-queue` 驻留守护模式**：
  - 单片段 720p（`>= 40K` tokens 自动触发，540p 可加 `--parallel-single-decode`）按横向重叠条带分配至 4 卡并行解码，主卡按单位分解线性羽化无缝拼接（**720p 解码仅 `8.3–8.9 s`，较单卡提速 `~3.6–3.9×`**，逐帧目检零横向接缝）。
  - `--serve-queue <dir>` 常驻 `30/36` 层 MoE 权重（`61.82 GiB/卡` 常驻 DiT 总计：`30/36` 层 MoE `51.15 GiB` + 非 MoE `10.56 GiB`），持续监听 `pending/*.json`，Rank 0 同卡完成 Qwen3.5-27B 编码（连续双任务峰值 `peak_vram = 66.91 GiB`，零显存泄漏，热文本编码 `3.9 s`）、4 卡去噪与分块解码写入 `out/`，完成后移至 `done/`，收到 `STOP` 或 `SIGTERM` 干净释放至 `0 MiB`。

### v0.2.0 与 v0.1.0 核心基石（v0.3.0 完整保留）

- **Track B1 — 2-CTA/SM W4A8 INT8 MoE（`W_down` 实测 `334 TOPS`，默认开启）**：
  - SM80 PTX `m16n8k32` `BM=128×BN=128` 3-stage 融合 Gate/Up+SwiGLU7 + `BM=64×BN=256` 2-CTA/SM `W_down`（`126` 寄存器、`0 B` 溢出、微基准 `0.244 ms / 334 TOPS`）+ `uint4` W4A8→INT8 解包（`1,466 GB/s`）。注：v0.3 的实验性单遍 `grp256` MoE（`MAGI2_MOE_V2=1`）默认关闭，因 per-token 2-CTA/SM `64×256` `W_down` 在 SM80 实测严格胜出（详见 [docs/PITFALLS.md](docs/PITFALLS.md)）。
- **双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA `all_to_all`（较 NCCL `1.41–1.43×`，位级一致）**、**零 SMEM Kronecker `H4⁴` FWHT-256（`1,642 GB/s`）**、**精确 3-Part BF16-TC MoE 路由（`E=256`，`4.62×`）**、**单遍 `cp.async` mHC `pre`（`5.77×`）**、**100% 隐藏 `shared+modality` FFN** 与 **提示词增强器（`pe_client.py`）**。

---

## 实测基准（4× NVIDIA CMP 170HX 80GB @ `270 W`）

<p align="center">
  <img src="assets/benchmarks-zh.svg" alt="MAGI-2 W4A8 在 4× CMP 170HX 上的三代优化实测对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与方法论**：双路 Intel Xeon E5-2687W v4（48 线程，512 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SMs，`79.30 GiB` 可用 HBM2e 实测带宽 `1,949 GB/s`，`270 W` 功耗墙，双 NV12 岛 `{0,1}` 挂 NUMA 0、`{2,3}` 挂 NUMA 1，`4× PCIe Gen3 x16`）。强制 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，PyTorch `2.14.0+cu126`，`nvcc 12.4`，`36/36` 层 MoE 全部常驻显存。以下均为同提示词、`seed=42` 的四卡端到端实机实测值。

### 0. v0.3.0 同机四卡 ABBA 实测矩阵（`540p`，`valid=32,344`，`epb=32`）

| 配置 | Step 2 单步耗时 | 相对 v0.2 (`5A`) | `attn_total` | `sage` | `a2a_wait` | 40 层全网对齐（`v_video` / `v_audio` cos） |
|---|---:|---:|---:|---:|---:|---|
| `5A` v0.2 `4D` 参考基线 | `4,860.1 ms` | `1.000×` | `2,624.0 ms` | `1,924.3 ms` | `740.4 ms` | 参考基线 |
| `5B` + 2-CTA Sage-2 v4 | `4,507.3 ms` | `1.078×`（`-353 ms`） | `2,208.2 ms` | `1,546.5 ms` | `727.8 ms` | `0.999598` / `0.999489` |
| **`5D` v0.3 Tier-1 默认**（`+4-Chunk +W4A16`）⭐ | **`4,399.8 ms`** | **`1.105×`**（`-460 ms`） | **`2,115.0 ms`** | `1,575.3 ms` | **`576.1 ms`** | **`0.997819` / `0.999403`** |
| `5E-h2s` + FP8 A2A（仅 `h2s`） | `4,399.6 ms` | `1.105×`（`-461 ms`） | `2,122.5 ms` | `1,583.6 ms` | **`548.0 ms`** | `0.998931` / `0.999257` |
| `5F-95` + 原生块稀疏（`top_p=0.95`） | `4,131.2 ms` | `1.176×`（`-729 ms`） | `1,842.5 ms` | `1,180.5 ms` | `667.3 ms` | `0.994716` / `0.997133` |
| **`5F-92` v0.3 Tier-2**（`top_p=0.92`，L0–1 稠密）⚡ | **`4,076.4 ms`** | **`1.192×`**（`-784 ms`） | **`1,810.6 ms`**（较 `2,624 ms` `1.45×`） | **`1,081.3 ms`** | `771.2 ms` | **`0.995710` / `0.996218`** |

### 1. 端到端音视频生成（16 步去噪，12.5 fps，5 秒立体声）

| 测试场景 | 基线 (Triton+NCCL) | `v0.1.0` | `v0.2.0` (`4D`) | **`v0.3.0` Tier-1 默认** | **`v0.3.0` Tier-2（块稀疏）** | **相对基线加速** | 相对 `Flash H8` 音画保真 |
|---|---:|---:|---:|---:|---:|---:|---|
| **540p T2V**（`896×512`，`Off`） | `141.7 s`（`8.40 s/步`） | `97.6 s`（`5.86 s/步`） | `79.7 s`（`4.80 s/步`） | **`73.6 s`**（`4.37 s/步`，`74.80 GiB`） | **`69.4 s`**（`4.10 s/步`，`74.80 GiB`） | **`1.93×` / `2.04×`** | **T1**：SSIM `0.9450` · `29.5 dB` · 音频 `0.9920`<br/>**T2**：SSIM `0.8886` · `26.6 dB` · 音频 `0.9896` |
| **720p I2V**（`1280×720`，`63.3K tok`） | `335.0 s`（`22.5 s` / `4.35 s` HIT） | `216.1 s`（`14.7 s` / `1.22 s`） | `184.2 s`（`12.48 s` / `1.17 s`） | **`183.9 s`**（`11.29 s/步`，`76.67 GiB`） | **`126.4 s`**（`9.44–9.58 s` / **`0.87 s` HIT**，`76.68 GiB`） | **`1.82×` / `2.65×`**（`-208.6 s`） | **T1**：SSIM `0.9468` · `31.6 dB` · 音频 `0.9975`<br/>**T2（4次HIT）**：SSIM `0.9356` · `27.9 dB` · 音频 `0.9966` |
| **720p Stage 4 VAE 解码** | `~32 s`（单卡） | `~32 s` | `~32 s` | **`8.9 s`**（4 卡分条） | **`8.3 s`**（4 卡分条） | **`~3.6–3.9×`** | 逐帧目检零横向接缝 |

> **缓存模式与实测口径说明**：720p Tier-1（稳态 `11.29 s/步`，`10.96–11.47 s/步`，vs v0.2 `12.48 s/步`）在严格 `--cache-mode Fast`（`thr=0.065`）下为 `0` 次缓存命中，总计 `183.9 s` —— 即使 0 次 HIT 仍快于 v0.2 的 2 次 HIT `184.2 s`；改用 `--cache-mode Taylor`（`thr=0.095`）可解锁 4 次 TaylorSeer HIT（`0.87–0.89 s/步`，去噪 `126.4 s` / 含文本编码+加载+分条解码的完整端到端墙钟 `169.3 s`，`peak_vram 76.68 GiB`，借助 `3.2 GiB` 混合 pinned-CPU 历史换出）。540p Tier-2（`69.4 s`，稳态 `4.10 s/步`）现可直接使用 `--cache-mode Off` 稳定运行（与 Tier-1 `Off` 同口径对比）。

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

- **物理屋顶盘点**：在 v0.3 Tier-1（540p `4.37 s/步`、720p `11.29 s/步`）下，全部核心算子贴近 CMP 170HX `270 W` 物理天花板：2-CTA Sage-2 v4（720p **`234.4 TOPS`**、540p **`228.6 TOPS`**）、2-CTA INT8 `W_down`（微基准 **`334 TOPS`**）、`W4A8→INT8` 解包（**`1,466 GB/s`** HBM2e）、`FWHT-256→INT8`（**`1,338 GB/s`**）与 4-Chunk 异步双岛 A2A（约 **`60%`** 隐藏）。开启 Tier-2 块稀疏（`--sage-sparse`）+ INT8 TaylorSeer（`--cache-mode Taylor`）后突破稠密屋顶，达到 540p **`4.08 s/步`** 与 720p **`126.4 s`** 总去噪耗时。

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

### 2. 编译零溢出 SM80 CUDA C++ 动态库（3 TU / 70 内核 / 62 C ABI）
```bash
cd magi2_4gpu
bash build_sm80_ext.sh
# 任一内核出现 >0 字节栈帧、溢出或 lmem 即自动失败！
```

### 3. 单卡 Tier-1 算子精度与速度自检（29/29 项）
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. 4 卡音视频生成
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# 4 卡 v0.3.0 Tier-1 默认全栈（2-CTA Sage-2 v4 + 4-Chunk 流水 + INT8 MoE + W4A16 C++）：
#    540p T2V（73.6s 去噪，SSIM 0.9450 / PSNR 29.5 dB / 音频 0.9920）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# 4 卡 v0.3.0 Tier-2 极速档（原生块稀疏 Sage-2 + TaylorSeer INT8 显存缓存 + 4 卡分条 VAE 解码）：
#    720p I2V（126.4s 去噪 + 8.3s 解码，较基线 2.65×，SSIM 0.9356 vs Flash H8 / 音频 0.9966）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --cache-mode Taylor \
  --output ./outputs/out_720p_i2v.mp4

# 驻留守护进程队列模式（免去每次约 20s 模型加载；投递 JSON 到 pending/，touch STOP 干净退出归零）：
bash magi2_4gpu/run_4gpu.sh \
  --no-enhance --resolution 540p --serve-queue ./queue_dir --output ./queue_dir/out

# 主要 v0.3.0 参数：
#   --sage-sparse                       开启原生块稀疏 Sage-2 v4（Tier-2；自动保持 Layer 0-1 稠密）
#   --sage-top-p 0.92                   块稀疏累积概率质量阈值（默认 0.92）
#   --sage-local-radius 16              局部强制保留块半径（默认 16）
#   --cache-mode Taylor|TaylorTurbo     INT8 显存首块缓存 + 二阶 TaylorSeer 残差外推
#   --parallel-single-decode            强制单片段 4 卡空间分条解码（>=40K tok / 720p 自动开启）
#   --a2a-fp8                           开启仅 H2S 跨岛 FP8 E4M3 压缩传输
#   --attention-backend "Flash H8"      回退精确 BF16 FlashAttention
#   --serve-queue <dir>                 常驻 DiT 守护进程，监听 pending/*.json
```

### 5. 同机同启动 ABBA 剖析与精度门禁
```bash
# 基线（v0.2 4D 参考）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SAGE_V4=0 MAGI2_ATTN_4CHUNK=0 MAGI2_W4A16_CPP=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --save-out ./v03_parity_ref.pt

# v0.3.0 Tier-1 默认（严格精度门禁）
CUDA_DEVICE_ORDER=PCI_BUS_ID \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --compare-out ./v03_parity_ref.pt --min-cosine 0.995
```

详细踩坑记录与证伪实验清单请参阅 [docs/PITFALLS.md](docs/PITFALLS.md)。

---

## 开源协议与致谢

本项目采用 [Apache License 2.0](LICENSE) 开源，完整上游归属说明见 [NOTICE](NOTICE)。特别鸣谢 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)、`MAGI-2-ComfyUI` / `comfy-kitchen` 以及同系列 4× CMP 170HX 引擎项目 [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) 与 [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx)。
