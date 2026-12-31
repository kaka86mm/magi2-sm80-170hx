<p align="center">
  <img src="assets/hero-banner.svg" alt="magi2-sm80-170hx — MAGI-2 W4A8 零溢出 SM80 C++ EP=4/SP=4（4× CMP 170HX 80GB）" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-38bdf8?style=flat-square&amp;labelColor=0f172a"/></a>
  <img alt="Version" src="https://img.shields.io/badge/version-v0.7.1-38bdf8?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20CMP%20170HX%2080GB%20Dual--NV12-f59e0b?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="SM80 0-Spill" src="https://img.shields.io/badge/SM80%200--Spill-105%2F105%20%7C%2080%20C%20ABI-10b981?style=flat-square&amp;labelColor=0f172a"/>
  <img alt="Model" src="https://img.shields.io/badge/model-MAGI--2%20(482B%2F27B%20W4A8)-a78bfa?style=flat-square&amp;labelColor=0f172a"/>
</p>

<p align="center">
  面向四卡 <b>NVIDIA CMP 170HX 80GB</b>（<code>270 W</code> 功耗墙、双岛 <code>Dual-NV12</code>）的 <b>MAGI-2</b>（<code>482B / 27B 激活音视频 DiT · W4A8 · 36/36 MoE 全常驻显存</code>）全显存 <b>Ulysses SP=4 + MoE EP=4</b> 推理引擎、<b>3 编译单元零溢出 <code>sm_80</code> C++ 引擎</b>（<code>magi2_sm80_ext.cu</code> + <code>magi2_moe_int8.cu</code> + <code>magi2_sage_attn.cu</code>，<b>105/105 编译内核 · 80 个 C ABI 导出 · 50/50 Tier-1 门禁</b>，<code>0 bytes stack / 0 bytes spill / 0 bytes lmem</code>）与 <b>异步双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA <code>all_to_all</code></b>。<br/>
  <b>v0.7.1</b> 新增 <b>火宝短剧（Huobao Drama）</b> 原生无缝接入（Sand.ai Ark v3 接口）与标准 OpenAI <code>/v1/videos</code> API，以及模型到预设路由与 MAGI-2 Studio 修复 —— <b>105/105 Kernels (0-byte spill) | 80 C ABI | 50/50 Tier-1</b> 引擎保持不变。<br/>
  <b>v0.7.0</b> 新增五大优化与体验路线（<b>G1–G5</b>）：校准的步感知二阶 TaylorSeer 缓存修复 v0.6 的 720p <code>Fast</code> 0-HIT 缺陷（v0.6 0-HIT：<code>181.2 s</code>，<code>SSIM 0.9675 / PSNR 31.83 dB / 音频 0.9947</code>；放宽阈值的一阶 <code>Fast</code>：4 HITs <code>[6,8,10,12]</code> @ <code>141.7 s</code>，但 <code>SSIM 0.9330 / PSNR 24.79 dB</code>；二阶二次 <code>Fast</code>：相同 4 HITs @ <code>139.4 s</code>，相对 v0.6 0-HIT <b><code>-41.8 s</code></b>，<code>PSNR 24.79 → 31.11 dB</code> / <code>+6.32 dB</code>，<code>SSIM 0.9641</code>，<code>音频 0.9929 / 0.9998</code>）、层自适应二维块稀疏 <code>--sage-layer-schedule</code>（540p ABBA <b><code>3,480.4 ms</code></b>，相对 <code>10A</code> <b><code>1.177×</code></b>，540p <code>fast</code> <code>44.1 s</code> / 720p <code>fast</code> <code>99.0 s</code>）、内容寻址条件缓存（热 HIT <code>0.01–0.03 s</code>，相对冷态 <code>8–21 s</code> <b><code>&gt;500×</code></b>）、一键预设 <code>quality/balanced/fast/turbo/draft</code> + <code>--save-meta</code> 元数据 + 四 rank 同步协作取消（<b><code>4.75 s</code></b>），以及零依赖 HTTP+SSE <b>MAGI-2 Studio</b> 守护服务与空闲显存自动卸载（每卡 <b><code>65,953 MiB → 8 MiB</code></b>）。端到端 720p I2V 在 <code>quality/balanced/fast/turbo</code> 下分别达到 <b><code>139.4 s</code>（<code>2.40×</code>）/ <code>101.7 s</code>（<code>3.29×</code>）/ <code>99.0 s</code>（<code>3.38×</code>）/ <code>86.4 s</code>（<code>3.88×</code>）</b>，540p T2V 达到 <b><code>48.4 s</code>（<code>2.93×</code>）/ <code>44.1 s</code>（<code>3.21×</code>）/ <code>40.6 s</code>（<code>3.49×</code>）/ <code>39.4 s</code>（<code>3.60×</code>）</b>（<code>draft</code> 12 步），Stage 4 解码 <code>5.6–6.3 s</code>（540p）/ <code>8.1–8.9 s</code>（720p）。<br/>
  <b>v0.6.0</b> 曾将 <b>540p 16 步去噪</b>从 <code>141.7 s</code> → <code>97.6 s</code>（v0.1）→ <code>79.7 s</code>（v0.2）→ <code>73.6 s</code>（v0.3）→ <code>72.6 s</code>（v0.4）→ <code>69.8 s</code>（v0.5）进一步压至 <b>Tier-1 默认 <code>68.9 s</code></b>（<code>SSIM 0.9619 / 32.72 dB / 音频 0.9457</code>）/ <b>Tier-2 推荐 <code>61.9 s</code></b>（<code>--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse</code>，<code>音频 0.9986 / env 0.9998</code>）/ <b>Tier-2 + <code>Taylor</code> <code>52.1 s</code></b>（<b>较基线 <code>2.06× / 2.29× / 2.72×</code></b>）；并将 <b>720p I2V 16 步去噪</b>压至 <b>Tier-1 默认 <code>181.2 s</code></b>（<code>34+1 Single-Slot</code>，<code>74.90 GiB</code> = <code>-1.71 GiB</code>，<b><code>0</code> 次分配器重试</b>，<code>SSIM 0.9675 / 31.83 dB / 音频 0.9947</code>）/ <b>Tier-2 推荐 <code>118.3 s</code></b>（<code>0.81 s</code> GPU 4-buffer HIT ×4，<code>75.67 GiB</code> = <code>-0.95 GiB</code>，<b><code>0</code> 次重试</b>，<code>2.83×</code>）/ <b>Tier-2 Turbo <code>114.8 s</code></b>（<code>--sage-dense-steps 1</code>，<b><code>2.92×</code></b> vs 基线），外加 <b>540p <code>5.7–6.2 s</code> / 720p <code>8.1–8.8 s</code>（Tier-2 <code>d=2</code> <code>8.1 s</code>、Tier-2 <code>d=1</code> <code>8.4 s</code>、Tier-1 Fast <code>8.8 s</code>）Stage 4 VAE 解码</b>。
</p>

---

## 核心技术亮点

### v0.7.1 —— 火宝短剧原生无缝接入（Sand.ai Ark v3）与 OpenAI /v1/videos API

- **原生 Sand.ai Ark v3 兼容**（`/api/v3/contents/generations/tasks` 与 `/v3/contents/generations/tasks`，`POST` / `GET` / `DELETE`）：与 **[chatfire-AI/huobao-drama](https://github.com/chatfire-AI/huobao-drama)**（`v5.0.8+` 内置 `Sand.ai MAGI-2` 适配器）100% 无缝对接，**火宝短剧零代码改动**。支持内联 `data:...;base64,...` 首帧图像、多参考图（`reference_image`，最多 9 张）、参考音频（`reference_audio`，最多 3 段）与参考视频（`reference_video`，最多 3 段），全部经 MAGI-2 原生 `reference_groups` 传入；内容寻址上传去重（在重复角色设定图上最大化 Track G3 `ConditionCache` HIT）、`1080p → 720p` 分辨率收敛（`MAGI2_COMPAT_RESOLUTION`）与安全时长钳制（`MAGI2_COMPAT_MAX_SECONDS`，默认 `8 s`），以及**短时效单文件 HMAC 下载令牌（`?dl=`）**，让上游制片端直接拉取 `video_url` 而无需暴露 `MAGI2_HTTP_API_KEY`。
- **标准 OpenAI `/v1/models` 与 `/v1/videos` 兼容**（`POST /v1/videos` 同时支持 JSON 与纯标准库 `multipart/form-data` 的 `input_reference`、`GET /v1/videos`、`GET /v1/videos/{id}` 返回 `0..100` 进度、`GET/HEAD /v1/videos/{id}/content` 支持 HTTP `206 Range`、`DELETE /v1/videos/{id}` 原子取消）：可直接接入 Open WebUI、LiteLLM、`Toonflow-app`、`HKUDS/ViMax` 与 OpenAI Video SDK 客户端。
- **模型到预设路由**：`magi-2` 使用服务端默认预设（`MAGI2_PRESET`，默认 `balanced`），而 `magi-2-quality`、`magi-2-balanced`、`magi-2-fast`、`magi-2-turbo`、`magi-2-draft` 直接路由至对应的 v0.7 预设。
- **MAGI-2 Studio 内置修复**：修复历史列表中 `GET /api/jobs` 的 `stat.S_ISREG(st.st_mode)` HTTP 500 回归，以及 `[hidden]{display:none !important}` CSS 规则。

### v0.7.0：五大优化与体验路线（G1–G5）—— 校准二阶 TaylorSeer、层自适应二维稀疏、条件缓存、一键预设与零依赖 MAGI-2 Studio

- **3-TU 零溢出 SM80 C++ 引擎（`105/105` 编译 SM80 入口内核 · `80` 个 C ABI 导出 · `50/50` Tier-1 自检全过 · `0 bytes stack / 0 bytes spill / 0 bytes lmem`，自 v0.6.0 冻结）**：
  - `test_sm80_ext.py` 现已 `50/50` 全过；全部 `105/105` 内核在 `nvcc 12.4` `sm_80` 下保持 0 字节溢出 / 0 字节 lmem。
- **Track G1 — 校准的步感知二阶 TaylorSeer 缓存**：
  - 引入累积锚点缩放的连续跳步漂移预算（`v_consec_scale`、`a_consec_scale`、`MAGI2_CACHE_CONSEC_SCALE`、`MAGI2_CACHE_AUDIO_RATIO`）与按任务动态切换 `holder.set_cache_mode()`。
  - 将 `Fast` 从 v0.6 的固定 `0.075` 阈值（因 MAGI-2 自然 1 步 `h2` 漂移 `0.081–0.088` 导致 720p **0 HIT**）放宽至 `v_thr=0.090, a_thr=0.105`；**一阶**线性外推解锁 4 次 HIT（`[6, 8, 10, 12]`，`141.7 s`），但跟不上运动（`SSIM 0.9330 / PSNR 24.79 dB`）。升级为 **二阶二次 TaylorSeer（`order=2, max_consec=1`）** 后 PSNR 跃升 **`+6.32 dB`**（`24.79 → 31.11 dB`，`SSIM 0.9330 → 0.9641`，`Audio lag0=0.9929 / env20ms=0.9998`，视觉上媲美未缓存 Flash H8）且在**完全相同的 4 次 HIT（`139.4 s`）** 下，相对 v0.6 的 0-HIT `181.2 s` 节省 **`-41.8 s`**，质量几乎持平（`31.11` vs `31.83 dB`）。
  - 校准后的 `Taylor`（`balanced`）在**速度与保真度两方面同时**击败 v0.6 Tier-2：720p `118.3 s → 101.7 s`（`-16.6 s`），`SSIM 0.9336 → 0.9457`、`PSNR 26.08 → 28.89 dB`（`+2.81 dB`，`Audio 0.9917 / 0.9995`）；540p `52.1 s → 48.4 s`（`-3.7 s`），`SSIM 0.8966 / 27.23 dB`（`Audio 0.8663 / 0.9943`）。
  - `TaylorTurbo`（`turbo`）最高解锁 7/16 跳步：720p **`86.4 s`**（相对 `335 s` 基线 **`3.88x`**，`SSIM 0.9026 / 24.22 dB / Audio 0.9720`），540p **`40.6 s`**（相对 `141.7 s` 基线 **`3.49x`**）。
- **Track G2 — 层自适应二维块稀疏（`--sage-layer-schedule`，`MAGI2_SAGE_LAYER_SCHEDULE=1`）**：
  - 对中间层 `8..33` 施加更紧稀疏度（`top_p=0.86, local_radius=12`），同时外层结构/细节层（`0..7` 与 `34..39`）保持完整 `top_p=0.92, local_radius=16`。
  - 新增逐层 `_sage_mask_keys` 失效键，使异构逐层 `top_p`/`local_radius` 与 Track F5b 掩码复用（`--sage-mask-reuse`）干净共存，避免跨层掩码抖动。
  - 同机四卡 540p ABBA（`10B → 10C`）：**`-102.8 ms/步`**（`3,583.2 → 3,480.4 ms`，相对 T1 **`1.177x`**，`attn_total 1,618.9 → 1,510.8 ms`，`cos_v=0.9958 / cos_a=0.9956`）。支撑 `--preset fast` 达成 540p 低于 45 秒（`44.1 s`）与 720p 低于 100 秒（`99.0 s`，`SSIM 0.9256 / 27.33 dB`）！
- **Track G3 — 内容寻址条件缓存（`magi2_4gpu/cond_cache.py`，`--cond-cache-dir`）**：
  - SHA-256 内容寻址 RAM LRU + 原子磁盘 `.pt` 持久化，键覆盖提示词、`tokenizer_dir`、`reference_groups`、图像/音频文件 SHA-256、`audio_stats_path`、尺寸以及递归模型指纹。
  - 具备 `.detach().cpu().clone()` 不可变性、`os.utime` 真实磁盘 LRU 淘汰、损坏文件自动恢复，以及 `max_disk_gb=0` 仅内存模式。
  - 缓存 HIT 时同时跳过加载 **`Qwen3.5-27B` 与 `Wan2.2_VAE`**（`8–21 s → 0.01–0.03 s`，编码加速 **`>500x`**！）。
- **Track G4 — 一键预设、元数据侧车与四 rank 协作取消**：
  - `--preset {quality,balanced,fast,turbo,draft}` 具备清晰的 CLI 覆盖优先级（`--no-sage-sparse`、`--no-sage-mask-reuse`、`--no-sage-layer-schedule`、`--steps`、`--cache-mode` 等）。
  - `--save-meta` 原子写出 `<output>.meta.json` 侧车（`version`、`preset`、`cache_mode`、`denoise_s`、`decode_s`、`wall_s`、`peak_vram_gib`、`cache_hits`、`hit_steps`、`cond_cache_hit`）。
  - 四 rank 同步协作取消（`synchronize + broadcast_object` 覆盖 claim、encode、pre-step-0、每个去噪步与 pre-decode）：在 Step 4/16 实测 **`4.75 s`（`<=1 step`）** 内实时中止，缓存干净重置且零 rank 挂起。
- **Track G5 — 零依赖生产级 HTTP + SSE + MAGI-2 Studio 与空闲显存自动卸载**：
  - `magi2_4gpu/serve_http.py`（纯 Python 标准库 `ThreadingHTTPServer`，零外部依赖）+ `magi2_4gpu/serve_4gpu.sh` 单命令启动器。
  - 内置暗色主题 **MAGI-2 Studio** Web UI（`GET /`）：实时 SSE 进度、缓存 HIT 遥测、历史画廊、**Re-roll Seed**、**Promote to 720p Balanced**、带魔数校验的流式图片上传（`POST /api/uploads`）、HTTP `206 Range` MP4 播放（`-movflags +faststart`）、原子 `pending/ → running/` 认领与运行中任务实时取消（`POST /api/jobs/<id>/cancel`）。
  - 生产级安全加固：仅环境变量 `MAGI2_HTTP_API_KEY`（绝不出现在 `ps aux`）、`hmac.compare_digest` 鉴权、`?token=` 仅限只读 `GET`/`HEAD` SSE 与输出且日志脱敏、`Origin`/`Sec-Fetch-Site` CSRF 防护 + 严格 `Content-Type: application/json`、`X-Content-Type-Options: nosniff` / `X-Frame-Options: DENY` / `Referrer-Policy: no-referrer`、socket 超时 + 64 客户端 SSE 并发上限，以及有界 `SIGTERM → SIGKILL` + `/dev/shm` 清理。
  - `--idle-unload-sec` / `--idle-exit-sec`：空闲时自动释放四卡 W4A8 DiT 显存（实测空闲 20s 后每卡 **`65,953 MiB → 8 MiB`**，`SIGTERM` 退出归 `0 MiB`），下个任务到来时透明重载。

### v0.6.0：Ping-Pong 异步 <code>W_gu/W_dn</code> 解包、Track F1 模态感知混合精度 A2A、Track F2 单槽常驻卸载、Track F5b 稀疏掩码复用、Track F5a <code>--sage-dense-steps 1</code>

- **3-TU 零溢出 SM80 C++ 引擎（`105/105` 编译 SM80 入口内核 · `80` 个 C ABI 导出 · `45/45` Tier-1 自检全过（v0.6.0 时） · `0 bytes stack / 0 bytes spill / 0 bytes lmem`）**：
  - 全部 v0.6 内核均在 `nvcc 12.4` `sm_80` 下通过 `build_sm80_ext.sh` 的硬零溢出/零 lmem 门禁；`80` 个 C ABI 导出分布为 `magi2_sm80_ext.cu` 55 个 + `magi2_moe_int8.cu` 18 个 + `magi2_sage_attn.cu` 7 个。
- **Ping-Pong 异步 `W_gu` + `W_dn` 解包（`MAGI2_MOE_ASYNC_UNPACK=1`，v0.6.0 默认开启；可用 `--no-moe-async-unpack` 关闭）**：
  - 在独立 `_unpack_stream` 上重叠 `unpack(W_dn[bi])` 与 `W_gu[bi]`，以及 `unpack(W_gu[bi+1])` 与 `W_dn[bi]`（`_ev_unpack_start/done`、`_ev_gu_free/done`）。
  - 在 Tier-1（`9B`：`1,822.5 → 1,795.3 ms`）与 Tier-2（`9H`：`1,828.1 → 1,796.2 ms`）上将 `moe_mlp_total` 降低 **`-27.2 至 -31.9 ms/步`**，**位级一致**，**额外显存 `0 GiB`**（`peak_vram` 保持 `74.75 GiB`）。
- **Track F1 — 模态感知混合精度跨岛 A2A（`--a2a-fp8-mixed h2s|all`，`MAGI2_A2A_FP8_MIXED`，默认 `off`；Tier-2 按需开启）**：
  - 仅将每个 rank 连续的视频 token 段压缩为 FP8 E4M3 grp128，同时在全部 4 个 rank 上 **100% 保留音频与文本 token 为精确 BF16**（`magi2_a2a_run_fp8_mixed` / `magi2_a2a_run_async_fp8_mixed`，对称 `global_max_wire` DMA 循环，rank 对称 `span_key = (step_idx, rows, valid)`）。
  - **解决 v0.5 音频相位崩塌**：未加保护的全张量 A2A 量化将 44.1 kHz 音频 `lag0_cos` 压至 `0.1580`；Track F1 在 540p（`h2s`）恢复 **`Audio lag0_cos = 0.9986`（`env20ms_cos = 0.9998`）**，在 720p（`h2s` + Taylor）恢复 **`0.9900`（`env 0.9993`）**，同时将 Tier-2 `a2a_wait` 降低 `-64.9 ms`（`h2s`）至 `-136.7 ms`（`all`）。
  - Tier-2 推荐设置：`--a2a-fp8-mixed h2s`（保持 S2H QKV 与 MoE router 输入为精确 BF16；SSIM 与 AudioCos 均高于 `all`）。
- **Track F2 — 零重试单槽常驻卸载（`MAGI2_SINGLE_SLOT_OFFLOAD=1`，默认开启；可用 `--no-single-slot-offload` 关闭）**：
  - 用单个持久 `1.705 GiB` GPU 卸载槽（经 `_ev_offload_ready`/`_ev_offload_free` 同步）替代逐层双缓冲 H2D 分配，使 720p（`~63.3K` tokens）达到 **`34/36` 常驻 + 1 槽 = `35` 层 VRAM**（`peak_vram` 降低 `-1.71 GiB`：Tier-1 Fast `76.61 → 74.90 GiB`，Tier-2 Taylor `76.62 → 75.67 GiB`）。
  - 消除 720p 下全部 `46`（T1）/ `18`（T2）次 `expandable_segments` 分配器重试，并解锁 **4-buffer GPU 常驻 INT8 TaylorSeer**（720p HIT 延迟 `0.90 s → 0.81 s`）。540p（`36/36` 常驻）零开销。
- **Track F5b — 跨步稀疏块掩码位图保存/复用（`--sage-mask-reuse`，`MAGI2_SAGE_MASK_REUSE=1`，默认 `START=2`、`INTERVAL=2`）**：
  - 通过 `k_sm80_sage_v4_pack_block_mask` 将 `ActiveKIdx` 打包为每 K-block 1-bit 位图（540p 每块 `63.2 KiB`，540p 总计 `~9.4 MiB` / 720p `~40 MiB`），并通过 warp 并行 `__ballot_sync`/`__popc`（`k_sm80_sage_v4_unpack_block_mask`）解包。
  - Tier-1 `[43a]` **100% 位级一致（`torch.equal`）**；`[43b]` 节省 **`-0.12 至 -0.15 ms/chunk`**，并节省 **`-31.4 ms/步` Step 2 墙钟**（`3,665.7 → 3,634.3 ms`），同时 `attn_total` 从 `1,669.3 → 1,621.3 ms`（**`-48.0 ms`**，`9F → 9G`），仅增加 `+0.01 GiB` 显存。
- **Track F5a — 可选 `--sage-dense-steps 1` 加速旋钮**：
  - 跳过第 2 个 Flash H8 稠密预热步在 720p 节省 **`-3.5 s`**（去噪 `118.3 → 114.8 s`，较基线 `2.92×`，`SSIM 0.9073`，`AudioCos 0.9841 / env 0.9988`）。默认仍为 `--sage-dense-steps 2`（`SSIM 0.9336`、`AudioCos 0.9900`）。
- **实机评估后保留可选 / 证伪的路线（如实记录）**：
  - **Track F3（`--moe-w4-fused`）与 Track F4（`--w4a8-cpp`）**：已实现、零溢出（`126–128` 寄存器、`0 B` 溢出）、位级精确（`[40a] max_abs=0.0`、`[42a] cos=0.99999`）、ALU E4M3 解码 + warp-shuffle 码本 + 单遍 `D=6144/8192` FWHT（`1,441–1,505 GB/s`）。但在 GA100（`sm_80`）上跨 `8–64` 个 M-tile 重复 16 项码本查表会打满 4-wide MIO 管线（`130–198 TOPS` vs 两遍解码+TC GEMM 的 `215–406 TOPS`，`0.62×` / `0.44–0.65×`），因此保持 **opt-in OFF**。
  - **Track F5c（`flash-linear-attention` / `fla-core` 用于 `Qwen3.5-27B`）**：在 `transformers 5.17.0` 上实测 `fla-core==0.6.2` 后卸载，因为冷启动 Triton JIT 多花 `+67 s`，热态 `8.7–8.8 s` 也慢于无 `fla` 的 `7.6–8.0 s`（`stream_layers=True` 受限于读取 `16.6 GiB` 的 PCIe/NVMe I/O，而非计算）。

### v0.5.0 基石：Track E2-Winner 单遍 `sim64_bf16` + 2D `G=8` Swizzle + 步长 72 `sOut`、Track E1 零额外显存 Split-Out、Track E3 零磁盘 `/dev/shm` M2ST Stage 4 VAE、Track E4 可选 Sage 步调度

- **3-TU 零溢出 SM80 C++ 引擎（v0.5.0 为 `94/94` 编译内核 · `73` 个 C ABI 导出 · `39/39` Tier-1 自检全过 · `0 B` 栈/溢出/lmem）**：
  - 全部 v0.5 内核均在 `nvcc 12.4` `sm_80` 下通过 `build_sm80_ext.sh` 的硬零溢出/零 lmem 门禁。
- **Track E2-Winner — 单遍 `sim64_bf16` + 2D `G=8` L2-Swizzle + 步长 72 无 Bank 冲突 `sOut`（`MAGI2_MOE_GU_SIM64=1` 默认开启；可用 `--no-moe-gu-sim64` 关闭）**：
  - `k_sm80_moe_gate_up_swiglu_i8_sim64_bf16<kIndirect>`（`magi2_moe_gate_up_swiglu_fwht_i8_v32` 上 `mode=2`，`BM=128×BN=64+64×BK=64`，3-stage `cp_wait<1>()`，`48 KiB` SMEM（`v3.1` 为 `80 KiB`），`126/128` 寄存器，`0 B` 溢出，`2 CTA/SM`）在**单遍 K** 内同时计算 Gate 与 Up（消除 `sGate` BF16 中间截断——Gate 保持 FP32 直至 `swiglu7_f32(g, u)`），并以 **2D `G=8` L2-swizzle 双射**调度 CTA（全部 32 个 N-block 共享 512 KiB 的 `A`，同一专家的 8 个连续 M-tile 共享 2 MiB 的 `W_gu` 驻留 L2），同时将 `sOut` 行步长从 `64 → 72` 个 `uint16_t` 填充（`18,432 B <= 24,576 B`）以**消除 `STS.32` 上的 8 路 SMEM bank 冲突**，并通过 4 次合并 `uint4`（`STG.128`）BF16 写回馈入 `launch_fwht256_to_i8_pertok`。
  - 四卡 540p 偏斜 MoE 实测收益：**`moe_gu` `949.5 → 817.1 ms`（`-132.4 ms/步`，`1.162×` 加速！）**，36 层 `moe_mlp` **`1,992.6 → 1,815.8 ms`（`-176.8 ms/步`）**，**额外显存 `+0.00 GiB`**，精度更高（`[38a]` `cos_f32=0.999933`；720p 端到端 SSIM 相对 v0.4.0 提升 T1 `+0.0010` / T2 `+0.0026`！）。
  - 实验性 INT8-staged `MAGI2_MOE_V32=1`（`mode=0/1`，显存 `-96 MiB`）保持按需开启；独立 `_unpack_stream` 的 `--moe-async-unpack`（`MAGI2_MOE_ASYNC_UNPACK=1`，`[39b]` 16/16 轮位级一致）在 v0.5.0 为按需开启，并在 **v0.6.0 升为默认开启（`1`）**，升级为 Ping-Pong 异步 `W_gu` + `W_dn` 解包。
- **Track E1 — 零额外显存尾分片 `linear_proj` 与 `merge_linear`（`MAGI2_SPLIT_OUT=1` 默认开启；可用 `--no-split-out` 关闭）**：
  - 加载期在对齐 Hadamard-256 块上重排输入列 `K=8192 → (6144, 2048)`（12+4 个注意力头 / 3+1 个 MoE 头），通过 `k_sm80_h2s_perm_sigmoid_gate_chunk_strided` 实现（`[36b]` 4/4 分块位级一致，`[37]` `cos=0.999995`），当 Chunk/Head 2 H2S 落地时立即启动 6144 列 W4A8 投影，100% 重叠最后 Chunk/Head 3 的 H2S DMA！
  - 单独启用即把 `a2a_wait` 从 **`582.0 → 465.7 ms`**（`v3.1` 上 `-58.6 ms/步`），与 `sim64_bf16` 组合后 **`582.0 → 407.7 ms`**（总计 **`-213.3 ms/步`**！），**0.00 GiB 额外显存**，且顺序 `_fwd_split_k` 在 `x_3` 之前释放 `x_012`。
  - 跨岛 `INT8 grp128` A2A（`--a2a-i8 h2s|all`，可选值 `0|off|h2s|all`，默认 `off`）与未加保护的 `FP8 E4M3 h2s`（`--a2a-fp8`，默认关闭）保持按需开启；除非启用模态感知的 Track F1，否则默认保留精确 BF16 A2A。实机验证表明重尾 DiT 离群值把 `INT8 grp128` 压到 `0.995` 门禁以下（`0.9936`），而未加保护的 `FP8 h2s` 破坏 44.1 kHz 音频波形相位（`lag0_cos 0.9255 → 0.1580`）——该问题已由 v0.6.0 Track F1 的仅视频段量化修复。
- **Track E3 — 零磁盘 `/dev/shm` `M2ST` BF16 空间分条 Stage 4 VAE + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`（默认开启；磁盘回退 `MAGI2_STRIP_SHM=0`）**：
  - 消除磁盘 `.pt` 序列化与重复 `tobytes()` CPU 拷贝：4 个 rank 通过零拷贝 `.tofile()` 直接向 `/dev/shm` 写入 `bfloat16` 空间分条，带 `M2ST` 28 字节头校验、动态剩余空间门控（`1.25× + 256 MiB`）与防泄漏 `finally` 清理（所有运行均验证 `SHM_CLEAN`）。
  - 将 Rank-0 GPU `AudioVAE` 解码（独立 `set_device` + `torch.no_grad()`）与 CPU 分条融合并发重叠，并将 RGB24 帧直接流式喂入 `ffmpeg -preset veryfast`（`MAGI2_FFMPEG_PRESET`），以原子 `.tmp.mp4 → os.replace()` 落盘。
  - Stage 4 总解码 + 封装耗时降低 **`-30% 至 -34%`**（540p）与 **`~3.8–4.0×`**（720p，相对单卡基线）：**720p**（`valid=63,319 >= 40,000`）**自动启用 4 卡 `/dev/shm` `M2ST` BF16 空间分条解码** + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`（v0.6.0 为 **`11.0–11.3 s → 8.1–8.8 s`**，相对单卡 `~32 s` 约 `3.8–4.0×`，零横向接缝）；**540p**（`valid=32,344 < 40,000`）默认走单片段 **Rank-0 BF16 TurboVAED + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`**（v0.6.0 为 **`5.7–6.2 s`**，**`-30% 至 -34%`**），并可通过 `--parallel-single-decode` 启用 4 卡分条模式。
- **Track E4 — 可选 `--sage-step-schedule` 与 540p `--cache-mode Taylor` 实测**：
  - `--sage-step-schedule`（需搭配 `--sage-sparse`，按需开启）在 Step 4 之后温和调整 `top_p`/`local_radius`，v0.5.0 将 720p Tier-2 去噪进一步从 **`116.9 s → 114.3 s`**（全算 `8.18–8.33 s/步` / `0.85 s` HIT ×4，**`2.93×`** vs 基线，`SSIM 0.9275 / AudioCos 0.9906`）。
  - 540p Tier-2 + `--cache-mode Taylor`（3 次 HIT @ `0.31 s`）在 v0.5.0 达到 **去噪 `53.0 s` + 解码 `5.6 s` = 端到端总墙钟 `86.6 s`（`2.67×` vs 基线）**。

### v0.4.0 基石：冠军 3-Stage INT8 MoE v3.1、成对 BN=128 Sage-2 v4.1 与零额外显存 Split-QKV

- **3-TU 零溢出 SM80 C++ 引擎（v0.4.0 为 `81/81` 编译内核 · `67` 个 C ABI 导出 · `35/35` Tier-1 自检全过 · `0 B` 栈/溢出/lmem）**：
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

### v0.2.0 与 v0.1.0 核心基石（v0.7.0 完整保留）

- **Track B1 — 2-CTA/SM W4A8 INT8 MoE（`W_down` 实测 `334 TOPS`，默认开启）**：
  - SM80 PTX `m16n8k32` `BM=128×BN=128` 3-stage 融合 Gate/Up+SwiGLU7 + `BM=64×BN=256` 2-CTA/SM `W_down`（`126` 寄存器、`0 B` 溢出、微基准 `0.244 ms / 334 TOPS`）+ `uint4` W4A8→INT8 解包（`1,466 GB/s`）。
- **双岛 NV12-P2P + 4-Slot 全双工 Copy-Engine DMA `all_to_all`（较 NCCL `1.41–1.43×`，位级一致）**、**零 SMEM Kronecker `H4⁴` FWHT-256（`1,642 GB/s`）**、**精确 3-Part BF16-TC MoE 路由（`E=256`，`4.62×`）**、**单遍 `cp.async` mHC `pre`（`5.77×`）**、**100% 隐藏 `shared+modality` FFN** 与 **提示词增强器（`pe_client.py`）**。

---

## 实测基准（4× NVIDIA CMP 170HX 80GB @ `270 W`）

<p align="center">
  <img src="assets/benchmarks-zh.svg" alt="MAGI-2 W4A8 在 4× CMP 170HX 上的多代优化实测对比" width="100%"/>
</p>

> [!NOTE]
> **测试平台与方法论**：双路 Intel Xeon E5-2687W v4（48 线程，512 GiB 内存）+ **4× NVIDIA CMP 170HX 80GB**（`122/128/128/124` SMs，`79.30 GiB` 可用 HBM2e 实测带宽 `1,949 GB/s`，`270 W` 功耗墙，双 NV12 岛 `{0,1}` 挂 NUMA 0、`{2,3}` 挂 NUMA 1，`4× PCIe Gen3 x16`）。强制 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，PyTorch `2.14.0+cu126`，`nvcc 12.4`，540p 时 `36/36` 层 MoE 全部常驻显存（720p 为 `34+1=35` 单槽常驻）。以下均为同提示词、`seed=42` 的四卡端到端实机实测值。

### 0. v0.7.0 同机四卡 540p ABBA 矩阵（`10A–10C`，`epb=32`，单步）

| 配置 | Step 2 单步耗时 | 相对 `10A` | `attn_total` | 40 层全网对齐（`v_vid` / `v_aud` cos） |
|---|---:|---:|---:|---|
| `10A` v0.6 Tier-1 默认参考 | `4,094.9 ms` | `1.000×` | `2,148.9 ms` | 参考基线 |
| `10B` v0.6 Tier-2 推荐（稀疏 `0.92` + `F1 h2s` + `F5b` 掩码复用） | `3,583.2 ms` | `1.143×`（`-511.7 ms`） | `1,618.9 ms` | `0.9954 / 0.9967` |
| `10C` `10B` + **v0.7 Track G2 `--sage-layer-schedule`** | **`3,480.4 ms`** | **`1.177×`**（相对 `10B` `-102.8 ms`） | **`1,510.8 ms`** | **`0.9958 / 0.9956`** |

### 0b. v0.6.0 同机四卡 540p ABBA 隔离矩阵（`9A–9H`，`valid=32,344`，`epb=32`）

| 配置 | Step 2 单步耗时 | 相对 `9A` | `attn_total` | `moe_mlp` | `a2a_wait` | `peak_vram` | 40 层全网对齐（`v_vid` / `v_aud` cos） |
|---|---:|---:|---:|---:|---:|---:|---|
| `9A` v0.5.0 Tier-1 参考（`ASYNC_UNPACK=0`，全部 v0.6 路线关闭） | `4,145.7 ms` | `1.000×` | `2,158.6 ms` | `1,822.5 ms` | `434.6 ms` | `74.75 GiB` | 参考基线 |
| `9B` `9A` + Ping-Pong 异步解包（`MAGI2_MOE_ASYNC_UNPACK=1`，位级一致） | **`4,142.0 ms`** | `1.001×` | `2,174.4 ms` | **`1,795.3 ms`**（`-27.2 ms`） | `416.2 ms` | `74.75 GiB` | `0.9977 / 0.9994` |
| `9C` `9A` + Track F1 mixed `h2s` | `4,154.0 ms` | `0.998×` | — | — | **`377.7 ms`**（`-56.9 ms`） | `74.75 GiB` | `0.9995 / 0.9996`（稠密注意力隐藏 A2A） |
| `9D` `9A` + Track F1 mixed `all` | `4,153.2 ms` | `0.998×` | — | — | **`336.0 ms`**（`-98.6 ms`） | `74.75 GiB` | `0.9991 / 0.9990`（稠密注意力隐藏 A2A） |
| `9E` v0.5.0 Tier-2 稀疏 `0.92` 参考 | `3,687.0 ms` | `1.124×` | `1,696.0 ms` | `1,826.9 ms` | `600.7 ms` | `74.75 GiB` | `0.9959 / 0.9969` |
| `9F` `9E` + Track F1 mixed `h2s` | **`3,665.7 ms`** | **`1.131×`**（相对 `9E` `-21.3 ms`） | `1,669.3 ms` | `1,811.4 ms` | `535.8 ms` | `74.75 GiB` | `0.9951 / 0.9970` |
| `9G` `9F` + Track F5b 稀疏掩码复用 | **`3,634.3 ms`** | **`1.141×`**（相对 `9E` `-52.7 ms`） | **`1,621.3 ms`** | — | `532.1 ms` | `74.76 GiB` | `0.9981 / 0.9960` |
| `9H` **`9G` + Track F1 mixed `all` + Ping-Pong 异步解包 — 新纪录** ⭐ | **`3,598.0 ms`** | **`1.152×`**（相对 `9E` `-89.0 ms`） | **`1,615.7 ms`** | **`1,796.2 ms`** | **`464.0 ms`**（`-136.7 ms`） | **`74.76 GiB`** | **`0.9978 / 0.9965`** |

> **Track F2 单槽卸载冒烟**（`9A` + `--resident-moe-layers 34`）：`peak_vram = 73.05 GiB`（`-1.70 GiB`），`cos = 0.9989 / 0.9997`；540p 保持 `36/36` 常驻，720p 使用 `34+1 = 35` 层 VRAM。Track F5b 在 Tier-1 `[43a]` 100% 位级一致（`torch.equal`），`[43b]` 节省 `-0.12 至 -0.15 ms/chunk`，并节省 `-31.4 ms/步` Step 2 墙钟（`3,665.7 → 3,634.3 ms`），同时 `attn_total` 从 `1,669.3 → 1,621.3 ms`（`-48.0 ms`）（`9F → 9G`），仅增加 `+0.01 GiB` 显存。Track F1 在 540p（`h2s`）恢复 `Audio lag0_cos = 0.9986`（`env20ms_cos = 0.9998`），在 720p（`h2s` + Taylor）恢复 `0.9900`（`env 0.9993`），而未加保护的全张量 FP8 A2A 为 `0.1580`。

### 1. v0.7.0 五档预设端到端表（`seed=42`，5 秒 @ 12.5 fps = 65 帧，44.1 kHz 立体声，对照 `v0.2` Flash H8 参考）

**720p I2V（`1280x720`，63,319 有效 token，`34+1` 单槽卸载，Stage 4 解码 `8.1–8.9 s`，CondCache HIT `0.02–0.03 s`）：**

| 预设 | 配置 | 去噪 | 加速比 | HITs | SSIM | PSNR | 音频（`lag0` / `env20ms`） |
|---|---|---:|---:|---|---:|---:|---|
| `quality` | 稠密 Sage H8 + 二阶 `Fast` | **`139.4 s`**（相对 v0.6 0-HIT `-41.8 s`） | `2.40×` | 4 `[6,8,10,12]` | **`0.9641`** | **`31.11 dB`** | **`0.9929 / 0.9998`** |
| `balanced` | 稀疏 `0.92` + `F1 h2s` + `F5b` + `Taylor`，`d=2` | **`101.7 s`**（相对 v0.6 `-16.6 s`） | `3.29×` | 6 `[5,6,8,9,11,12]` | **`0.9457`** | **`28.89 dB`** | **`0.9917 / 0.9995`** |
| `fast` | `balanced` + Track G2 `--sage-layer-schedule`，`d=2` | **`99.0 s`**（低于 100 秒！） | `3.38×` | 6 `[5,6,8,9,11,12]` | **`0.9256`** | **`27.33 dB`** | **`0.9878 / 0.9994`** |
| `turbo` | `TaylorTurbo` + `G2` + `F1 all` + `d=1` | **`86.4 s`** | **`3.88×`** | 7 `[4,5,7,8,10,11,13]` | **`0.9026`** | **`24.22 dB`** | **`0.9720 / 0.9973`** |

**540p T2V（`896x512`，32,344 有效 token，`36/36` 全显存常驻，Stage 4 解码 `5.6–6.3 s`，CondCache HIT `0.01–0.02 s`）：**

| 预设 | 配置 | 去噪 | 加速比 | HITs | SSIM | PSNR | 音频（`lag0` / `env20ms`） |
|---|---|---:|---:|---|---:|---:|---|
| `quality` | `Off`，稠密 Sage H8，v0.6/v0.7 未变 | `64.6 s` | `2.19×` | — | — | — | — |
| `balanced` | 稀疏 `0.92` + `F1 h2s` + `F5b` + `Taylor`，`d=2` | **`48.4 s`**（相对 v0.6 `-3.7 s`） | `2.93×` | 4 `[6,8,9,11]` | **`0.8966`** | **`27.23 dB`** | **`0.8663 / 0.9943`** |
| `fast` | `balanced` + Track G2 `--sage-layer-schedule`，`d=2` | **`44.1 s`** | `3.21×` | 5 `[6,7,9,10,12]` | **`0.7513`** | **`21.73 dB`** | **`0.1628 / 0.9406`** |
| `turbo` | `TaylorTurbo` + `G2` + `F1 all` + `d=1` | **`40.6 s`** | `3.49×` | 6 `[5,6,8,9,11,12]` | `0.6699` | `18.36 dB` | `— / 0.9369` |
| `draft` | 540p **12 步**试听，`G2 + d=1 + Taylor` | **`39.4 s`**（冷态 `65.4 s` / 热守护 `~45 s` 墙钟！） | **`3.60×`** | 2/12 `[6,8]` | `0.6659` | `18.16 dB` | `0.5797 / 0.9775` |

> **540p `fast` 说明**：无约束 T2V 会轻微移动背景小物体；视觉质量依然锐利。

### 1b. 七代端到端音视频生成（16 步去噪，12.5 fps，5 秒立体声，`seed=42`）

| 测试场景 | 基线 (Triton+NCCL) | `v0.1.0` | `v0.2.0` (`4D`) | `v0.3.0`（T1 / T2） | `v0.4.0`（T1 / T2） | `v0.5.0`（T1 / T2 / Taylor） | **`v0.6.0` Tier-1 默认** | **`v0.6.0` Tier-2 推荐** | **`v0.7.0` 预设（Q / B / F / T / D）** | **相对基线加速** | 相对 `Flash H8` 音画保真 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **540p T2V**（`896×512`） | `141.7 s`（`8.40 s/步`） | `97.6 s`（`5.86 s/步`） | `79.7 s`（`4.80 s/步`） | `73.6 s` / `69.4 s` | `72.6 s` / `66.3 s` | `69.8 s` / `62.4 s` / `53.0 s` | **`68.9 s`**（`4.08–4.20 s/步`，`74.73 GiB`，**`2.06×`**） | **`61.9 s`**（`3.60–3.66 s/步`，`74.75 GiB`，**`2.29×`**）；+`Taylor`：**`52.1 s`**（`3.63–3.68 s/步`，`0.31 s` HIT ×3，`75.49 GiB`，解码 `5.8 s`，墙钟 **`86.4 s`**，**`2.72×`**） | **`48.4 s`**（`balanced`，`2.93×`）/ **`44.1 s`**（`fast`，`3.21×`）/ **`40.6 s`**（`turbo`，`3.49×`）/ **`39.4 s`**（`draft` 12 步，`3.60×`）；`quality` `64.6 s`（`2.19×`，冷态起步；持续 270 W 热墙下 `68.9 s`） | **`2.19×` / `2.93×` / `3.21×` / `3.49×` / `3.60×`**（`quality / balanced / fast / turbo / draft`） | **v0.7.0 `balanced`**（稀疏 `0.92` + `F1 h2s` + `F5b` + `Taylor`，`d=2`）：**SSIM `0.8966`** · **`27.23 dB`** · **音频 `0.8663 / 0.9943`**<br/>**v0.6.0 T1 默认**（`Ping-Pong ON`，`Off`）：**SSIM `0.9619`** · `32.72 dB` · **音频 `0.9457`**（`env 0.9975`）<br/>**v0.6.0 T2 推荐**（`--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse`，`Off`）：**SSIM `0.8898`** · `26.88 dB` · **音频 `0.9986`**（`env 0.9998`）<br/>**v0.6.0 T2 + `Taylor`**（`--a2a-fp8-mixed all --sage-mask-reuse --cache-mode Taylor`）：SSIM `0.7452` · `21.50 dB` · **音频 `0.9370`**（`env 0.9919`，对比 v0.5 的 `0.2207`） |
| **720p I2V**（`1280×720`，`63.3K tok`） | `335.0 s`（`22.5 s` / `4.35 s` HIT） | `216.1 s`（`14.7 s` / `1.22 s`） | `184.2 s`（`12.48 s` / `1.17 s`） | `183.9 s` / `126.4 s` | `181.0 s` / `120.8 s` | `179.6 s` / `116.9 s` / `114.3 s` | **`181.2 s`**（`34+1` Single-Slot + `Ping-Pong`，`Fast`；`10.83–11.32 s/步`，**`74.90 GiB` = `-1.71 GiB`**，**0 次重试**，**`1.85×`**） | **`118.3 s`**（`34+1` + `--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --cache-mode Taylor`，`d=2`；全算 `8.74–8.93 s` / **`0.81 s` GPU 4-buf HIT ×4**，**`75.67 GiB` = `-0.95 GiB`**，**0 次重试**，解码 `8.1 s`，**`2.83×`**）；Turbo `--sage-dense-steps 1`：**`114.8 s`**（墙钟 `155.0 s`，解码 `8.4 s`，**`2.92×`**） | **`139.4 s`**（`quality`，`2.40×`）/ **`101.7 s`**（`balanced`，`3.29×`）/ **`99.0 s`**（`fast`，`3.38×`）/ **`86.4 s`**（`turbo`，`3.88×`） | **`2.40×` / `3.29×` / `3.38×` / `3.88×`**（`quality / balanced / fast / turbo`） | **v0.7.0 `quality`**（稠密 Sage H8 + 二阶 `Fast`，4 HITs）：**SSIM `0.9641`** · **`31.11 dB`** · **音频 `0.9929 / 0.9998`**<br/>**v0.7.0 `balanced`**（稀疏 `0.92` + `F1 h2s` + `F5b` + `Taylor`，6 HITs）：**SSIM `0.9457`** · **`28.89 dB`** · **音频 `0.9917 / 0.9995`**<br/>**v0.6.0 T1 默认**：**SSIM `0.9675`** · **`31.83 dB`** · **音频 `0.9947`**（`env 0.9998`）<br/>**v0.6.0 T2 推荐**：**SSIM `0.9336`** · **`26.08 dB`** · **音频 `0.9900`**（`env 0.9993`）<br/>**v0.6.0 T2 Turbo**（`--sage-dense-steps 1`）：SSIM `0.9073` · `24.77 dB` · **音频 `0.9841`**（`env 0.9988`） |
| **Stage 4 VAE + AudioVAE + 流式 MP4 解码（540p / 720p）** | `~32 s`（720p 单卡） | `~32 s` | `~32 s` | `8.9 s` / `8.3 s` | `540p ~8.5–9.0 s` / `720p 11.0–11.3 s`（磁盘 `.pt`） | `540p 5.6–6.3 s` / `720p 8.0–8.4 s`（`/dev/shm` `M2ST`，`SHM_CLEAN`） | **`5.7–6.2 s`**（540p 单片段 Rank-0 BF16 TurboVAED + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`） | **`8.1–8.8 s`**（720p 4 卡 `/dev/shm` `M2ST` 分条解码 + 并发 `AudioVAE` + 流式 `ffmpeg veryfast`，`SHM_CLEAN`；Tier-2 `d=2` `8.1 s`、Tier-2 `d=1` `8.4 s`、Tier-1 Fast `8.8 s`） | **`5.6–6.3 s`**（540p）/ **`8.1–8.9 s`**（720p） | **`~3.8–4.0×`**（720p）/ **`-30% 至 -34%`**（540p） | 540p `valid=32,344 < 40,000` 默认单片段；720p 自动分条；`/dev/shm` `M2ST` BF16 分条 + 并发 `AudioVAE` + 流式 `ffmpeg veryfast` |
| **条件编码（热 HIT）**（`Qwen3.5-27B` + `Wan2.2_VAE`） | `8–21 s`（冷态） | `8–21 s` | `8–21 s` | `8–21 s` | `8–21 s` | `8–21 s` | `8–21 s` | `8–21 s` | **`0.01–0.03 s`**（相对冷态 `8–21 s` `>500×`） | **`>500×`** | Track G3 内容寻址缓存 |

> **热墙、显存与保真口径说明**：720p 下 `v0.6.0` T1/T2 单次运行热墙（`181.2 / 118.3 s`）与 `v0.5.0`（`179.6 / 116.9 s`）相差约 1% 以内，因为两者都已贴住 270 W 热/功耗墙——但 v0.6.0 将峰值显存大幅削减 **`-1.71 / -0.95 GiB`**（`74.90 / 75.67 GiB`），消除了全部 **`46`（T1）/ `18`（T2）次 `expandable_segments` 分配器重试**（**0 次重试**），通过 4-buffer GPU 常驻 INT8 TaylorSeer 将 720p HIT 延迟从 **`0.90 s → 0.81 s`**，并全面提升了 **SSIM + PSNR + AudioCos**（T1 `0.9675 / 31.83 dB / 0.9947`，T2 `0.9336 / 26.08 dB / 0.9900`，T2 Turbo `0.9073 / 24.77 dB / 0.9841`）。Track F1 的 `h2s` 模式是推荐的 Tier-2 设置：保持 S2H QKV 与 MoE router 输入为精确 BF16，仅压缩连续视频 token 段，在 540p 恢复 `Audio lag0_cos = 0.9986`（`env20ms_cos = 0.9998`），在 720p 恢复 `0.9900`（`env 0.9993`），取代 v0.5 的 `0.1580` 音频相位崩塌。Track F3（`--moe-w4-fused`）与 Track F4（`--w4a8-cpp`）在 GA100 上保持 opt-in OFF，因为重复 16 项码本查表打满 4-wide MIO 管线（`130–198 TOPS` vs 两遍解码+TC GEMM 的 `215–406 TOPS`）；Track F5c `fla-core==0.6.2` 经实测冷启动 Triton JIT 多花 `+67 s`、热态 `8.7–8.8 s` 慢于无 `fla` 的 `7.6–8.0 s` 后卸载。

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

- **物理屋顶盘点**：在 `3.60–3.66 s/步`（540p v0.6.0 Tier-2 推荐）/ `4.08–4.20 s/步`（540p v0.6.0 Tier-1 默认）与 `8.74–8.93 s/步`（720p v0.6.0 Tier-2 推荐 + `0.81 s` HIT）/ `10.83–11.32 s/步`（720p v0.6.0 Tier-1 默认）下，全部核心算子贴近 CMP 170HX `270 W` 物理天花板：2-CTA Sage-2 v4（720p **`234.4 TOPS`**、540p **`228.6 TOPS`**）、成对块 `BN=128` Sage-2 v4.1（16K `[33c]` **`6.62×`**）、单遍 `sim64_bf16` MoE Gate/Up（`48 KiB` SMEM、步长 72 无 bank 冲突 `sOut`、2D `G=8` L2-swizzle）配合 Ping-Pong 异步 `W_gu/W_dn` 解包（`-27.2 至 -31.9 ms/步`）、2-CTA INT8 `W_down`（微基准 **`334 TOPS`**）、`W4A8→INT8` 解包（**`1,466 GB/s`** HBM2e）、`FWHT-256→INT8`（**`1,338 GB/s`**）与 4-Chunk 异步双岛 A2A 配合尾分片 `Split-Out` 重叠（约 **`60%`** 隐藏）以及模态感知混合精度视频段 A2A（`9H` 中 `a2a_wait = 464.0 ms`）。`9H` 达到 **`3,598.0 ms`**（相对 `9A` `1.152×`，相对 `9E` `-89.0 ms`）；叠加 Tier-2 块稀疏 + 稀疏掩码复用 + INT8 TaylorSeer + 零磁盘 `M2ST` Stage 4 后突破稠密屋顶，达到 540p **`3.60–3.66 s/步`** 与 720p 去噪 **`118.3 s`** + 解码 **`8.1–8.8 s`**，`--sage-dense-steps 1` 进一步达到 **`114.8 s`**（**`2.92×`**）。v0.7.0 新增 Track G2 层自适应稀疏（`10C` 中 `3,480.4 ms`，相对 `10A` `1.177×`，相对 `10B` `-102.8 ms`），将 `--preset fast` 推至 540p `44.1 s` 与 720p `99.0 s`；Track G1 校准二阶 TaylorSeer 将 720p `quality` 带到 `139.4 s`（`2.40×`，`SSIM 0.9641 / 31.11 dB`）、`turbo` 带到 `86.4 s`（`3.88×`）。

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

### 2. 编译零溢出 SM80 CUDA C++ 动态库（3 TU / 105 内核 / 80 C ABI）
```bash
cd magi2_4gpu
bash build_sm80_ext.sh
# 任一内核出现 >0 字节栈帧、溢出或 lmem 即自动失败！
```

### 3. 单卡 Tier-1 算子精度与速度自检（50/50 项）
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python test_sm80_ext.py
```

### 4. 4 卡音视频生成
```bash
export MAGI2_ROOT=/path/to/workspace
export MAGI2_MODELS_DIR=/path/to/magi2-w4a8

# v0.7.0 一键预设（540p T2V：去噪 48.4s，2.93x，SSIM 0.8966 / 27.23 dB，
#   音频 lag0 0.8663 / env20ms 0.9943，CondCache HIT 0.01-0.02s，Stage 4 解码 5.6-6.3s）：
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --preset balanced --cond-cache-dir ./cond_cache --save-meta \
  --output ./outputs/out_540p_balanced.mp4

# v0.7.0 一键 720p 预设（63,319 有效 token，34+1 单槽，Stage 4 解码 8.1-8.9s）：
#   quality: 139.4s（2.40x），SSIM 0.9641 / PSNR 31.11 dB / 音频 0.9929 / 0.9998
#   fast:     99.0s（3.38x），SSIM 0.9256 / PSNR 27.33 dB / 音频 0.9878 / 0.9994
#   turbo:    86.4s（3.88x），SSIM 0.9026 / PSNR 24.22 dB / 音频 0.9720 / 0.9973
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --preset quality --cond-cache-dir ./cond_cache --save-meta \
  --output ./outputs/out_720p_quality.mp4
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --preset fast --cond-cache-dir ./cond_cache --save-meta \
  --output ./outputs/out_720p_fast.mp4
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --preset turbo --cond-cache-dir ./cond_cache --save-meta \
  --output ./outputs/out_720p_turbo_v07.mp4

# v0.7.0 生产级 Web Studio + HTTP/SSE 守护服务（零依赖标准库服务器）：
# --sage-sparse 是布尔开关（不带参数）；--sage-top-p 0.92 接受浮点值；
# MAGI2_HTTP_API_KEY 仅通过环境变量传递（绝不放 CLI，因而不会出现在 ps aux）。
MAGI2_MODELS_DIR=/path/to/magi2-w4a8 \
MAGI2_PRESET=balanced \
MAGI2_IDLE_UNLOAD_SEC=300 \
MAGI2_HTTP_API_KEY="your-secret-key" \
bash magi2_4gpu/serve_4gpu.sh --cond-cache-dir ./cond_cache

# --- v0.6.0 参考命令（保留以便复现）---

# 4 卡 v0.6.0 Tier-1 默认（Ping-Pong 异步 W_gu/W_dn 解包 + 单槽卸载开启）：
#    540p T2V（68.9s 去噪，4.08-4.20 s/步，SSIM 0.9619 / 32.72 dB / 音频 0.9457，74.73 GiB，2.06x）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --cache-mode Off --output ./outputs/out_540p.mp4

# 4 卡 v0.6.0 Tier-2 推荐（--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s + 掩码复用）：
#    540p T2V（61.9s 去噪，3.60-3.66 s/步，SSIM 0.8898 / 26.88 dB / 音频 0.9986 env 0.9998，74.75 GiB，2.29x）
# 注意：--sage-mask-reuse 启用 Track F5b 跨步块掩码位图复用（CLI 参数见下表）。
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --cache-mode Off \
  --output ./outputs/out_540p_t2.mp4

# 4 卡 v0.6.0 Tier-2 推荐 + Taylor（720p I2V：118.3s 去噪 + 8.1s 4 卡 /dev/shm M2ST 分条解码（整体 8.1-8.8s），
#   0.81s GPU 4-buf HIT x4，75.67 GiB = -0.95 GiB，0 次重试，2.83x，SSIM 0.9336 / 26.08 dB / 音频 0.9900）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --cache-mode Taylor \
  --output ./outputs/out_720p_i2v.mp4

# 4 卡 v0.6.0 Tier-2 Turbo（--sage-dense-steps 1）：114.8s 去噪，墙钟 155.0s，解码 8.4s，2.92x，
#   SSIM 0.9073 / 24.77 dB / 音频 0.9841（env 0.9988）
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_000.txt" \
  --image "$MAGI2_ROOT/MAGI-2/assets/sample_000.jpeg" \
  --no-enhance --resolution 720p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s --sage-mask-reuse --sage-dense-steps 1 --cache-mode Taylor \
  --output ./outputs/out_720p_turbo.mp4

# 540p Tier-2 + Taylor（去噪 52.1s，3.63-3.68 s/步 / 0.31s HIT x3，75.49 GiB，解码 5.8s，总墙钟 86.4s，2.72x）：
bash magi2_4gpu/run_4gpu.sh \
  --prompt-file "$MAGI2_ROOT/MAGI-2/assets/sample_enhanced_t2v.json" \
  --no-enhance --resolution 540p --fps 12.5 --seconds 5.0 --steps 16 --seed 42 \
  --sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed all --sage-mask-reuse --cache-mode Taylor \
  --output ./outputs/out_540p_taylor.mp4

# 驻留守护进程队列模式（免去每次约 20s 模型加载；投递 JSON 到 pending/，touch STOP 干净退出归零）：
bash magi2_4gpu/run_4gpu.sh \
  --no-enhance --resolution 540p --serve-queue ./queue_dir --output ./queue_dir/out
```

#### 主要 v0.7.1 / v0.7.0 与 v0.6.0 CLI 参数与环境变量

| CLI 参数 | 环境变量 | 默认值 | 说明 |
|---|---|---:|---|
| `--preset {quality,balanced,fast,turbo,draft}` | `MAGI2_PRESET` | — | v0.7 Track G4 一键预设；显式 CLI 参数始终覆盖预设默认值。`serve_4gpu.sh` 环境变量，转发为 CLI `--preset` 传给 `run_4gpu.py`。 |
| `--sage-layer-schedule` / `--no-sage-layer-schedule` | `MAGI2_SAGE_LAYER_SCHEDULE` | `0`（关闭） | v0.7 Track G2 层自适应二维稀疏：中间层 `8..33` 使用 `top_p=0.86, local_radius=12`；外层 `0..7` 与 `34..39` 保持 `top_p=0.92, local_radius=16`。 |
| `--no-sage-sparse` / `--no-sage-mask-reuse` | — | — | 相对预设的干净 CLI 覆盖优先级（`--sage-sparse` 是布尔开关不带参数；`--sage-top-p 0.92` 接受浮点值）。 |
| `--cond-cache-dir <dir>` | `MAGI2_COND_CACHE_DIR` | 自动 | v0.7 Track G3 SHA-256 内容寻址条件缓存目录。 |
| `--cond-cache-max-gb <N>` | — | `16.0` | 条件缓存磁盘上限 GiB，已在 `run_4gpu.py` 接通（`0` = 仅内存）。 |
| `--no-cond-cache` | — | `0`（关闭） | 完全禁用 CPU/磁盘条件张量缓存。 |
| `--save-meta` | — | `0`（关闭） | 原子写出 `<output>.meta.json` 侧车（`version`、`preset`、`cache_mode`、`denoise_s`、`decode_s`、`wall_s`、`peak_vram_gib`、`cache_hits`、`hit_steps`、`cond_cache_hit`）。 |
| `--idle-unload-sec <N>` | `MAGI2_IDLE_UNLOAD_SEC` | `0` | 空闲 N 秒后释放四卡 W4A8 DiT 显存（空闲 20 s 后每卡 `65,953 MiB -> 8 MiB`），下个任务透明重载。`serve_4gpu.sh` 环境变量，转发为 CLI `--idle-unload-sec` 传给 `run_4gpu.py`。 |
| `--idle-exit-sec <N>` | `MAGI2_IDLE_EXIT_SEC` | `0` | 空闲 N 秒后干净退出至 `0 MiB`。`serve_4gpu.sh` 环境变量，转发为 CLI `--idle-exit-sec` 传给 `run_4gpu.py`。 |
| — | `MAGI2_CACHE_CONSEC_SCALE` | 校准值 | Track G1 覆盖 `v_consec_scale`（累积锚点缩放连续跳步漂移预算）；同时钳制 `a_consec_scale <= v_consec_scale`。 |
| — | `MAGI2_CACHE_AUDIO_RATIO` | 校准值 | Track G1 覆盖基础音频阈值比例（`a_thr = v_thr * ratio`），不是 `a_consec_scale`。 |
| — | `MAGI2_HTTP_HOST` / `MAGI2_HTTP_PORT` | `127.0.0.1` / `8765` | v0.7 Track G5 Studio HTTP/SSE 绑定地址与端口。 |
| — | `MAGI2_HTTP_API_KEY` | 空 | 仅环境变量 API key（绝不放 CLI、绝不出现在 `ps aux`；`hmac.compare_digest` 鉴权）。 |
| — | `MAGI2_COMPAT_RESOLUTION` | `720p` | Sand.ai Ark v3 / OpenAI 兼容接口默认分辨率；为 4× 170HX 显存安全将 `1080p → 720p` 收敛（`serve_4gpu.sh` → `--compat-resolution`）。 |
| — | `MAGI2_COMPAT_MAX_SECONDS` | `8` | 兼容 `POST` 请求的安全时长钳制（秒，`1..15`；`serve_4gpu.sh` → `--compat-max-seconds`）。 |
| — | `MAGI2_COMPAT_ENHANCE` | `0`（关闭） | 兼容请求默认开启提示词增强器（`1` → `--compat-enhance`）。 |
| — | `MAGI2_PUBLIC_BASE_URL` | 自动（`Host` 头） | 反向代理后用于生成绝对 `video_url` / `?dl=` 下载链接的公网基址（`serve_4gpu.sh` → `--public-base-url`）。 |
| — | `MAGI2_TRUST_PROXY` | `0`（关闭） | 构造绝对 URL 时信任反向代理的 `X-Forwarded-Proto: https`（`1` → `--trust-proxy`）。 |
| — | `MAGI2_ALLOW_REMOTE_MEDIA` | `0`（关闭） | 允许兼容请求使用 `http(s)://` 媒体 URL（默认仅 `data:...;base64,...`；`1` → `--allow-remote-media`）。 |
| — | `MAGI2_ALLOW_PRIVATE_REMOTE_MEDIA` | `0`（关闭） | 在 `MAGI2_ALLOW_REMOTE_MEDIA=1` 时允许私网/回环/链路本地主机（面向不可信客户端请保持关闭）。 |
| — | `MAGI2_SERVE_QUEUE` / `MAGI2_OUTPUT_DIR` | `./magi2_queue` / `$MAGI2_SERVE_QUEUE/out` | `serve_4gpu.sh` 的持久化文件队列与输出目录。 |
| `--a2a-fp8-mixed {0,off,h2s,all}` / `--no-a2a-fp8-mixed` | `MAGI2_A2A_FP8_MIXED` | `off` | 仅视频段 FP8 E4M3 grp128；音频/文本保持精确 BF16。Tier-2 推荐 `h2s`。 |
| `--sage-mask-reuse` / `--sage-mask-reuse-interval` / `--sage-mask-reuse-start` | `MAGI2_SAGE_MASK_REUSE` / `MAGI2_SAGE_MASK_REUSE_INTERVAL` / `MAGI2_SAGE_MASK_REUSE_START` | `0`（`INTERVAL=2`、`START=2`） | Track F5b 每 K-block 1-bit 位图复用；100% 位级一致，`9G` 中 Step 2 墙钟 `-31.4 ms/步`。 |
| `--no-single-slot-offload` | `MAGI2_SINGLE_SLOT_OFFLOAD` | `1`（开启） | Track F2 持久 `1.705 GiB` 卸载槽；720p 为 `34+1=35` 层，峰值显存 `-1.71 GiB`。 |
| `--moe-async-unpack` / `--no-moe-async-unpack` | `MAGI2_MOE_ASYNC_UNPACK` | **`1`**（v0.6.0 默认开启） | 独立 `_unpack_stream` 上 Ping-Pong 异步 `W_gu`/`W_dn` 解包；位级一致，额外显存 `0 GiB`。 |
| `--sage-dense-steps` | — | `2` | 可选 `1` 跳过第 2 个 Flash H8 预热步：720p 省 `-3.5 s`（`118.3 → 114.8 s`）。 |
| `--moe-w4-fused` / `--no-moe-w4-fused` | `MAGI2_MOE_W4_FUSED` | `0`（关闭） | Track F3 实验性在线融合 W4A8 MoE；GA100 因 MIO 饱和保持关闭。 |
| `--w4a8-cpp` / `--no-w4a8-cpp` | `MAGI2_W4A8_CPP` | `0`（关闭） | Track F4 原生 C++ W4A8 INT8 稠密线性层；GA100 因 MIO 饱和保持关闭。 |
| `--no-moe-gu-sim64` | `MAGI2_MOE_GU_SIM64` | `1`（开启） | 关闭单遍 `sim64_bf16` Gate/Up。 |
| `--no-split-out` | `MAGI2_SPLIT_OUT` | `1`（开启） | 关闭尾分片 `linear_proj`/`merge_linear`。 |
| `--sage-step-schedule` | `MAGI2_SAGE_STEP_SCHEDULE` | `0`（关闭） | 按需开启 Step 4 后自适应 `top_p`/`local_radius`（需 `--sage-sparse`）。 |
| `--moe-v32` | `MAGI2_MOE_V32` | `0`（关闭） | 实验性 INT8-staged MoE v3.2（`mode=0/1`，显存 `-96 MiB`）。 |
| `--a2a-i8 h2s|all` | `MAGI2_A2A_I8` | `off` | 可选跨岛 INT8 grp128 A2A（`0|off|h2s|all`；`0.9936 < 0.995` 门禁）。 |
| `--no-moe-v31` | `MAGI2_MOE_V31` | `1`（开启） | 关闭冠军 3-stage per-token INT8 MoE v3.1。 |
| `--no-split-proj` | `MAGI2_SPLIT_PROJ` | `qkv` | 关闭 Split-QKV 投影（亦支持 `all` 或 `0`）。 |
| `--sage-sparse` | `MAGI2_SAGE_SPARSE` | `0`（关闭） | 成对 `BN=128` 块稀疏 Sage-2 v4.1（Tier-2；Layer 0–1 保持稠密）。 |
| `--sage-top-p 0.92` | `MAGI2_SAGE_TOP_P` | `0.92` | 块稀疏累积概率质量阈值。 |
| `--sage-local-radius 16` | `MAGI2_SAGE_LOCAL_RADIUS` | `16` | 局部强制保留块半径。 |
| `--cache-mode Off|Fast|Turbo|Taylor|TaylorTurbo` | — | `Off` | INT8 显存首块缓存 + 二阶 TaylorSeer 残差外推（`Fast` = 二阶二次，`max_consec=1`，`v_thr=0.090, a_thr=0.105`）。 |
| `--parallel-single-decode` | — | 自动 | 强制单片段 4 卡空间分条解码（`>=40K` tok / 720p 自动开启）。 |
| `--a2a-fp8` | `MAGI2_A2A_FP8` | `off` | 旧版未加保护仅 H2S FP8 A2A；默认关闭（请改用 Track F1 mixed）。 |
| `--attention-backend "Flash H8"` | — | — | 回退精确 BF16 FlashAttention。 |
| `--serve-queue <dir>` | — | — | 常驻 DiT 守护进程，监听 `pending/*.json`。 |
| — | `MAGI2_STRIP_SHM` | `1` | 零磁盘 `/dev/shm` `M2ST` BF16 Stage 4 分条（`0` 回退磁盘 `M2ST` `.bin`）。 |
| — | `MAGI2_FFMPEG_PRESET` | `veryfast` | 流式 `ffmpeg` 预设。 |
| — | `MAGI2_SAGE_SPARSE_BN64` | `0` | 成对 `BN=128` 稀疏核（默认）；`1` 强制回退旧 `BN=64`。 |

### 5. 三步接入指南：火宝短剧与 OpenAI `/v1/videos`

**方案 A —— 接入火宝短剧（`chatfire-AI/huobao-drama`，创意/剧本 → 完整多镜头短剧）**：
1. 在 4× CMP 170HX 主机上启动 `serve_4gpu.sh`（`MAGI2_HTTP_HOST=0.0.0.0`、`MAGI2_HTTP_API_KEY="your-secret-key"`、`MAGI2_PRESET=balanced`、`MAGI2_COMPAT_RESOLUTION=720p`、`MAGI2_IDLE_UNLOAD_SEC=300`）。
2. 在火宝短剧 设置 → 视频模型 中选择 **`Sand.ai (MAGI-2)`**，Base URL 填 `http://<gpu-host>:8765`，模型填 `magi-2`（或 `magi-2-fast` / `magi-2-turbo`），API Key 填 `your-secret-key`。
3. 将创意或剧本丢进火宝短剧 —— 其 Agents 自动拆解角色与分镜，并在本地 4× 170HX 上逐镜头渲染 720p 音视频，云端 API 成本为零。

**方案 B —— 标准 OpenAI `/v1/videos`（`curl` / Open WebUI / LiteLLM / ViMax）**：
```bash
# 1) 提交任务（JSON 或纯标准库 multipart/form-data，带 -F input_reference=@frame.jpg）
curl -sS -X POST http://<gpu-host>:8765/v1/videos \
  -H "Authorization: Bearer your-secret-key" \
  -F prompt="A cinematic close-up of a lantern-lit street at dusk" \
  -F model=magi-2-fast -F size=1280x720 -F seconds=5 \
  -F input_reference=@frame.jpg

# 2) 轮询进度（0..100）
curl -sS http://<gpu-host>:8765/v1/videos/<id> \
  -H "Authorization: Bearer your-secret-key"

# 3) 下载成片 MP4（支持 HTTP 206 Range）
curl -sSL http://<gpu-host>:8765/v1/videos/<id>/content \
  -H "Authorization: Bearer your-secret-key" -o output.mp4
```

### 6. 同机同启动 ABBA 剖析与精度门禁
```bash
# 完整 v0.7 门禁：零溢出编译 + Tier-1 50/50 + 同机 10A-10C ABBA 矩阵
# （环境变量驱动；四卡 CMP 170HX 主机需设置 MAGI2_REMOTE_HOST / MAGI2_REMOTE_DIR）
bash magi2_4gpu/deploy_v07_test.sh

# 10A 基线（v0.6 Tier-1 默认参考）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SAGE_SPARSE=0 MAGI2_A2A_FP8_MIXED=0 MAGI2_SAGE_MASK_REUSE=0 MAGI2_SAGE_LAYER_SCHEDULE=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --save-out ./v07_parity_ref.pt

# 10B v0.6 Tier-2 推荐（稀疏 0.92 + F1 h2s + F5b 掩码复用）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_A2A_FP8_MIXED=h2s MAGI2_SAGE_MASK_REUSE=1 MAGI2_SAGE_MASK_REUSE_START=0 MAGI2_SAGE_MASK_REUSE_INTERVAL=2 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --sage-sparse --sage-top-p 0.92 \
  --compare-out ./v07_parity_ref.pt --min-cosine 0.985

# 10C 10B + v0.7 Track G2 层自适应稀疏（3,480.4 ms，相对 10A 1.177x）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_SAGE_SPARSE=1 MAGI2_SAGE_TOP_P=0.92 MAGI2_A2A_FP8_MIXED=h2s MAGI2_SAGE_MASK_REUSE=1 MAGI2_SAGE_MASK_REUSE_START=0 MAGI2_SAGE_MASK_REUSE_INTERVAL=2 MAGI2_SAGE_LAYER_SCHEDULE=1 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --sage-sparse --sage-top-p 0.92 --sage-layer-schedule \
  --compare-out ./v07_parity_ref.pt --min-cosine 0.980

# --- v0.6.0 参考门禁（保留以便复现）---
# 完整 v0.6 门禁：零溢出编译 + Tier-1 45/45 + 同机 9A-9H ABBA 矩阵
# （环境变量驱动；四卡 CMP 170HX 主机需设置 MAGI2_REMOTE_HOST / MAGI2_REMOTE_DIR）
bash magi2_4gpu/deploy_v06_test.sh

# 9A 基线（v0.5.0 Tier-1 参考：全部 v0.6 路线关闭）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_MOE_ASYNC_UNPACK=0 MAGI2_A2A_FP8_MIXED=0 MAGI2_SAGE_MASK_REUSE=0 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --save-out ./v06_parity_ref.pt

# v0.6.0 Tier-1 默认（严格精度门禁，Ping-Pong 异步解包位级一致）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_MOE_ASYNC_UNPACK=1 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --compare-out ./v06_parity_ref.pt --min-cosine 0.995

# v0.6.0 Tier-2 推荐（--sage-sparse --sage-top-p 0.92 --a2a-fp8-mixed h2s + 掩码复用）
CUDA_DEVICE_ORDER=PCI_BUS_ID MAGI2_A2A_FP8_MIXED=h2s MAGI2_SAGE_MASK_REUSE=1 MAGI2_SAGE_MASK_REUSE_START=0 MAGI2_SAGE_MASK_REUSE_INTERVAL=2 \
  torchrun --standalone --nproc_per_node=4 magi2_4gpu/profile_step.py \
  --epb 32 --sage-sparse --sage-top-p 0.92 \
  --compare-out ./v06_parity_ref.pt --min-cosine 0.985
```

---

## 踩坑记录与证伪实验

详细踩坑记录与证伪实验清单请参阅 [docs/PITFALLS.md](docs/PITFALLS.md)（条目 `## 1`–`## 33`），包括：
- 为何异构 SM 的 170HX 卡（`122/128/128/124`）必须设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。
- 为何 GA100 的 4-wide XU/SFU 管线将 v0.2 Sage-2 堵在 `176 TOPS`，而 IEEE-754 魔数 `+12582912.0f`（`FADD`）解锁 **`234.4 TOPS`**。
- 为何 GA100 的 **4-wide MIO 管线码本饱和定律** 使在线 W4A8 GEMM（`130–198 TOPS`）在 DiT `M ≥ 128` 上输给两遍解码 + TC GEMM（`215–406 TOPS`，`## 25`），以及为何 Ping-Pong 异步 `W_gu/W_dn` 解包以位级一致方式取而代之（`-27.2 至 -31.9 ms/步`）。
- 为何 Track F1 模态感知混合精度 A2A 只压缩连续视频 token 段，修复 `rem0/rem1` vs `tx_r/rx_r` 缓冲寻址错误，并将 44.1 kHz 音频相位从 `0.1580` 恢复到 `0.9986`（`## 26`）。
- 为何分布式集合通信绝不能以 Python `id(ctx)` 为门控（`pymalloc` 地址复用导致 Step 4 死锁），以及确定性 rank 对称 `span_key = (step_idx, rows, valid)` 修复（`## 27`）。
- 为何 Track F2 单槽常驻卸载将峰值显存削减 `-1.71 GiB`、实现 `0` 次分配器重试并解锁 4-buffer GPU TaylorSeer（`0.90 → 0.81 s`），以及为何 `reset_cache()` 必须在清理 `_offload_slot_layer` 前同步 `current_stream`/`_ev_offload_free`（`## 28`）。
- 为何 Track F5c `fla-core==0.6.2` 在 `Qwen3.5-27B` 上增加了 `+67 s` 冷启动 Triton JIT 开销（冷态 `75.0 s` / 热态 `8.7–8.8 s` vs 基线 `7.6–8.0 s`），因为 `stream_layers=True` 编码器受限于经 PCIe 读取 `16.6 GiB` 的 I/O（`## 29`）。
- 为何 `MAGI2_MOE_ASYNC_UNPACK=1` 必须使用独立 `_unpack_stream`（绝不与层间 H2D 预取共用 `_copy_stream`），以及为何 `--sage-sparse` 下必须保持 Layer 0–1 稠密才能解锁 TaylorSeer First-Block Cache 命中。
- 为何 v0.6 `Fast` 在 720p 出现 0-HIT（`181.2 s`，`SSIM 0.9675 / PSNR 31.83 dB / 音频 0.9947`）源于自然 1 步 `h2` 漂移 `0.081–0.088` 超过旧 `0.075` 固定阈值；放宽 `Fast` 至 `v_thr=0.090, a_thr=0.105` 并用一阶外推解锁 4 次 HIT `[6,8,10,12]` @ `141.7 s` 但跟不上运动（`SSIM 0.9330 / PSNR 24.79 dB`），而升级为二阶二次 TaylorSeer（`order=2, max_consec=1`）在相同 4 次 HIT / `139.4 s` 下将 PSNR 提升 `+6.32 dB`（`24.79 → 31.11 dB`，`SSIM 0.9641`，`音频 0.9929 / 0.9998`，相对 v0.6 的 0-HIT 节省 `-41.8 s`）（`## 30`）。
- 为何异构二维稀疏（`--sage-layer-schedule`）需要逐层 `_sage_mask_keys` 失效键避免掩码抖动，以及为何 `d=2 + G2`（`44.1 s`，`SSIM 0.7513`）在速度与质量上双胜 `d=1 + G2`（`46.9 s`，`SSIM 0.6602`）（`## 31`）。
- 为何活动任务必须通过原子 `pending/ → running/` 认领离开 `pending/` 才能支持实时取消（`4.75 s` 四 rank 中止），为何 `status/<id>.json` 需要读-合并-原子写，以及为何 `MAGI2_HTTP_API_KEY` 必须仅走环境变量（绝不放 CLI）以防 `ps aux` 泄漏（`## 32`）。
- 为何条件缓存键必须包含 `audio_stats_path`/`tokenizer_dir`，为何 `put()` 与 `get()` 两端都必须 `.detach().cpu().clone()`，以及为何磁盘命中时必须 `os.utime()` 才能实现真正 LRU 而非 FIFO 淘汰（`## 33`）。

---

## 开源协议与致谢

本项目采用 [Apache License 2.0](LICENSE) 开源，完整上游归属说明见 [NOTICE](NOTICE)。特别鸣谢 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)、`MAGI-2-ComfyUI` / `comfy-kitchen` 以及同系列 4× CMP 170HX 引擎项目 [`dsv41-tp4-nvlink-170hx`](https://github.com/kaka86mm/dsv41-tp4-nvlink-170hx) 与 [`glm53-tp4-nvlink-170hx`](https://github.com/kaka86mm/glm53-tp4-nvlink-170hx)。
