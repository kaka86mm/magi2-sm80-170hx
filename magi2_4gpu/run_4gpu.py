#!/usr/bin/env python3
"""4-GPU all-VRAM (Ulysses SP=4 + MoE EP=4) W4A8 CLI runner for MAGI-2 on 4x CMP 170HX.

Supports:
- Single clip or multi-clip `--samples samples.json` (loads 256 GiB DiT ONCE for entire batch!)
- NUMA-aware rank CPU pinning (GPU 0/1 -> NUMA 0, GPU 2/3 -> NUMA 1 on dual-socket E5 v4)
- Hybrid Sol Sparse attention with dense early steps (`--attention-backend "Sol Sparse" --sol-dense-steps 3`)
- Auto-adaptive resident layers & experts-per-batch with zero-alloc reusable scratch buffers
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

# Ensure CUDA device IDs match physical PCI bus order (aligns NV12 islands {0,1} on NUMA 0 & {2,3} on NUMA 1)
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from magi2_4gpu import sm80_ext
from magi2_4gpu.pe_client import (
    DEFAULT_TIMEOUT_S,
    ResilientPromptEnhancer,
    is_already_enhanced_markdown,
    resolve_pe_config,
)
from magi2_4gpu.w4a8_ep4 import DistributedW4A8Magi2, _import_comfy_backend, setup_import_paths

PRESET_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "352p": {"16:9": (640, 352), "9:16": (352, 640), "4:3": (512, 384), "3:4": (384, 512), "1:1": (448, 448), "21:9": (768, 320)},
    "480p": {"16:9": (848, 480), "9:16": (480, 848), "4:3": (640, 480), "3:4": (480, 640), "1:1": (576, 576), "21:9": (1024, 432)},
    "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (832, 624), "3:4": (624, 832), "1:1": (720, 720), "21:9": (1120, 480)},
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1120, 832), "3:4": (832, 1120), "1:1": (960, 960), "21:9": (1472, 640)},
}


def _pin_rank_to_local_numa(local_rank: int) -> None:
    """Pin each GPU worker to its local NUMA socket CPUs so Linux first-touch allocates local pinned RAM."""
    if not hasattr(os, "sched_setaffinity"):
        return
    # Dual-socket 48-thread NUMA topology (e.g., dual Xeon E5-2687W v4):
    # GPU0/1 -> NUMA0 (0-11,24-35), GPU2/3 -> NUMA1 (12-23,36-47)
    avail = os.sched_getaffinity(0)
    if len(avail) == 48 and 0 <= local_rank < 4:
        slices = [
            set(range(0, 6)) | set(range(24, 30)),
            set(range(6, 12)) | set(range(30, 36)),
            set(range(12, 18)) | set(range(36, 42)),
            set(range(18, 24)) | set(range(42, 48)),
        ]
        target = slices[local_rank] & avail
        if target:
            try:
                os.sched_setaffinity(0, target)
            except OSError:
                pass


def _save_mp4(frames_u8: np.ndarray, audio_f32: np.ndarray, fps: float, sample_rate: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name
    try:
        sf.write(wav_path, audio_f32, sample_rate)
        _, h, w, _ = frames_u8.shape
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "pipe:0",
            "-i", wav_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(out_path),
        ]
        subprocess.run(cmd, input=frames_u8.tobytes(), check=True)
    finally:
        Path(wav_path).unlink(missing_ok=True)


def _tile_spans(total_lat: int, tile_lat: int, step_lat: int) -> list[tuple[int, int]]:
    """Deduplicated 1-D tile intervals covering [0, total_lat) with no repeated boundary tiles."""
    if total_lat <= tile_lat:
        return [(0, total_lat)]
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        end = min(pos + tile_lat, total_lat)
        start = max(0, end - tile_lat)
        if not spans or spans[-1] != (start, end):
            spans.append((start, end))
        if end >= total_lat:
            break
        pos += step_lat
    return spans


def _decode_video_tiled_or_full(
    turbo_vae,
    latent: torch.Tensor,
    tail: int,
    device: torch.device,
    tile_size: int = 0,
) -> np.ndarray:
    """Decode [C, T, H, W] latent -> [T_out, H_out, W_out, 3] uint8 with tiled OOM fallback."""
    if tile_size <= 0:
        try:
            video = turbo_vae.decode(latent[None].to(device, torch.bfloat16))[0]
            chunks = []
            for start in range(0, video.shape[1], 16):
                chunk = video[:, start : start + 16].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
                chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
            return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            tile_size = 512

    _, T_lat, H_lat, W_lat = latent.shape
    stride_h = stride_w = 16
    H_out, W_out = H_lat * stride_h, W_lat * stride_w
    for ts in [tile_size, 256, 128]:
        if ts > tile_size:
            continue
        t_lat = max(4, ts // stride_h)
        ov_lat = max(2, t_lat // 4)
        step_lat = max(1, t_lat - ov_lat)
        y_spans = _tile_spans(H_lat, t_lat, step_lat)
        x_spans = _tile_spans(W_lat, t_lat, step_lat)
        try:
            acc = None
            wsum = None
            for y0, y1 in y_spans:
                for x0, x1 in x_spans:
                    sub = latent[:, :, y0:y1, x0:x1]
                    dec = turbo_vae.decode(sub[None].to(device, torch.bfloat16))[0].float().cpu()
                    _, F_out, th, tw = dec.shape
                    if acc is None:
                        acc = torch.zeros((3, F_out, H_out, W_out), dtype=torch.float32)
                        wsum = torch.zeros((1, 1, H_out, W_out), dtype=torch.float32)
                    wy = torch.ones(th, dtype=torch.float32)
                    wx = torch.ones(tw, dtype=torch.float32)
                    ov_y = min(ov_lat * stride_h, th // 2)
                    ov_x = min(ov_lat * stride_w, tw // 2)
                    if y0 > 0 and ov_y > 0:
                        wy[:ov_y] = torch.linspace(0.0, 1.0, ov_y)
                    if y1 < H_lat and ov_y > 0:
                        wy[-ov_y:] = torch.linspace(1.0, 0.0, ov_y)
                    if x0 > 0 and ov_x > 0:
                        wx[:ov_x] = torch.linspace(0.0, 1.0, ov_x)
                    if x1 < W_lat and ov_x > 0:
                        wx[-ov_x:] = torch.linspace(1.0, 0.0, ov_x)
                    w2d = (wy[:, None] * wx[None, :])[None, None]
                    py0, py1 = y0 * stride_h, y1 * stride_h
                    px0, px1 = x0 * stride_w, x1 * stride_w
                    acc[:, :, py0:py1, px0:px1] += dec * w2d
                    wsum[:, :, py0:py1, px0:px1] += w2d
                    del dec
            video = (acc / wsum.clamp(min=1e-6)).mul(0.5).add(0.5).clamp(0, 1).mul(255)
            frames = video.permute(1, 2, 3, 0).to(torch.uint8)
            if tail > 0:
                frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)
            return frames.numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
    raise RuntimeError("TurboVAED decode ran out of memory even at tile_size=128")


@torch.no_grad()
def _encode_all_conditions_rank0(
    jobs: list[dict],
    *,
    qwen_w4a8_path: Path,
    tokenizer_dir: Path,
    vae_path: Path,
    ear_vae_dir: Path,
    audio_stats_path: Path,
    comfy_dir: Path,
    device: torch.device,
    pe_api_key: str = "",
    pe_base_url: str = "",
    pe_model: str = "",
    pe_reasoning_effort: str = "",
    pe_timeout: float = DEFAULT_TIMEOUT_S,
    save_enhanced_prompt: bool = False,
) -> list[dict]:
    """Encode all jobs' text/image/ref conditions on Rank 0 BEFORE loading DiT (loads Qwen & VAEs once)."""
    from PIL import Image
    from inference.model.ear_vae import AudioVAE
    from inference.model.vae2_2 import get_vae2_2
    from inference.pipeline.pipeline import _vae_input, resizecrop
    from inference.pipeline.references import (
        load_image,
        load_reference_audio,
        parse_groups,
        prepare_reference_image,
        prepare_reference_video,
        split_groups,
    )

    _, _, qwen_mod, pfmt_mod = _import_comfy_backend(comfy_dir)

    pe_key, pe_url, pe_mdl, pe_eff = resolve_pe_config(
        api_key=pe_api_key,
        base_url=pe_base_url,
        model=pe_model,
        reasoning_effort=pe_reasoning_effort,
    )
    enhancer: Optional[ResilientPromptEnhancer] = None
    warned_no_pe_key = False

    parsed_jobs = []
    need_vae = False
    need_audio_vae = False
    for job in jobs:
        groups = parse_groups(job["reference_groups"])
        images, videos, audios, parents = split_groups(groups)
        prompt_norm, was_json = pfmt_mod.maybe_render_enhancer_json(job["prompt"])
        if was_json:
            print(f"[magi2-4gpu] [{job['name']}] Rendered enhancer JSON to Markdown.", flush=True)
        elif groups:
            prompt_norm = pfmt_mod.normalize_r2v_tags(prompt_norm)
        elif job.get("enhance", True) and not is_already_enhanced_markdown(prompt_norm):
            if not pe_key:
                if not warned_no_pe_key:
                    print(
                        "[magi2-4gpu] WARN: MAGI2_PE_API_KEY not set; skipping prompt enhancement (using raw prompt).",
                        flush=True,
                    )
                    warned_no_pe_key = True
            else:
                if enhancer is None:
                    enhancer = ResilientPromptEnhancer(
                        api_key=pe_key,
                        base_url=pe_url,
                        model=pe_mdl,
                        reasoning_effort=pe_eff,
                        timeout=pe_timeout,
                    )
                t_pe = time.time()
                mode_tag = "I2V" if job["image"] else "T2V"
                print(
                    f"[magi2-4gpu] [{job['name']}] Enhancing {mode_tag} prompt via {pe_mdl} (effort={pe_eff}, {pe_url})...",
                    flush=True,
                )
                prompt_norm = enhancer.enhance(prompt_norm, image=job["image"])
                print(
                    f"[magi2-4gpu]   [{job['name']}] PE done in {time.time() - t_pe:.1f}s ({len(prompt_norm)} chars)",
                    flush=True,
                )
                if save_enhanced_prompt:
                    out_p = Path(job["output"]).expanduser().resolve()
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    md_path = out_p.with_suffix(".enhanced.md")
                    md_path.write_text(prompt_norm, encoding="utf-8")
                    print(f"[magi2-4gpu]   [{job['name']}] Saved enhanced prompt -> {md_path}", flush=True)
        if job["image"] or images or videos:
            need_vae = True
        if audios:
            need_audio_vae = True
        parsed_jobs.append((job, prompt_norm, groups, images, videos, audios, parents))

    # 1. Text encode all jobs in ONE Qwen3.5-27B W4A8 load
    # Keep resident (~16.6 GiB on 79.3 GiB GPU0) for multi-clip batches to avoid re-reading 16 GiB/prompt
    t0 = time.time()
    print(f"[magi2-4gpu] Rank 0 encoding {len(jobs)} prompt(s) with W4A8 Qwen3.5-27B...", flush=True)
    te = qwen_mod.W4A8JointTextEncoder(
        qwen_w4a8_path=qwen_w4a8_path,
        tokenizer_dir=tokenizer_dir,
        device=device,
        stream_layers=(len(jobs) == 1),
    )
    text_feats: list[torch.Tensor] = []
    try:
        for job, prompt_norm, groups, *_ in parsed_jobs:
            tf = te.encode(prompt_norm, groups).detach().cpu()
            text_feats.append(tf)
            print(f"[magi2-4gpu]   [{job['name']}] text {tuple(tf.shape)}", flush=True)
    finally:
        te.close()
        del te
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[magi2-4gpu] Text encoding finished in {time.time() - t0:.1f}s", flush=True)

    # 2. Visual encode (first frames + reference images/videos) if any job needs it
    first_frames: list[Optional[torch.Tensor]] = [None] * len(jobs)
    ref_images_all: list[list[torch.Tensor]] = [[] for _ in jobs]
    ref_videos_all: list[list[torch.Tensor]] = [[] for _ in jobs]
    if need_vae:
        vae = get_vae2_2(str(vae_path), device, weight_dtype=torch.float32)
        try:
            for idx, (job, _, _, images, videos, _, _) in enumerate(parsed_jobs):
                if job["image"]:
                    im = resizecrop(load_image(job["image"]), job["height"], job["width"]).resize(
                        (job["width"], job["height"]), Image.Resampling.LANCZOS
                    )
                    pix = torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1)
                    pix = (2.0 * pix - 1.0).to(device, torch.bfloat16)
                    first_frames[idx] = vae.encode(pix[None, :, None].float())[0].cpu()
                for p in images:
                    ref_images_all[idx].append(vae.encode(_vae_input(prepare_reference_image(p), device))[0].cpu())
                for p in videos:
                    ref_videos_all[idx].append(vae.encode(_vae_input(prepare_reference_video(p), device))[0].cpu())
        finally:
            del vae
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Audio reference encode if any job needs it
    ref_audios_all: list[list[torch.Tensor]] = [[] for _ in jobs]
    if need_audio_vae:
        audio_vae = AudioVAE(str(ear_vae_dir), str(audio_stats_path), device)
        try:
            for idx, (_, _, _, _, videos, audios, parents) in enumerate(parsed_jobs):
                own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
                for path, own in zip(audios, own_track):
                    ref_audios_all[idx].append(
                        audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                    )
        finally:
            del audio_vae
            gc.collect()
            torch.cuda.empty_cache()

    conds = []
    for idx, (_, _, _, _, _, _, parents) in enumerate(parsed_jobs):
        conds.append(
            {
                "text": text_feats[idx],
                "audio_parents": parents,
                "first_frame": first_frames[idx],
                "ref_audios": ref_audios_all[idx],
                "ref_images": ref_images_all[idx],
                "ref_videos": ref_videos_all[idx],
            }
        )
    return conds


def _auto_resident_layers(max_valid: int, *, moe_int8: bool = False, cache_mode: str = "Off") -> int:
    # Exact VRAM budget on 79.3 GiB 170HX: non_moe ~11.0 GiB + 1.7055 GiB/layer MoE + ~0.65 GiB scratch.
    # NOTE: Whenever res_layers < 36, async double-buffering holds +2 offloaded layers (3.41 GiB) in VRAM concurrently!
    # v0.2 adds _a2a_pool + _sage_ws + BF16/INT8 MoE scratch + VRAM First-Block Cache;
    # INT8 MoE with cache=Off frees enough scratch to keep 36 layers up to 78K tokens.
    if moe_int8 and cache_mode == "Off":
        if max_valid <= 78_000:
            return 36  # 36+0 in VRAM (~72.4 GiB weights -> ~6.9 GiB headroom)
    else:
        if max_valid <= 68_000:
            return 36  # 36+0 in VRAM (~72.4 GiB weights -> ~6.9 GiB headroom: 480p/540p 5-10s, 720p 12.5fps 5s)
        if max_valid <= 90_000:
            return 32  # 32+2=34 in VRAM (~69.1 GiB weights -> ~10.2 GiB headroom)
    if max_valid <= 150_000:
        return 31  # 31+2=33 in VRAM (~67.3 GiB weights -> ~12.0 GiB headroom: 720p 25fps 5s)
    if max_valid <= 260_000:
        return 28  # 28+2=30 in VRAM (~62.2 GiB weights -> ~17.1 GiB headroom: 720p 25fps 10s)
    return 24  # 24+2=26 in VRAM (~55.3 GiB weights -> ~24.0 GiB headroom)


def _resolve_jobs(args) -> list[dict]:
    def _res_dims(res: str, ar: str, w: int, h: int) -> tuple[int, int]:
        if w > 0 and h > 0:
            ww, hh = w, h
        else:
            ww, hh = PRESET_SIZES[res][ar]
        if ww % 16 or hh % 16:
            raise ValueError(f"width and height must be divisible by 16, got {ww}x{hh}")
        return ww, hh

    if args.samples:
        items = json.loads(Path(args.samples).read_text(encoding="utf-8"))
        out_dir = Path(args.output).expanduser().resolve()
        jobs = []
        for idx, it in enumerate(items):
            name = it.get("name") or f"sample_{idx:03d}"
            out_path = out_dir / f"{name}.mp4"
            if args.skip_existing and out_path.is_file():
                continue
            prompt = Path(it["prompt_file"]).read_text(encoding="utf-8").strip() if it.get("prompt_file") else it.get("prompt", "")
            res = it.get("resolution", args.resolution)
            ar = it.get("aspect_ratio", args.aspect_ratio)
            w, h = _res_dims(res, ar, int(it.get("width", 0)), int(it.get("height", 0)))
            jobs.append(
                {
                    "name": name,
                    "prompt": prompt,
                    "image": it.get("image") or None,
                    "reference_groups": it.get("reference_groups") or None,
                    "width": w,
                    "height": h,
                    "fps": float(it.get("fps", args.fps)),
                    "seconds": float(it.get("seconds", args.seconds)),
                    "steps": int(it.get("steps", args.steps)),
                    "seed": int(it.get("seed", args.seed)),
                    "enhance": bool(it.get("enhance", not args.no_enhance)),
                    "output": str(out_path),
                }
            )
        seen_out: set[str] = set()
        for job in jobs:
            out_p = job["output"]
            if out_p in seen_out:
                raise ValueError(f"Duplicate output path in --samples: {out_p}")
            seen_out.add(out_p)
        return jobs

    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt
    if not prompt:
        raise ValueError("Provide --prompt, --prompt-file, or --samples")
    ref_groups = None
    if args.reference_groups:
        p = Path(args.reference_groups)
        ref_groups = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(args.reference_groups)
    w, h = _res_dims(args.resolution, args.aspect_ratio, args.width, args.height)
    out_p = Path(args.output).expanduser().resolve()
    return [
        {
            "name": out_p.stem,
            "prompt": prompt,
            "image": args.image or None,
            "reference_groups": ref_groups,
            "width": w,
            "height": h,
            "fps": float(args.fps),
            "seconds": float(args.seconds),
            "steps": int(args.steps),
            "seed": int(args.seed),
            "enhance": not args.no_enhance,
            "output": str(out_p),
        }
    ]


def main() -> int:
    models_default = os.environ.get("MAGI2_MODELS_DIR", "./models/magi2-w4a8")
    root_default = os.environ.get("MAGI2_ROOT", str(_HERE.parent))
    ap = argparse.ArgumentParser(description="4-GPU all-VRAM W4A8 MAGI-2 runner (Ulysses SP=4 + MoE EP=4)")
    ap.add_argument("--sharded-dir", default=os.environ.get("MAGI2_SHARDED_DIR", f"{models_default}/w4a8_sharded"))
    ap.add_argument("--qwen-w4a8", default=os.environ.get("MAGI2_QWEN_W4A8", f"{models_default}/qwen3.5_27b_w4a8_int.safetensors"))
    ap.add_argument("--models-root", default=models_default)
    ap.add_argument("--magi2-dir", default=os.environ.get("MAGI2_DIR", f"{root_default}/MAGI-2"))
    ap.add_argument("--comfy-dir", default=os.environ.get("MAGI2_COMFY_DIR", f"{root_default}/MAGI-2-ComfyUI"))

    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--reference-groups", default="")
    ap.add_argument("--samples", default="", help="JSON list of requests processed with ONE DiT model load")
    ap.add_argument("--skip-existing", action="store_true")

    ap.add_argument("--resolution", default="540p", choices=["352p", "480p", "540p", "720p"])
    ap.add_argument("--aspect-ratio", default="16:9", choices=["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"])
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--resident-moe-layers", default="auto", help="auto or integer 0..36 (36 = all 40 layers in VRAM)")
    ap.add_argument("--experts-per-batch", type=int, default=32, help="32 (default, zero-slice 128 MiB scratch), 64, or 128")
    ap.add_argument("--token-chunk", type=int, default=8192)
    ap.add_argument("--linear-mode", default="hybrid", choices=["hybrid", "triton_w4a16"])
    ap.add_argument(
        "--attention-backend",
        default=None,
        choices=["Default", "Flash H8", "Sol Sparse", "Sage H8"],
        help="Default: Sage H8 (v0.2 4D) when MAGI2_SAGE_ATTN!=0, else Flash H8",
    )
    ap.add_argument("--sol-dense-steps", type=int, default=3, help="Leading dense Flash H8 steps before Sol Sparse kicks in")
    ap.add_argument("--sage-dense-steps", type=int, default=2, help="Leading exact Flash H8 steps before Sage H8 kicks in")
    ap.add_argument("--moe-int8", action="store_true", help="Enable Track B1 fused W4A8 INT8 MoE engine (default ON in v0.2)")
    ap.add_argument("--no-moe-int8", action="store_true", help="Disable Track B1 INT8 MoE (use BF16 MoE; sets MAGI2_MOE_INT8=0)")
    ap.add_argument("--no-pipe-a2a", action="store_true", help="Disable Track A pipelined A2A (sets MAGI2_PIPE_A2A=0 before DiT load)")
    ap.add_argument("--cache-mode", default="Off", choices=["Off", "Fast", "Turbo"])
    ap.add_argument("--decode-tile-size", type=int, default=0, help="0 = full frame with OOM auto-tiling fallback")
    ap.add_argument("--no-fused-mhc", action="store_true", help="Disable fused SM80 Triton mHC/RoPE kernels")
    ap.add_argument("--no-enhance", action="store_true", help="Skip LLM prompt enhancement (use raw prompt as given)")
    ap.add_argument("--pe-base-url", default="", help="OpenAI/LiteLLM base URL for prompt enhancement (default: env MAGI2_PE_BASE_URL)")
    ap.add_argument("--pe-api-key", default="", help="API key for prompt enhancement (default: env MAGI2_PE_API_KEY)")
    ap.add_argument("--pe-model", default="", help="Model name for prompt enhancement (default: env MAGI2_PE_MODEL or deepseek-v4.1-flash)")
    ap.add_argument("--pe-reasoning-effort", default="", help="none, low (default), medium, high, or default")
    ap.add_argument("--pe-timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Timeout in seconds for each PE API request")
    ap.add_argument("--save-enhanced-prompt", action="store_true", help="Save enhanced Markdown prompt alongside output mp4")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if args.no_pipe_a2a:
        os.environ["MAGI2_PIPE_A2A"] = "0"
    if args.no_moe_int8:
        os.environ["MAGI2_MOE_INT8"] = "0"
    if args.attention_backend is None:
        args.attention_backend = "Sage H8" if sm80_ext.sm80_sage_attn_enabled() else "Flash H8"

    setup_import_paths(args.magi2_dir, args.comfy_dir, enable_fused_mhc=not args.no_fused_mhc)

    from inference.common.magi2_config import load_config
    from inference.infra import parallel
    from inference.model.ear_vae import AudioVAE
    from inference.model.turbo_vaed import get_turbo_vaed
    from inference.pipeline.data_proxy import References, Sequence
    from inference.pipeline.pipeline import _shift, latent_lengths, sample_noise, tail_frames

    device = parallel.init_distributed()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    _pin_rank_to_local_numa(local_rank)

    ws = parallel.world_size()
    jobs = _resolve_jobs(args)
    if not jobs:
        if parallel.is_main():
            print("[magi2-4gpu] No jobs to run (all skipped).", flush=True)
        return 0

    moe_int8_arg = False if args.no_moe_int8 else (True if args.moe_int8 else None)
    moe_int8_eff = (not args.no_moe_int8) and (bool(args.moe_int8) or sm80_ext.sm80_moe_int8_enabled()) and sm80_ext.sm80_cpp_enabled()
    pipe_a2a_eff = sm80_ext.sm80_pipe_a2a_enabled() and sm80_ext.sm80_cpp_enabled()
    if parallel.is_main():
        _, pe_url, pe_mdl, pe_eff = resolve_pe_config(
            api_key=args.pe_api_key,
            base_url=args.pe_base_url,
            model=args.pe_model,
            reasoning_effort=args.pe_reasoning_effort,
        )
        pe_desc = "off" if args.no_enhance else f"{pe_mdl}(effort={pe_eff})@{pe_url}"
        dense_warmup = ""
        if args.attention_backend in ("Sol Sparse", "Sage H8"):
            dense_warmup = (
                f"(dense_warmup={args.sage_dense_steps})"
                if args.attention_backend == "Sage H8"
                else f"(dense_warmup={args.sol_dense_steps})"
            )
        print(
            f"[magi2-4gpu] world_size={ws} | device={torch.cuda.get_device_name(device)} | jobs={len(jobs)} | "
            f"attn={args.attention_backend}{dense_warmup} | "
            f"linear={args.linear_mode} | cache={args.cache_mode} | fused_mhc={not args.no_fused_mhc} | "
            f"moe_int8={moe_int8_eff} | pipe_a2a={pipe_a2a_eff} | pe={pe_desc}",
            flush=True,
        )

    models_root = Path(args.models_root).expanduser().resolve()
    os.environ["MAGI2_CKPT_ROOT"] = str(models_root)
    cfg = load_config(str(Path(args.magi2_dir) / "configs" / "magi2.json"))
    ec = cfg.evaluation_config

    t_total = time.time()
    # Stage 1: Rank 0 encodes ALL jobs before DiT load
    conds = None
    if parallel.is_main():
        conds = _encode_all_conditions_rank0(
            jobs,
            qwen_w4a8_path=Path(args.qwen_w4a8),
            tokenizer_dir=models_root / "text_encoder",
            vae_path=models_root / "vae" / "Wan2.2_VAE.pth",
            ear_vae_dir=models_root / "ear_vae",
            audio_stats_path=models_root / "audio_latent_stats.safetensors",
            comfy_dir=Path(args.comfy_dir),
            device=device,
            pe_api_key=args.pe_api_key,
            pe_base_url=args.pe_base_url,
            pe_model=args.pe_model,
            pe_reasoning_effort=args.pe_reasoning_effort,
            pe_timeout=args.pe_timeout,
            save_enhanced_prompt=args.save_enhanced_prompt,
        )
    conds = parallel.broadcast_object(conds)

    # Estimate max token count across batch to pick resident layers once
    max_valid = 0
    job_grids = []
    for job, cond in zip(jobs, conds):
        T, A = latent_lengths(job["seconds"], job["fps"], ec.vae_stride[0])
        grid = (T, job["height"] // ec.vae_stride[1], job["width"] // ec.vae_stride[2])
        est_valid = (
            grid[0] * grid[1] * grid[2]
            + A
            + cond["text"].shape[0]
            + sum(a.shape[0] for a in cond["ref_audios"])
            + sum(i.shape[1] * i.shape[2] * i.shape[3] for i in cond["ref_images"])
            + sum(v.shape[1] * v.shape[2] * v.shape[3] for v in cond["ref_videos"])
        )
        max_valid = max(max_valid, est_valid)
        job_grids.append((T, A, grid))

    if args.resident_moe_layers == "auto":
        res_layers = _auto_resident_layers(max_valid, moe_int8=moe_int8_eff, cache_mode=args.cache_mode)
    else:
        res_layers = max(0, min(36, int(args.resident_moe_layers)))

    # Stage 2: Load W4A8 DiT ONCE across all 4 GPUs in parallel
    holder = DistributedW4A8Magi2.load(
        cfg.arch_config,
        sharded_dir=args.sharded_dir,
        comfy_dir=args.comfy_dir,
        device=device,
        resident_moe_layers=res_layers,
        experts_per_batch=args.experts_per_batch,
        token_chunk=args.token_chunk,
        linear_mode=args.linear_mode,
        cache_mode=args.cache_mode,
        total_steps=args.steps,
        moe_int8=moe_int8_arg,
    )

    _, attn_mod, _, _ = _import_comfy_backend(args.comfy_dir)

    # Stage 3: Denoise all jobs back-to-back, saving CPU latents for decode
    # Multi-clip batches distribute decode across all ranks (latents are replicated after seq.forward).
    parallel_decode = len(jobs) > 1 and ws > 1
    decoded_inputs: list[tuple[dict, torch.Tensor, torch.Tensor, float]] = []
    my_decoded_inputs: list[tuple[dict, torch.Tensor, torch.Tensor, float]] = []
    for j_idx, (job, cond, (T, A, grid)) in enumerate(zip(jobs, conds, job_grids)):
        holder.reset_cache(total_steps=job["steps"])

        def _to_dev(ts: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t.to(device) for t in ts]

        refs = References(
            audios=_to_dev(cond["ref_audios"]),
            images=_to_dev(cond["ref_images"]),
            videos=_to_dev(cond["ref_videos"]),
            audio_parents=cond["audio_parents"],
        )
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=job["fps"],
            stride=ec.vae_stride[0],
            audio_len=A,
            text=cond["text"].to(device),
            refs=refs,
            device=device,
        )
        if parallel.is_main():
            print(
                f"[magi2-4gpu] [{j_idx + 1}/{len(jobs)} {job['name']}] {job['width']}x{job['height']} @ "
                f"{job['fps']:g}fps ({job['seconds']:g}s -> valid={seq.valid} tokens), seed={job['seed']}, steps={job['steps']}",
                flush=True,
            )

        torch.cuda.reset_peak_memory_stats(device)
        t_denoise = time.time()
        video = sample_noise((1, ec.z_dim, *grid), seed=job["seed"], stream="base_video", device=device)[0]
        audio = sample_noise((1, A, 64), seed=job["seed"], stream="base_audio", device=device)[0]
        first_frame = None if cond["first_frame"] is None else cond["first_frame"].to(device)

        schedule = torch.linspace(1.0, 0.0, job["steps"] + 1, dtype=torch.float32)
        video_ts = _shift(schedule, ec.shift)
        audio_ts = _shift(schedule, ec.audio_shift)

        def hold(x: torch.Tensor) -> torch.Tensor:
            return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

        with torch.no_grad():
            for i in range(job["steps"]):
                ts0 = time.time()
                # Hybrid Sol Sparse / Sage H8: keep leading dense_steps in exact Flash H8 to protect speech & layout
                if args.attention_backend == "Sol Sparse" and i < args.sol_dense_steps:
                    step_attn = "Flash H8"
                elif args.attention_backend == "Sage H8" and i < args.sage_dense_steps:
                    step_attn = "Flash H8"
                else:
                    step_attn = args.attention_backend
                tok = attn_mod.backend.set(step_attn)
                try:
                    video = hold(video)
                    video_t = video_ts[i].repeat(T)
                    if first_frame is not None:
                        video_t[0] = 0
                    v_video, v_audio = seq.forward(holder.model, video, video_t, audio, audio_t=float(audio_ts[i]))
                    video = hold(video - v_video * (video_ts[i] - video_ts[i + 1]).to(video.device))
                    audio = audio - v_audio * (audio_ts[i] - audio_ts[i + 1]).to(audio.device)
                finally:
                    attn_mod.backend.reset(tok)
                torch.cuda.synchronize(device)
                if parallel.is_main():
                    pk = torch.cuda.max_memory_allocated(device) / (1024**3)
                    print(
                        f"[magi2-4gpu]   Step {i + 1:02d}/{job['steps']:02d} [{step_attn}] {time.time() - ts0:.2f}s | peak_vram={pk:.2f} GiB",
                        flush=True,
                    )

        denoise_s = time.time() - t_denoise
        if parallel_decode:
            if j_idx % ws == parallel.rank():
                my_decoded_inputs.append((job, video.detach().cpu(), audio.detach().cpu(), denoise_s))
        elif parallel.is_main():
            decoded_inputs.append((job, video.detach().cpu(), audio.detach().cpu(), denoise_s))
        del seq, video, audio, refs, first_frame
        torch.cuda.empty_cache()

    # Release DiT across all ranks so Rank 0 has full 79 GiB VRAM for fast decoding
    holder.release()
    del holder
    gc.collect()
    torch.cuda.empty_cache()
    parallel.barrier()
    # Tear down NCCL BEFORE uneven Stage 4 decode; torchrun cleanly joins all worker exits.
    if dist.is_initialized():
        dist.destroy_process_group()

    # Stage 4: Decode assigned clips with TurboVAED + EAR_VAE (Rank 0 only for single clip,
    # all ranks in parallel for multi-clip batches)
    decode_items = my_decoded_inputs if parallel_decode else decoded_inputs
    if decode_items:
        t_dec = time.time()
        turbo_vae = get_turbo_vaed(str(models_root / "turbo_vae"), device, torch.bfloat16)
        frames_list: list[np.ndarray] = []
        try:
            for job, video_cpu, _, _ in decode_items:
                frames_list.append(
                    _decode_video_tiled_or_full(
                        turbo_vae, video_cpu, tail_frames(job["fps"]), device, tile_size=args.decode_tile_size
                    )
                )
        finally:
            del turbo_vae
            gc.collect()
            torch.cuda.empty_cache()

        audio_vae = AudioVAE(str(models_root / "ear_vae"), str(models_root / "audio_latent_stats.safetensors"), device)
        try:
            sr = audio_vae.sample_rate
            for (job, _, audio_cpu, denoise_s), frames_u8 in zip(decode_items, frames_list):
                wav = audio_vae.decode(audio_cpu.to(device)).T.float().cpu().numpy()
                out_p = Path(job["output"]).expanduser().resolve()
                _save_mp4(frames_u8, wav, job["fps"], sr, out_p)
                print(
                    f"[magi2-4gpu] DONE [{job['name']}] -> {out_p} | denoise={denoise_s:.1f}s | "
                    f"frames={frames_u8.shape} | audio={wav.shape}@{sr}Hz",
                    flush=True,
                )
        finally:
            del audio_vae
            gc.collect()
            torch.cuda.empty_cache()

        print(
            f"[magi2-4gpu] Rank {parallel.rank()} finished {len(decode_items)} clip(s) | "
            f"decode={time.time() - t_dec:.1f}s | wall_total={time.time() - t_total:.1f}s",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
