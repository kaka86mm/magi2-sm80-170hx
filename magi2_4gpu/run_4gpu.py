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
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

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
from magi2_4gpu.cond_cache import ConditionCache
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

# v0.7 frozen cross-worker preset table (Worker 1 / Worker 3 contract).
PRESETS: dict[str, dict[str, Any]] = {
    "quality": {
        "steps": 16,
        "sage_sparse": False,
        "a2a_fp8_mixed": "off",
        "sage_mask_reuse": False,
        "sage_layer_schedule": False,
        "sage_dense_steps": 2,
        "cache_mode": "Off",
    },
    "balanced": {
        "steps": 16,
        "sage_sparse": True,
        "sage_top_p": 0.92,
        "a2a_fp8_mixed": "h2s",
        "sage_mask_reuse": True,
        "sage_layer_schedule": False,
        "sage_dense_steps": 2,
        "cache_mode": "Taylor",
    },
    "fast": {
        "steps": 16,
        "sage_sparse": True,
        "sage_top_p": 0.92,
        "a2a_fp8_mixed": "h2s",
        "sage_mask_reuse": True,
        "sage_layer_schedule": True,
        "sage_dense_steps": 2,
        "cache_mode": "Taylor",
    },
    "turbo": {
        "steps": 16,
        "sage_sparse": True,
        "sage_top_p": 0.92,
        "a2a_fp8_mixed": "all",
        "sage_mask_reuse": True,
        "sage_layer_schedule": True,
        "sage_dense_steps": 1,
        "cache_mode": "TaylorTurbo",
    },
    "draft": {
        "resolution": "540p",
        "steps": 12,
        "sage_sparse": True,
        "sage_top_p": 0.92,
        "a2a_fp8_mixed": "h2s",
        "sage_mask_reuse": True,
        "sage_layer_schedule": True,
        "sage_dense_steps": 1,
        "cache_mode": "Taylor",
    },
}

_PRESET_CLI_DESTS: dict[str, str] = {
    "--preset": "preset",
    "--cache-mode": "cache_mode",
    "--sage-sparse": "sage_sparse",
    "--no-sage-sparse": "sage_sparse",
    "--sage-top-p": "sage_top_p",
    "--sage-dense-steps": "sage_dense_steps",
    "--a2a-fp8-mixed": "a2a_fp8_mixed",
    "--no-a2a-fp8-mixed": "a2a_fp8_mixed",
    "--sage-mask-reuse": "sage_mask_reuse",
    "--no-sage-mask-reuse": "sage_mask_reuse",
    "--sage-layer-schedule": "sage_layer_schedule",
    "--no-sage-layer-schedule": "sage_layer_schedule",
    "--resolution": "resolution",
    "--steps": "steps",
}

# Long options that consume the following argv token as their value.
_PRESET_VALUE_OPTS: set[str] = {
    "--sharded-dir", "--qwen-w4a8", "--models-root", "--magi2-dir", "--comfy-dir",
    "--prompt", "--prompt-file", "--image", "--reference-groups", "--samples",
    "--resolution", "--aspect-ratio", "--width", "--height", "--fps", "--seconds",
    "--steps", "--seed", "--resident-moe-layers", "--experts-per-batch",
    "--token-chunk", "--linear-mode", "--attention-backend", "--sol-dense-steps",
    "--sage-dense-steps", "--cache-mode", "--decode-tile-size", "--pe-base-url",
    "--pe-api-key", "--pe-model", "--pe-reasoning-effort", "--pe-timeout",
    "--sage-top-p", "--sage-local-radius", "--a2a-i8", "--a2a-fp8-mixed",
    "--sage-mask-reuse-interval", "--sage-mask-reuse-start", "--serve-queue",
    "--output", "--preset", "--cond-cache-dir", "--cond-cache-max-gb", "--idle-unload-sec", "--idle-exit-sec",
}


def _is_value_opt(opt: str) -> bool:
    if opt in _PRESET_VALUE_OPTS:
        return True
    matches = {o for o in _PRESET_VALUE_OPTS if o.startswith(opt)}
    return len(matches) == 1


def _explicit_cli_dests(argv: Optional[list[str]] = None) -> set[str]:
    """Return argparse dests explicitly present on the command line (supports abbreviations)."""
    if argv is None:
        argv = sys.argv[1:]
    explicit: set[str] = set()
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            break
        if not tok.startswith("--"):
            i += 1
            continue
        opt, eq, _ = tok.partition("=")
        is_value_opt = (not eq) and _is_value_opt(opt)
        if opt in _PRESET_CLI_DESTS:
            explicit.add(_PRESET_CLI_DESTS[opt])
        else:
            matches = {dest for o, dest in _PRESET_CLI_DESTS.items() if o.startswith(opt)}
            if len(matches) == 1:
                explicit.add(next(iter(matches)))
        i += 2 if is_value_opt else 1
    return explicit


def apply_preset_to_args(args, argv: Optional[list[str]] = None):
    """Apply a named preset to args; explicit CLI flags always take precedence."""
    preset = getattr(args, "preset", None)
    if preset not in PRESETS:
        return args
    explicit = _explicit_cli_dests(argv)
    cfg = dict(PRESETS[preset])
    if preset == "quality" and "cache_mode" not in explicit:
        cfg["cache_mode"] = "Fast" if getattr(args, "resolution", "540p") == "720p" else "Off"
    for key, value in cfg.items():
        if key in explicit:
            continue
        setattr(args, key, value)
        if key == "sage_layer_schedule":
            args.no_sage_layer_schedule = not bool(value)
    if getattr(args, "no_sage_sparse", False):
        args.sage_sparse = False
    if getattr(args, "no_sage_mask_reuse", False):
        args.sage_mask_reuse = False
    if getattr(args, "no_sage_layer_schedule", False):
        args.sage_layer_schedule = False
        args.no_sage_layer_schedule = True
    elif "sage_layer_schedule" in explicit:
        args.no_sage_layer_schedule = not bool(getattr(args, "sage_layer_schedule", False))
    return args


class JobCancelledError(Exception):
    """Raised cleanly on all ranks when a serve-queue cancel sentinel is seen."""


_VALID_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _atomic_write_json(path: Path, obj: dict) -> Path:
    """Atomically write JSON via a unique temp file -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _load_json_dict(path: Path) -> dict:
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {}


def _merge_job_status(status_path: Path, updates: dict) -> dict:
    """Merge updates into an existing status JSON dict, preserving job metadata."""
    status_path = Path(status_path)
    existing = _load_json_dict(status_path)
    merged = dict(existing)
    upd = dict(updates or {})
    if "cache_hits" in upd or "hit_count" in upd:
        hits = int(upd.get("cache_hits", upd.get("hit_count", 0)))
        upd["cache_hits"] = hits
        upd["hit_count"] = hits
    if "hit_steps" in upd:
        upd["hit_steps"] = list(upd["hit_steps"] or [])
    merged.update(upd)
    if "cache_hits" in merged or "hit_count" in merged:
        hits = int(merged.get("cache_hits", merged.get("hit_count", 0)))
        merged["cache_hits"] = hits
        merged["hit_count"] = hits
    if "hit_steps" in merged:
        merged["hit_steps"] = list(merged["hit_steps"] or [])
    merged["updated_at"] = time.time()
    _atomic_write_json(status_path, merged)
    return merged


def _new_job_status(
    job_id: str,
    item: dict,
    job: dict,
    args,
    preset: str,
    cache_mode: str,
    created_at: float,
) -> dict:
    prompt = str(job.get("prompt") or item.get("prompt") or "")
    return {
        "job_id": job_id,
        "name": str(job.get("name") or item.get("name") or job_id),
        "state": "queued",
        "preset": preset,
        "cache_mode": cache_mode,
        "resolution": str(
            job.get("resolution")
            or item.get("resolution")
            or getattr(args, "resolution", "540p")
        ),
        "prompt": prompt,
        "prompt_summary": prompt[:160],
        "aspect_ratio": str(
            item.get("aspect_ratio")
            or job.get("aspect_ratio")
            or getattr(args, "aspect_ratio", "16:9")
        ),
        "seconds": float(job.get("seconds", getattr(args, "seconds", 5.0))),
        "fps": float(job.get("fps", getattr(args, "fps", 12.5))),
        "seed": int(job.get("seed", getattr(args, "seed", 42))),
        "enhance": bool(job.get("enhance", not getattr(args, "no_enhance", False))),
        "upload_id": str(item.get("upload_id") or job.get("upload_id") or ""),
        "has_image": bool(
            item.get("has_image", bool(job.get("image") or item.get("image")))
        ),
        "filename": str(item.get("filename") or job.get("filename") or ""),
        "width": int(job["width"]),
        "height": int(job["height"]),
        "steps": int(job["steps"]),
        "step": 0,
        "step_s": 0.0,
        "eta_s": 0.0,
        "is_hit": False,
        "cache_hits": 0,
        "hit_count": 0,
        "hit_steps": [],
        "peak_vram_gib": 0.0,
        "cond_cache_hit": False,
        "denoise_s": 0.0,
        "decode_s": 0.0,
        "wall_s": 0.0,
        "output_file": "",
        "meta_file": "",
        "error": "",
        "created_at": float(created_at),
        "updated_at": float(created_at),
    }


def _write_job_meta(
    out_p: Path,
    *,
    job: dict,
    args,
    preset: str = "",
    cache_mode: str = "",
    denoise_s: float = 0.0,
    decode_s: float = 0.0,
    wall_s: float = 0.0,
    peak_vram_gib: float = 0.0,
    cache_hits: int = 0,
    hit_steps: Optional[list[int]] = None,
    cond_cache_hit: bool = False,
    job_id: str = "",
    created_at: float = 0.0,
) -> Path:
    """Atomically write <output>.meta.json sidecar (v0.7 Track G4)."""
    out_p = Path(out_p)
    meta_p = Path(f"{out_p}.meta.json")
    meta = {
        "version": "v0.7.0",
        "job_id": job_id or str(job.get("job_id") or out_p.stem),
        "name": str(job.get("name") or out_p.stem),
        "preset": preset or str(getattr(args, "preset", None) or "custom"),
        "cache_mode": cache_mode or str(getattr(args, "cache_mode", "Off")),
        "resolution": str(job.get("resolution") or getattr(args, "resolution", "540p")),
        "width": int(job["width"]),
        "height": int(job["height"]),
        "fps": float(job["fps"]),
        "seconds": float(job["seconds"]),
        "steps": int(job["steps"]),
        "seed": int(job["seed"]),
        "denoise_s": round(float(denoise_s), 3),
        "decode_s": round(float(decode_s), 3),
        "wall_s": round(float(wall_s), 3),
        "peak_vram_gib": round(float(peak_vram_gib), 3),
        "cache_hits": int(cache_hits),
        "hit_steps": list(hit_steps or []),
        "cond_cache_hit": bool(cond_cache_hit),
        "output": str(out_p),
        "created_at": float(created_at),
    }
    return _atomic_write_json(meta_p, meta)


_JOB_OVERRIDE_ENV_KEYS = (
    "MAGI2_SAGE_SPARSE",
    "MAGI2_SAGE_TOP_P",
    "MAGI2_A2A_FP8_MIXED",
    "MAGI2_SAGE_MASK_REUSE",
    "MAGI2_SAGE_LAYER_SCHEDULE",
)


def _set_holder_cache_mode(holder, mode: str) -> None:
    if holder is None:
        return
    setter = getattr(holder, "set_cache_mode", None)
    if callable(setter):
        setter(mode)
        return
    setattr(holder, "cache_mode", mode)


@contextmanager
def _apply_job_runtime_overrides(holder, item: dict, base_args):
    """Apply per-job preset/flag overrides and restore env + holder.cache_mode in finally."""
    saved_env = {k: os.environ.get(k) for k in _JOB_OVERRIDE_ENV_KEYS}
    saved_cache_mode = getattr(holder, "cache_mode", None) if holder is not None else None
    item = dict(item) if isinstance(item, dict) else {}
    eff_item = dict(item)
    base_resolution = str(getattr(base_args, "resolution", "540p"))
    base_steps = int(getattr(base_args, "steps", 16))
    eff: dict[str, Any] = {
        "preset": str(getattr(base_args, "preset", None) or "custom"),
        "cache_mode": str(getattr(base_args, "cache_mode", "Off")),
        "sage_dense_steps": int(getattr(base_args, "sage_dense_steps", 2)),
        "resolution": str(item.get("resolution") or base_resolution),
        "steps": int(item.get("steps") if item.get("steps") is not None else base_steps),
        "item": eff_item,
    }
    try:
        merged: dict[str, Any] = {}
        preset = item.get("preset")
        if preset in PRESETS:
            merged.update(PRESETS[preset])
            eff["preset"] = str(preset)
            if not eff_item.get("resolution"):
                eff_item["resolution"] = str(PRESETS[preset].get("resolution", base_resolution))
            if eff_item.get("steps") is None:
                eff_item["steps"] = int(PRESETS[preset].get("steps", base_steps))
        else:
            if not eff_item.get("resolution"):
                eff_item["resolution"] = base_resolution
            if eff_item.get("steps") is None:
                eff_item["steps"] = base_steps
        for k in (
            "cache_mode", "sage_sparse", "sage_top_p", "sage_dense_steps",
            "a2a_fp8_mixed", "sage_mask_reuse", "sage_layer_schedule",
        ):
            if k in item and item[k] is not None:
                merged[k] = item[k]
        if "sage_sparse" in merged:
            os.environ["MAGI2_SAGE_SPARSE"] = "1" if _env_bool(merged["sage_sparse"]) else "0"
        if "sage_top_p" in merged:
            os.environ["MAGI2_SAGE_TOP_P"] = str(merged["sage_top_p"])
        if "a2a_fp8_mixed" in merged:
            os.environ["MAGI2_A2A_FP8_MIXED"] = str(merged["a2a_fp8_mixed"])
        if "sage_mask_reuse" in merged:
            os.environ["MAGI2_SAGE_MASK_REUSE"] = "1" if _env_bool(merged["sage_mask_reuse"]) else "0"
        if "sage_layer_schedule" in merged:
            os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "1" if _env_bool(merged["sage_layer_schedule"]) else "0"
        if "sage_dense_steps" in merged:
            eff["sage_dense_steps"] = int(merged["sage_dense_steps"])
        eff["resolution"] = str(eff_item.get("resolution", base_resolution))
        eff["steps"] = int(eff_item.get("steps", base_steps))
        if "cache_mode" in merged:
            eff["cache_mode"] = str(merged["cache_mode"])
        # Mirror apply_preset_to_args quality@720p -> Fast cache rule per job.
        if eff["preset"] == "quality" and item.get("cache_mode") is None:
            eff["cache_mode"] = "Fast" if eff["resolution"] == "720p" else "Off"
        if holder is not None and eff["cache_mode"] != saved_cache_mode:
            _set_holder_cache_mode(holder, eff["cache_mode"])
        yield eff
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if saved_cache_mode is not None:
            _set_holder_cache_mode(holder, saved_cache_mode)


def _check_cancelled_all_ranks(parallel, cancel_check) -> bool:
    """Evaluate cancel sentinel on Rank 0 and broadcast the decision to all ranks."""
    cancel_now = bool(cancel_check()) if (parallel.is_main() and cancel_check is not None) else False
    return bool(parallel.broadcast_object(cancel_now))


def _env_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() not in ("0", "", "false", "no", "off")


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


_VALID_FFMPEG_PRESETS = {
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
}


def _resolve_ffmpeg_preset() -> str:
    preset = os.environ.get("MAGI2_FFMPEG_PRESET", "veryfast").strip().lower() or "veryfast"
    if preset not in _VALID_FFMPEG_PRESETS:
        raise ValueError(
            f"Invalid MAGI2_FFMPEG_PRESET={preset!r}; expected one of {sorted(_VALID_FFMPEG_PRESETS)}"
        )
    return preset


def _save_mp4(frames_u8: np.ndarray, audio_f32: np.ndarray, fps: float, sample_rate: int, out_path: Path) -> None:
    preset = _resolve_ffmpeg_preset()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.mp4")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name
    try:
        sf.write(wav_path, audio_f32, sample_rate)
        _, h, w, _ = frames_u8.shape
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "pipe:0",
            "-i", wav_path,
            "-c:v", "libx264", "-preset", preset, "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(tmp_mp4),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            stdin = proc.stdin
            assert stdin is not None
            pipe_broken = False
            try:
                for frame in frames_u8:
                    if not frame.flags.c_contiguous:
                        frame = np.ascontiguousarray(frame)
                    stdin.write(memoryview(frame).cast("B"))
            except BrokenPipeError:
                pipe_broken = True
            except BaseException:
                try:
                    stdin.close()
                except OSError:
                    pass
                proc.terminate()
                raise
            try:
                stdin.close()
            except BrokenPipeError:
                pipe_broken = True
            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
            if pipe_broken:
                raise BrokenPipeError("ffmpeg closed stdin unexpectedly before all frames were written")
        os.replace(tmp_mp4, out_path)
    except BaseException:
        tmp_mp4.unlink(missing_ok=True)
        raise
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


@torch.no_grad()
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
                chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).contiguous().cpu())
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
            return frames.contiguous().numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
    raise RuntimeError("TurboVAED decode ran out of memory even at tile_size=128")


@torch.no_grad()
def _decode_strip_raw(
    turbo_vae,
    latent: torch.Tensor,
    device: torch.device,
    tail: int,
    tile_size: int = 0,
) -> torch.Tensor:
    """Decode a latent strip [C, T, h, W] -> raw bfloat16 [3, F_out, h*16, W*16] on CPU (incl. tail frames)."""
    if tile_size <= 0:
        try:
            dec = turbo_vae.decode(latent[None].to(device, torch.bfloat16))[0].to(torch.bfloat16).cpu()
            if tail > 0:
                dec = torch.cat([dec, dec[:, -1:].repeat(1, tail, 1, 1)], dim=1)
            return dec
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            tile_size = 512

    _, T_lat, h_lat, w_lat = latent.shape
    stride_h = stride_w = 16
    h_out, w_out = h_lat * stride_h, w_lat * stride_w
    for ts in sorted({tile_size, 256, 128}, reverse=True):
        if ts > tile_size:
            continue
        t_lat = max(4, ts // stride_h)
        ov_lat = max(2, t_lat // 4)
        step_lat = max(1, t_lat - ov_lat)
        y_spans = _tile_spans(h_lat, t_lat, step_lat)
        x_spans = _tile_spans(w_lat, t_lat, step_lat)
        try:
            acc = None
            wsum = None
            for y0, y1 in y_spans:
                for x0, x1 in x_spans:
                    sub = latent[:, :, y0:y1, x0:x1]
                    dec = turbo_vae.decode(sub[None].to(device, torch.bfloat16))[0].float().cpu()
                    _, F_out, th, tw = dec.shape
                    if acc is None:
                        acc = torch.zeros((3, F_out, h_out, w_out), dtype=torch.float32)
                        wsum = torch.zeros((1, 1, h_out, w_out), dtype=torch.float32)
                    wy = torch.ones(th, dtype=torch.float32)
                    wx = torch.ones(tw, dtype=torch.float32)
                    ov_y = min(ov_lat * stride_h, th // 2)
                    ov_x = min(ov_lat * stride_w, tw // 2)
                    if y0 > 0 and ov_y > 0:
                        wy[:ov_y] = torch.linspace(0.0, 1.0, ov_y)
                    if y1 < h_lat and ov_y > 0:
                        wy[-ov_y:] = torch.linspace(1.0, 0.0, ov_y)
                    if x0 > 0 and ov_x > 0:
                        wx[:ov_x] = torch.linspace(0.0, 1.0, ov_x)
                    if x1 < w_lat and ov_x > 0:
                        wx[-ov_x:] = torch.linspace(1.0, 0.0, ov_x)
                    w2d = (wy[:, None] * wx[None, :])[None, None]
                    py0, py1 = y0 * stride_h, y1 * stride_h
                    px0, px1 = x0 * stride_w, x1 * stride_w
                    acc[:, :, py0:py1, px0:px1] += dec * w2d
                    wsum[:, :, py0:py1, px0:px1] += w2d
                    del dec
            out = (acc / wsum.clamp(min=1e-6)).to(torch.bfloat16)
            if tail > 0:
                out = torch.cat([out, out[:, -1:].repeat(1, tail, 1, 1)], dim=1)
            return out
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
    raise RuntimeError("TurboVAED strip decode ran out of memory even at tile_size=128")


_STRIP_MAGIC = b"M2ST"
_STRIP_HEADER_FMT = "<6i"
_STRIP_HEADER_BYTES = len(_STRIP_MAGIC) + struct.calcsize(_STRIP_HEADER_FMT)


def _strip_ipc_min_free_bytes(
    F_out: int, H_out: int, W_out: int, ws: int, ov_lat: int
) -> int:
    est_bytes = 3 * int(F_out) * (int(H_out) + (int(ws) - 1) * int(ov_lat) * 16) * int(W_out) * 2
    return int(est_bytes * 1.25) + 256 * 1024 ** 2


def _strip_ipc_min_free_for_latent(
    video_cpu: torch.Tensor, ws: int, temporal_stride: int, tail: int
) -> int:
    H_lat = int(video_cpu.shape[2])
    W_lat = int(video_cpu.shape[3])
    F_out = int(video_cpu.shape[1]) * int(temporal_stride) + int(tail)
    min_strip = max(1, H_lat // max(1, int(ws)))
    ov_lat = max(1, min(4, min_strip // 2))
    return _strip_ipc_min_free_bytes(F_out, H_lat * 16, W_lat * 16, int(ws), ov_lat)


def _strip_ipc_dir(out_p: Path, min_free_bytes: int = 1024 ** 3) -> Path:
    """Choose zero-disk /dev/shm for strip IPC when writable with enough free space; else disk fallback."""
    if os.environ.get("MAGI2_STRIP_SHM", "1").strip().lower() not in ("0", "false", "no", "off"):
        shm = Path("/dev/shm")
        try:
            if shm.is_dir() and os.access(str(shm), os.W_OK) and shutil.disk_usage(str(shm)).free >= min_free_bytes:
                return shm
        except OSError:
            pass
    return out_p.parent


def _strip_bin_name(strip_tag: str, rank: int) -> str:
    return f"magi2_dec_{strip_tag}_r{rank}.bin"


def _cleanup_strip_files(strip_dir: Path, strip_tag: str) -> None:
    """Remove all binary strip files (and atomic temp files) for this strip_tag."""
    for stale in Path(strip_dir).glob(f"magi2_dec_{strip_tag}_r*.bin*"):
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass


def _write_strip_bin(
    strip_path: Path,
    y0: int,
    y1: int,
    dec_strip: torch.Tensor,
    wy: torch.Tensor,
) -> Path:
    """Atomically write binary strip: M2ST magic + <6i header> + float32 wy + raw bfloat16 [C,F_out,th,tw]."""
    dec_bf = dec_strip.detach().to(torch.bfloat16).cpu().contiguous()
    if dec_bf.ndim != 4:
        raise ValueError(f"dec_strip must be 4-D [C,F_out,th,tw], got {tuple(dec_bf.shape)}")
    C, F_out, th, tw = (int(x) for x in dec_bf.shape)
    wy_f32 = wy.detach().to(torch.float32).cpu().contiguous()
    if wy_f32.numel() != th:
        raise ValueError(f"wy length {wy_f32.numel()} != th {th}")
    strip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = strip_path.parent / f"{strip_path.name}.tmp"
    header = _STRIP_MAGIC + struct.pack(_STRIP_HEADER_FMT, int(y0), int(y1), C, F_out, th, tw)
    try:
        with open(tmp_path, "wb") as f:
            f.write(header)
            wy_f32.numpy().tofile(f)
            dec_bf.view(torch.uint16).numpy().tofile(f)
        os.replace(tmp_path, strip_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return strip_path


def _read_strip_bin(strip_path: Path) -> tuple[int, int, torch.Tensor, torch.Tensor]:
    """Read binary strip written by `_write_strip_bin`; returns (y0, y1, bfloat16 dec [C,F,th,tw], wy)."""
    with open(strip_path, "rb") as f:
        magic = f.read(len(_STRIP_MAGIC))
        if magic != _STRIP_MAGIC:
            raise RuntimeError(f"Invalid strip magic in {strip_path}: {magic!r}")
        header = f.read(struct.calcsize(_STRIP_HEADER_FMT))
        if len(header) < struct.calcsize(_STRIP_HEADER_FMT):
            raise RuntimeError(f"Truncated strip header in {strip_path}")
        y0, y1, C, F_out, th, tw = struct.unpack(_STRIP_HEADER_FMT, header)
        if y0 < 0 or y1 <= y0:
            raise RuntimeError(f"Invalid strip row bounds in {strip_path}: y0={y0}, y1={y1}")
        if C != 3:
            raise RuntimeError(f"Invalid strip channels in {strip_path}: C={C}")
        if F_out <= 0:
            raise RuntimeError(f"Invalid strip F_out in {strip_path}: F_out={F_out}")
        if th != (y1 - y0) * 16:
            raise RuntimeError(
                f"Invalid strip height in {strip_path}: th={th} != (y1-y0)*16={(y1 - y0) * 16}"
            )
        if tw <= 0:
            raise RuntimeError(f"Invalid strip width in {strip_path}: tw={tw}")
        expected_bytes = _STRIP_HEADER_BYTES + th * 4 + C * F_out * th * tw * 2
        actual_bytes = os.fstat(f.fileno()).st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Strip size mismatch in {strip_path}: file has {actual_bytes} bytes, "
                f"expected {expected_bytes} (C={C}, F_out={F_out}, th={th}, tw={tw})"
            )
        wy_np = np.fromfile(f, dtype=np.float32, count=th)
        dec_u16_np = np.fromfile(f, dtype=np.uint16, count=C * F_out * th * tw)
        extra = f.read(1)
    if wy_np.size != th:
        raise RuntimeError(f"Truncated wy payload in {strip_path}: {wy_np.size} != {th}")
    if dec_u16_np.size != C * F_out * th * tw:
        raise RuntimeError(
            f"Truncated bf16 payload in {strip_path}: {dec_u16_np.size} != {C * F_out * th * tw}"
        )
    if extra:
        raise RuntimeError(f"Trailing bytes after strip payload in {strip_path}")
    wy = torch.from_numpy(wy_np)
    dec = torch.from_numpy(dec_u16_np).view(torch.bfloat16).reshape(C, F_out, th, tw)
    return int(y0), int(y1), dec, wy


@torch.no_grad()
def _decode_rank_strip(
    turbo_vae,
    job: dict,
    video_cpu: torch.Tensor,
    device: torch.device,
    rank: int,
    ws: int,
    tail: int,
    tile_size: int,
    out_p: Path,
    strip_tag: str,
    strip_dir: Optional[Path] = None,
) -> Path:
    """Decode rank's overlapping horizontal latent strip, feather vertically, atomically save binary strip."""
    _, _, H_lat, W_lat = video_cpu.shape
    min_strip = max(1, H_lat // ws)
    ov_lat = max(1, min(4, min_strip // 2))
    bounds = [(r * H_lat) // ws for r in range(ws + 1)]
    # Consecutive strips overlap by exactly ov_lat rows so tail/head feather ramps coincide (partition of unity).
    y0 = max(0, bounds[rank] - ov_lat) if rank > 0 else 0
    y1 = bounds[rank + 1] if rank < ws - 1 else H_lat
    strip = video_cpu[:, :, y0:y1, :].contiguous()
    dec_strip = _decode_strip_raw(turbo_vae, strip, device, tail, tile_size=tile_size)
    th = (y1 - y0) * 16
    ov_px = min(ov_lat * 16, th // 2)
    wy = torch.ones(th, dtype=torch.float32)
    if y0 > 0 and ov_px > 0:
        wy[:ov_px] = torch.linspace(0.0, 1.0, ov_px)
    if y1 < H_lat and ov_px > 0:
        wy[-ov_px:] = torch.linspace(1.0, 0.0, ov_px)
    ipc_dir = Path(strip_dir) if strip_dir is not None else _strip_ipc_dir(
        out_p,
        min_free_bytes=_strip_ipc_min_free_bytes(
            int(dec_strip.shape[1]), H_lat * 16, W_lat * 16, ws, ov_lat
        ),
    )
    strip_path = ipc_dir / _strip_bin_name(strip_tag, rank)
    return _write_strip_bin(strip_path, y0, y1, dec_strip, wy)


@torch.no_grad()
def _blend_and_save_single_clip(
    job: dict,
    audio_cpu: torch.Tensor,
    ws: int,
    device: torch.device,
    models_root: Path,
    out_p: Path,
    denoise_s: float,
    strip_tag: str,
    strip_dir: Optional[Path] = None,
) -> None:
    """Rank 0: blend per-rank strips on CPU while AudioVAE decodes on GPU, write MP4, clean up."""
    from inference.model.ear_vae import AudioVAE

    ipc_dir = Path(strip_dir) if strip_dir is not None else _strip_ipc_dir(out_p)

    def _decode_audio_gpu() -> tuple[int, np.ndarray]:
        torch.cuda.set_device(device)
        with torch.no_grad():
            audio_vae = AudioVAE(
                str(models_root / "ear_vae"),
                str(models_root / "audio_latent_stats.safetensors"),
                device,
            )
            try:
                sr_l = audio_vae.sample_rate
                wav_l = audio_vae.decode(audio_cpu.to(device)).T.float().cpu().numpy()
                return sr_l, wav_l
            finally:
                try:
                    torch.cuda.synchronize(device)
                except Exception:
                    pass
                del audio_vae
                torch.cuda.empty_cache()

    try:
        # GPU AudioVAE decode runs concurrently while CPU threads read & feather-blend video strips.
        with ThreadPoolExecutor(max_workers=1) as ex:
            audio_fut = ex.submit(_decode_audio_gpu)

            # Header pass: discover global output geometry from compact 28-byte headers.
            meta: list[tuple[int, int, int, int, int, int]] = []
            for r in range(ws):
                p = ipc_dir / _strip_bin_name(strip_tag, r)
                if not p.is_file():
                    raise RuntimeError(f"Missing decoded strip file for rank {r} in {ipc_dir}")
                with open(p, "rb") as f:
                    magic = f.read(len(_STRIP_MAGIC))
                    if magic != _STRIP_MAGIC:
                        raise RuntimeError(f"Invalid strip magic for rank {r} in {ipc_dir}: {magic!r}")
                    header = f.read(struct.calcsize(_STRIP_HEADER_FMT))
                if len(header) < struct.calcsize(_STRIP_HEADER_FMT):
                    raise RuntimeError(f"Truncated strip header for rank {r} in {ipc_dir}")
                meta.append(struct.unpack(_STRIP_HEADER_FMT, header))
            H_lat = max(int(m[1]) for m in meta)
            C = int(meta[0][2])
            F_out = int(meta[0][3])
            tw = int(meta[0][5])
            if not (H_lat > 0 and C == 3 and F_out > 0 and tw > 0):
                raise RuntimeError(
                    f"Invalid strip metadata in {ipc_dir}: H_lat={H_lat}, C={C}, "
                    f"F_out={F_out}, tw={tw}"
                )
            H_out, W_out = H_lat * 16, tw
            acc = torch.zeros((C, F_out, H_out, W_out), dtype=torch.float32)
            wsum = torch.zeros((1, 1, H_out, W_out), dtype=torch.float32)

            # Streaming pass: only one strip's float32 slice lives at a time.
            for r in range(ws):
                y0, y1, dec_strip, wy = _read_strip_bin(ipc_dir / _strip_bin_name(strip_tag, r))
                if not (0 <= y0 < y1 <= H_lat):
                    raise RuntimeError(
                        f"Strip rank {r} row bounds invalid: y0={y0}, y1={y1}, H_lat={H_lat}"
                    )
                if tuple(dec_strip.shape) != (C, F_out, (y1 - y0) * 16, tw):
                    raise RuntimeError(
                        f"Strip rank {r} shape {tuple(dec_strip.shape)} mismatch expected "
                        f"{(C, F_out, (y1 - y0) * 16, tw)}"
                    )
                py0, py1 = y0 * 16, y1 * 16
                w = wy[None, None, :, None]
                acc[:, :, py0:py1, :] += dec_strip.float() * w
                wsum[:, :, py0:py1, :] += w
                del dec_strip, wy
            video = (acc / wsum.clamp(min=1e-6)).mul(0.5).add(0.5).clamp(0, 1).mul(255)
            frames_u8 = video.permute(1, 2, 3, 0).to(torch.uint8).contiguous().numpy()
            del acc, wsum, video

            sr, wav = audio_fut.result()
        gc.collect()
        _save_mp4(frames_u8, wav, job["fps"], sr, out_p)
        print(
            f"[magi2-4gpu] DONE [{job['name']}] -> {out_p} | denoise={denoise_s:.1f}s | "
            f"frames={frames_u8.shape} | audio={wav.shape}@{sr}Hz",
            flush=True,
        )
    finally:
        _cleanup_strip_files(ipc_dir, strip_tag)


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
    cond_cache: Optional[ConditionCache] = None,
) -> list[dict]:
    """Encode all jobs' text/image/ref conditions on Rank 0 BEFORE loading DiT (loads Qwen & VAEs once).

    With ``cond_cache``, each encoder is loaded ONLY when at least one job misses its
    content-addressed cache entry, and every returned cond carries ``_cond_cache_hit``.
    """
    t_cc = time.time()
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
    text_keys: list[Optional[str]] = [None] * len(jobs)
    image_keys: list[Optional[str]] = [None] * len(jobs)
    ref_image_keys: list[list[Optional[str]]] = [[] for _ in jobs]
    ref_video_keys: list[list[Optional[str]]] = [[] for _ in jobs]
    ref_audio_keys: list[list[Optional[str]]] = [[] for _ in jobs]
    text_feats: list[Optional[torch.Tensor]] = [None] * len(jobs)
    first_frames: list[Optional[torch.Tensor]] = [None] * len(jobs)
    ref_images_all: list[list[Optional[torch.Tensor]]] = [[] for _ in jobs]
    ref_videos_all: list[list[Optional[torch.Tensor]]] = [[] for _ in jobs]
    ref_audios_all: list[list[Optional[torch.Tensor]]] = [[] for _ in jobs]
    all_cached: list[bool] = [False] * len(jobs)
    cc = cond_cache
    for idx, job in enumerate(jobs):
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
        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        if cc is not None:
            text_keys[idx] = cc.text_key(
                qwen_w4a8_path,
                prompt_norm,
                job.get("reference_groups"),
                tokenizer_dir=tokenizer_dir,
            )
            text_feats[idx] = cc.get("text", text_keys[idx])
            if job["image"]:
                image_keys[idx] = cc.image_key(vae_path, job["image"], job["height"], job["width"])
                first_frames[idx] = cc.get("image", image_keys[idx])
            ref_image_keys[idx] = [cc.ref_media_key(vae_path, p, "ref_image") for p in images]
            ref_video_keys[idx] = [cc.ref_media_key(vae_path, p, "ref_video") for p in videos]
            ref_audio_keys[idx] = [
                cc.audio_key(
                    ear_vae_dir,
                    path,
                    "ref_audio",
                    extra=f"own={int(own)}",
                    audio_stats_path=audio_stats_path,
                )
                for path, own in zip(audios, own_track)
            ]
            ref_images_all[idx] = [cc.get("ref_image", k) for k in ref_image_keys[idx]]
            ref_videos_all[idx] = [cc.get("ref_video", k) for k in ref_video_keys[idx]]
            ref_audios_all[idx] = [cc.get("ref_audio", k) for k in ref_audio_keys[idx]]
            all_cached[idx] = (
                text_feats[idx] is not None
                and (not job["image"] or first_frames[idx] is not None)
                and all(x is not None for x in ref_images_all[idx] + ref_videos_all[idx] + ref_audios_all[idx])
            )
        else:
            ref_images_all[idx] = [None] * len(images)
            ref_videos_all[idx] = [None] * len(videos)
            ref_audios_all[idx] = [None] * len(audios)
        parsed_jobs.append((job, prompt_norm, groups, images, videos, audios, parents, own_track))

    need_text = any(t is None for t in text_feats)
    need_vae = any(
        (pj[0]["image"] and first_frames[idx] is None)
        or any(x is None for x in ref_images_all[idx] + ref_videos_all[idx])
        for idx, pj in enumerate(parsed_jobs)
    )
    need_audio_vae = any(any(x is None for x in ref_audios_all[idx]) for idx in range(len(jobs)))

    # 1. Text encode missing jobs in ONE Qwen3.5-27B W4A8 load (skipped entirely on full cache hit)
    if need_text:
        t0 = time.time()
        print(f"[magi2-4gpu] Rank 0 encoding {len(jobs)} prompt(s) with W4A8 Qwen3.5-27B...", flush=True)
        missing_text = sum(t is None for t in text_feats)
        te = qwen_mod.W4A8JointTextEncoder(
            qwen_w4a8_path=qwen_w4a8_path,
            tokenizer_dir=tokenizer_dir,
            device=device,
            stream_layers=(missing_text == 1),
        )
        try:
            for idx, (job, prompt_norm, groups, *_rest) in enumerate(parsed_jobs):
                if text_feats[idx] is not None:
                    continue
                if cc is not None and text_keys[idx] is not None:
                    cached = cc.get("text", text_keys[idx])
                    if cached is not None:
                        text_feats[idx] = cached
                        continue
                tf = te.encode(prompt_norm, groups).detach().cpu()
                text_feats[idx] = tf
                if cc is not None:
                    cc.put("text", text_keys[idx], tf)
                print(f"[magi2-4gpu]   [{job['name']}] text {tuple(tf.shape)}", flush=True)
        finally:
            te.close()
            del te
            gc.collect()
            torch.cuda.empty_cache()
        print(f"[magi2-4gpu] Text encoding finished in {time.time() - t0:.1f}s", flush=True)

    # 2. Visual encode (first frames + reference images/videos) only if any job misses
    if need_vae:
        vae = get_vae2_2(str(vae_path), device, weight_dtype=torch.float32)
        try:
            for idx, (job, _, _, images, videos, _, _, _) in enumerate(parsed_jobs):
                if job["image"] and first_frames[idx] is None:
                    cached_ff = None
                    if cc is not None and image_keys[idx] is not None:
                        cached_ff = cc.get("image", image_keys[idx])
                    if cached_ff is not None:
                        first_frames[idx] = cached_ff
                    else:
                        im = resizecrop(load_image(job["image"]), job["height"], job["width"]).resize(
                            (job["width"], job["height"]), Image.Resampling.LANCZOS
                        )
                        pix = torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0).permute(2, 0, 1)
                        pix = (2.0 * pix - 1.0).to(device, torch.bfloat16)
                        ff = vae.encode(pix[None, :, None].float())[0].cpu()
                        first_frames[idx] = ff
                        if cc is not None:
                            cc.put("image", image_keys[idx], ff)
                for j, p in enumerate(images):
                    if ref_images_all[idx][j] is not None:
                        continue
                    if cc is not None and ref_image_keys[idx][j] is not None:
                        cached = cc.get("ref_image", ref_image_keys[idx][j])
                        if cached is not None:
                            ref_images_all[idx][j] = cached
                            continue
                    t = vae.encode(_vae_input(prepare_reference_image(p), device))[0].cpu()
                    ref_images_all[idx][j] = t
                    if cc is not None:
                        cc.put("ref_image", ref_image_keys[idx][j], t)
                for j, p in enumerate(videos):
                    if ref_videos_all[idx][j] is not None:
                        continue
                    if cc is not None and ref_video_keys[idx][j] is not None:
                        cached = cc.get("ref_video", ref_video_keys[idx][j])
                        if cached is not None:
                            ref_videos_all[idx][j] = cached
                            continue
                    t = vae.encode(_vae_input(prepare_reference_video(p), device))[0].cpu()
                    ref_videos_all[idx][j] = t
                    if cc is not None:
                        cc.put("ref_video", ref_video_keys[idx][j], t)
        finally:
            del vae
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Audio reference encode only if any job misses
    if need_audio_vae:
        audio_vae = AudioVAE(str(ear_vae_dir), str(audio_stats_path), device)
        try:
            for idx, (_, _, _, _, videos, audios, parents, own_track) in enumerate(parsed_jobs):
                for j, (path, own) in enumerate(zip(audios, own_track)):
                    if ref_audios_all[idx][j] is not None:
                        continue
                    if cc is not None and ref_audio_keys[idx][j] is not None:
                        cached = cc.get("ref_audio", ref_audio_keys[idx][j])
                        if cached is not None:
                            ref_audios_all[idx][j] = cached
                            continue
                    t = audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                    ref_audios_all[idx][j] = t
                    if cc is not None:
                        cc.put("ref_audio", ref_audio_keys[idx][j], t)
        finally:
            del audio_vae
            gc.collect()
            torch.cuda.empty_cache()

    conds = []
    for idx, (_, _, _, _, _, _, parents, _) in enumerate(parsed_jobs):
        hit = bool(all_cached[idx]) if cc is not None else False
        conds.append(
            {
                "text": text_feats[idx],
                "audio_parents": parents,
                "first_frame": first_frames[idx],
                "ref_audios": ref_audios_all[idx],
                "ref_images": ref_images_all[idx],
                "ref_videos": ref_videos_all[idx],
                "_cond_cache_hit": hit,
            }
        )
    if cc is not None and any(c["_cond_cache_hit"] for c in conds):
        n_hit = sum(1 for c in conds if c["_cond_cache_hit"])
        print(
            f"[magi2-4gpu] Condition cache HIT ({n_hit}/{len(conds)} jobs, {time.time() - t_cc:.2f}s) | "
            f"{cc.stats()}",
            flush=True,
        )
    return conds


def _auto_resident_layers(
    max_valid: int,
    *,
    moe_int8: bool = False,
    moe_v3: bool = False,
    moe_v31: bool = False,
    moe_v32: bool = False,
    cache_mode: str = "Off",
    single_slot_offload: bool = True,
) -> int:
    # Exact VRAM budget on 79.3 GiB 170HX: non_moe ~11.0 GiB + 1.7055 GiB/layer MoE + ~0.65 GiB scratch.
    # v0.6 Track F2 single-slot offload: when res_layers < 36, only +1 persistent offload slot
    # (1.7055 GiB) is held in VRAM instead of the v0.5 +2 async double-buffer (3.41 GiB).
    # Exact monotonic table: total VRAM layers (res+1 when res<36, 36 when res==36) is strictly
    # non-increasing and <= 35 for 720p (~66K tokens) -> 0 retries + 4-buf GPU TaylorSeer!
    if single_slot_offload:
        if max_valid <= 50_000:
            return 36  # 36+0 in VRAM: 480p / 540p stays 100% 36/36 all-VRAM!
        if max_valid <= 78_000:
            return 34  # 34+1=35 in VRAM: 720p 12.5fps 5s (~66K tokens) -> 0 retries + 4-buf GPU TaylorSeer!
        if max_valid <= 100_000:
            return 33  # 33+1=34 in VRAM
        if max_valid <= 150_000:
            return 32  # 32+1=33 in VRAM
        if max_valid <= 260_000:
            return 29  # 29+1=30 in VRAM
        return 25  # 25+1=26 in VRAM
    # Legacy v0.5 double-buffer table (MAGI2_SINGLE_SLOT_OFFLOAD=0), unchanged:
    # Whenever res_layers < 36, async double-buffering holds +2 offloaded layers (3.41 GiB) in VRAM concurrently!
    # Single monotonic budget across all MoE variants (v0.2/v3/v3.1/v3.2) and cache modes:
    # INT8 MoE with cache=Off frees enough scratch to keep 36 layers up to 78K tokens;
    # with cache ON (or BF16 MoE) the 36-layer ceiling is 68K tokens.
    # v0.5 MoE v3.2 frees 96 MiB (_moe_hrot_scratch 192 -> 96 MiB) vs v3.1, so it must never reserve
    # MORE resident layers than v3.1: it inherits the exact same monotonic layer budget table below.
    _ = moe_v32  # strict monotonicity: v3.2 reserve <= v3.1 reserve
    if moe_int8 and cache_mode == "Off":
        if max_valid <= 78_000:
            return 36  # 36+0 in VRAM (~72.4 GiB weights -> ~6.9 GiB headroom)
        if max_valid <= 90_000:
            return 32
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


def _resolve_dims(res: str, ar: str, w: int, h: int) -> tuple[int, int]:
    if w > 0 and h > 0:
        ww, hh = w, h
    else:
        ww, hh = PRESET_SIZES[res][ar]
    if ww % 16 or hh % 16:
        raise ValueError(f"width and height must be divisible by 16, got {ww}x{hh}")
    return ww, hh


def _resolve_sample_items(items: list[dict], args, out_dir: Path, skip_existing: bool = False) -> list[dict]:
    jobs = []
    for idx, it in enumerate(items):
        name = it.get("name") or f"sample_{idx:03d}"
        out_path = Path(it["output"]).expanduser().resolve() if it.get("output") else out_dir / f"{name}.mp4"
        if skip_existing and out_path.is_file():
            continue
        prompt = Path(it["prompt_file"]).read_text(encoding="utf-8").strip() if it.get("prompt_file") else it.get("prompt", "")
        res = it.get("resolution", args.resolution)
        ar = it.get("aspect_ratio", args.aspect_ratio)
        w, h = _resolve_dims(res, ar, int(it.get("width", 0)), int(it.get("height", 0)))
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
                "resolution": str(it.get("resolution") or getattr(args, "resolution", "540p")),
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


def _resolve_jobs(args) -> list[dict]:
    if args.samples:
        items = json.loads(Path(args.samples).read_text(encoding="utf-8"))
        out_dir = Path(args.output).expanduser().resolve()
        return _resolve_sample_items(items, args, out_dir, skip_existing=args.skip_existing)

    prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt
    if not prompt:
        raise ValueError("Provide --prompt, --prompt-file, or --samples")
    ref_groups = None
    if args.reference_groups:
        p = Path(args.reference_groups)
        ref_groups = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(args.reference_groups)
    w, h = _resolve_dims(args.resolution, args.aspect_ratio, args.width, args.height)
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


@torch.no_grad()
def _denoise_one_job(
    *,
    holder,
    job: dict,
    cond: dict,
    T: int,
    A: int,
    grid: tuple[int, int, int],
    ec,
    args,
    device: torch.device,
    parallel,
    attn_mod,
    Sequence,
    References,
    sample_noise,
    _shift,
    verbose: bool = True,
    progress_cb: Optional[Callable[[dict], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    sage_dense_steps_override: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    holder.reset_cache(total_steps=job["steps"])
    sage_dense_steps = (
        int(sage_dense_steps_override)
        if sage_dense_steps_override is not None
        else int(getattr(args, "sage_dense_steps", 2))
    )
    step_times: list[float] = []
    hit_steps: list[int] = []
    total_skips = 0

    def _to_dev(ts: list[torch.Tensor]) -> list[torch.Tensor]:
        return [t.to(device) for t in ts]

    dist_ok = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    setup_ok = torch.tensor([1], dtype=torch.int32, device=device)
    try:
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
        if parallel.is_main() and verbose:
            print(
                f"[magi2-4gpu] [{job['name']}] {job['width']}x{job['height']} @ "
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
    except Exception as exc:
        setup_ok.fill_(0)
        if dist_ok:
            dist.all_reduce(setup_ok, op=dist.ReduceOp.MIN)
        raise RuntimeError(
            f"Rank {parallel.rank()} denoise setup failed: {type(exc).__name__}: {exc}"
        ) from exc
    if dist_ok:
        dist.all_reduce(setup_ok, op=dist.ReduceOp.MIN)
    if int(setup_ok.item()) == 0:
        raise RuntimeError(f"Denoise setup failed on at least one rank (rank {parallel.rank()})")

    def hold(x: torch.Tensor) -> torch.Tensor:
        return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

    try:
        if cancel_check is not None and _check_cancelled_all_ranks(parallel, cancel_check):
            raise JobCancelledError("Cancelled by user")
        with torch.no_grad():
            for i in range(job["steps"]):
                ts0 = time.time()
                # Hybrid Sol Sparse / Sage H8: keep leading dense_steps in exact Flash H8 to protect speech & layout
                if args.attention_backend == "Sol Sparse" and i < args.sol_dense_steps:
                    step_attn = "Flash H8"
                elif args.attention_backend == "Sage H8" and i < sage_dense_steps:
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
                step_s = time.time() - ts0
                pk = torch.cuda.max_memory_allocated(device) / (1024**3)
                is_hit = bool(getattr(holder, "_last_step_was_hit", False))
                if is_hit:
                    hit_steps.append(i + 1)
                    total_skips += 1
                step_times.append(step_s)
                if len(step_times) > 8:
                    step_times.pop(0)
                avg_step = sum(step_times) / len(step_times)
                eta_s = avg_step * (job["steps"] - (i + 1))
                if parallel.is_main() and verbose:
                    print(
                        f"[magi2-4gpu]   Step {i + 1:02d}/{job['steps']:02d} [{step_attn}] {step_s:.2f}s | "
                        f"peak_vram={pk:.2f} GiB | hit={is_hit} | eta={eta_s:.1f}s",
                        flush=True,
                    )
                if parallel.is_main() and progress_cb is not None:
                    stats_fn = getattr(holder, "get_cache_stats", None)
                    cache_stats = None
                    if callable(stats_fn):
                        try:
                            cache_stats = stats_fn()
                        except Exception:
                            cache_stats = None
                    progress_cb(
                        {
                            "state": "denoising",
                            "step": i + 1,
                            "step_s": round(step_s, 3),
                            "eta_s": round(eta_s, 3),
                            "is_hit": is_hit,
                            "hit_count": total_skips,
                            "hit_steps": list(hit_steps),
                            "peak_vram_gib": round(pk, 3),
                            "denoise_s": round(time.time() - t_denoise, 3),
                            "cache_stats": cache_stats,
                        }
                    )
                if cancel_check is not None and _check_cancelled_all_ranks(parallel, cancel_check):
                    raise JobCancelledError("Cancelled by user")

        denoise_s = time.time() - t_denoise
        if parallel.is_main() and total_skips > 0:
            stats_fn = getattr(holder, "get_cache_stats", None)
            extra = ""
            if callable(stats_fn):
                try:
                    extra = f" | stats={stats_fn()}"
                except Exception:
                    extra = ""
            print(
                f"[magi2-4gpu] [{job['name']}] Cache hit summary: {total_skips}/{job['steps']} steps skipped "
                f"(steps={hit_steps}){extra}",
                flush=True,
            )
        video_cpu = video.detach().cpu()
        audio_cpu = audio.detach().cpu()
        del seq, video, audio, refs, first_frame
    finally:
        # Clear Job N's cache & _prefetched_gpu BEFORE empty_cache so neither leaks into
        # Stage 4 VAE decode or Job N+1's Qwen3.5-27B encoding.
        holder.reset_cache()
        torch.cuda.empty_cache()
    return video_cpu, audio_cpu, denoise_s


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
    ap.add_argument(
        "--experts-per-batch", type=int, default=int(os.environ.get("MAGI2_EPB") or "0"),
        help="0=auto (32 for INT8 MoE v3.1/v0.2, 16 for opt-in MAGI2_MOE_V3=1, 128 for BF16); "
             "explicit --experts-per-batch N / MAGI2_EPB always wins",
    )
    ap.add_argument("--token-chunk", type=int, default=8192)
    ap.add_argument("--linear-mode", default="hybrid", choices=["hybrid", "triton_w4a16"])
    ap.add_argument(
        "--attention-backend",
        default=None,
        choices=["Default", "Flash H8", "Sol Sparse", "Sage H8"],
        help="Default: Sage H8 (v0.3) when MAGI2_SAGE_ATTN!=0, else Flash H8",
    )
    ap.add_argument("--sol-dense-steps", type=int, default=3, help="Leading dense Flash H8 steps before Sol Sparse kicks in")
    ap.add_argument("--sage-dense-steps", type=int, default=2, help="Leading exact Flash H8 steps before Sage H8 kicks in")
    ap.add_argument("--moe-int8", action="store_true", help="Enable Track B1 fused W4A8 INT8 MoE engine (default ON in v0.3)")
    ap.add_argument("--no-moe-int8", action="store_true", help="Disable Track B1 INT8 MoE (use BF16 MoE; sets MAGI2_MOE_INT8=0)")
    ap.add_argument("--no-pipe-a2a", action="store_true", help="Disable Track A pipelined A2A (sets MAGI2_PIPE_A2A=0 before DiT load)")
    ap.add_argument("--cache-mode", default="Off", choices=["Off", "Fast", "Turbo", "Taylor", "TaylorTurbo"])
    ap.add_argument("--decode-tile-size", type=int, default=0, help="0 = full frame with OOM auto-tiling fallback")
    ap.add_argument("--no-fused-mhc", action="store_true", help="Disable fused SM80 Triton mHC/RoPE kernels")
    ap.add_argument("--no-enhance", action="store_true", help="Skip LLM prompt enhancement (use raw prompt as given)")
    ap.add_argument("--pe-base-url", default="", help="OpenAI/LiteLLM base URL for prompt enhancement (default: env MAGI2_PE_BASE_URL)")
    ap.add_argument("--pe-api-key", default="", help="API key for prompt enhancement (default: env MAGI2_PE_API_KEY)")
    ap.add_argument("--pe-model", default="", help="Model name for prompt enhancement (default: env MAGI2_PE_MODEL or deepseek-v4.1-flash)")
    ap.add_argument("--pe-reasoning-effort", default="", help="none, low (default), medium, high, or default")
    ap.add_argument("--pe-timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Timeout in seconds for each PE API request")
    ap.add_argument("--save-enhanced-prompt", action="store_true", help="Save enhanced Markdown prompt alongside output mp4")
    # v0.3 feature flags (synchronized to env BEFORE DiT load)
    ap.add_argument("--sage-sparse", action="store_true", help="Enable native block-sparse Sage-2 v4 (sets MAGI2_SAGE_SPARSE=1)")
    ap.add_argument("--no-sage-sparse", action="store_true", help="Disable native block-sparse Sage-2 v4 (sets MAGI2_SAGE_SPARSE=0)")
    ap.add_argument("--sage-top-p", type=float, default=None, help="Block-sparse cumulative mass threshold (sets MAGI2_SAGE_TOP_P)")
    ap.add_argument("--sage-local-radius", type=int, default=None, help="Block-sparse local block radius (sets MAGI2_SAGE_LOCAL_RADIUS)")
    ap.add_argument("--no-sage-v4", action="store_true", help="Disable 2-CTA Sage-2 v4 (sets MAGI2_SAGE_V4=0)")
    ap.add_argument("--no-moe-v2", action="store_true", help="Disable single-pass fused MoE INT8 v2 (sets MAGI2_MOE_V2=0)")
    ap.add_argument("--no-attn-4chunk", action="store_true", help="Disable 4-chunk attention pipeline (sets MAGI2_ATTN_4CHUNK=0)")
    ap.add_argument("--a2a-fp8", action="store_true", help="Enable cross-island FP8 A2A (sets MAGI2_A2A_FP8=1)")
    ap.add_argument("--no-cache-i8", action="store_true", help="Disable INT8 VRAM cache (sets MAGI2_CACHE_I8_VRAM=0)")
    # v0.4 feature flags (synchronized to env BEFORE DiT load)
    ap.add_argument("--no-moe-v3", action="store_true", help="Disable Track D1 fused MoE v3 (sets MAGI2_MOE_V3=0)")
    ap.add_argument("--no-moe-v31", action="store_true", help="Disable v0.4.1 per-token INT8 MoE v3.1 (sets MAGI2_MOE_V31=0)")
    ap.add_argument("--no-moe-v3-gpu-plan", action="store_true", help="Disable zero-host-sync GPU batch plan v2 (sets MAGI2_MOE_V3_GPU_PLAN=0)")
    ap.add_argument("--no-split-proj", action="store_true", help="Disable Track D3 split projections (sets MAGI2_SPLIT_PROJ=0)")
    # v0.5 feature flags (synchronized to env BEFORE DiT load)
    ap.add_argument(
        "--a2a-i8", default=None, choices=["0", "off", "h2s", "all"],
        help="Cross-island INT8 grp128 A2A mode (sets MAGI2_A2A_I8; default: off)",
    )
    ap.add_argument("--no-a2a-i8", action="store_true", help="Disable INT8 grp128 cross-island A2A (sets MAGI2_A2A_I8=0)")
    ap.add_argument(
        "--no-split-out", action="store_true",
        help="Disable zero-extra-VRAM tail-split linear_proj/merge_linear (sets MAGI2_SPLIT_OUT=0)",
    )
    ap.add_argument("--no-moe-v32", action="store_true", help="Disable MoE v3.2 INT8 Tmp_h staging (sets MAGI2_MOE_V32=0; default: 0)")
    ap.add_argument("--moe-v32", action="store_true", help="Enable opt-in MoE v3.2 INT8 Tmp_h staging (sets MAGI2_MOE_V32=1; default: 0)")
    ap.add_argument(
        "--moe-gu-sim64", action="store_true",
        help="Force 1-pass simultaneous Gate+Up 64+64 kernel: sim64_bf16 on MoE v3.1 (default ON) or sim64_i8 on v3.2 (sets MAGI2_MOE_GU_SIM64=1)",
    )
    ap.add_argument(
        "--no-moe-gu-sim64", action="store_true",
        help="Disable 1-pass sim64 Gate+Up and revert to 2-pass v3.1 BN=128 (sets MAGI2_MOE_GU_SIM64=0)",
    )
    ap.add_argument(
        "--moe-async-unpack", action="store_true",
        help="Overlap Ping-Pong W_gu/W_dn unpack on dedicated unpack stream on MoE v3.1 (default ON in v0.6; sets MAGI2_MOE_ASYNC_UNPACK=1)",
    )
    ap.add_argument(
        "--no-moe-async-unpack", action="store_true",
        help="Disable Ping-Pong Async W_gu/W_dn unpack (sets MAGI2_MOE_ASYNC_UNPACK=0)",
    )
    ap.add_argument(
        "--sage-step-schedule", action="store_true",
        help="Enable step-adaptive block-sparse schedule (sets MAGI2_SAGE_STEP_SCHEDULE=1)",
    )
    # v0.6 feature flags (synchronized to env BEFORE DiT load)
    ap.add_argument(
        "--a2a-fp8-mixed", default=None, choices=["0", "off", "h2s", "all"],
        help="Modality-aware mixed-precision cross-island A2A mode (sets MAGI2_A2A_FP8_MIXED; default: off)",
    )
    ap.add_argument("--no-a2a-fp8-mixed", action="store_true", help="Disable modality-aware mixed-precision A2A (sets MAGI2_A2A_FP8_MIXED=0)")
    ap.add_argument("--no-single-slot-offload", action="store_true", help="Disable v0.6 single-slot offload and use v0.5 double-buffer budget (sets MAGI2_SINGLE_SLOT_OFFLOAD=0)")
    ap.add_argument("--moe-w4-fused", action="store_true", help="Enable Track F3 fused on-the-fly W4A8 MoE (sets MAGI2_MOE_W4_FUSED=1)")
    ap.add_argument("--no-moe-w4-fused", action="store_true", help="Disable Track F3 fused on-the-fly W4A8 MoE (sets MAGI2_MOE_W4_FUSED=0)")
    ap.add_argument("--w4a8-cpp", action="store_true", help="Enable Track F4 native C++ W4A8 INT8 dense linear (sets MAGI2_W4A8_CPP=1)")
    ap.add_argument("--no-w4a8-cpp", action="store_true", help="Disable Track F4 native C++ W4A8 INT8 dense linear (sets MAGI2_W4A8_CPP=0)")
    ap.add_argument("--sage-mask-reuse", action="store_true", help="Enable Track F5b cross-step sparse block-mask reuse (sets MAGI2_SAGE_MASK_REUSE=1)")
    ap.add_argument("--no-sage-mask-reuse", action="store_true", help="Disable Track F5b cross-step sparse block-mask reuse (sets MAGI2_SAGE_MASK_REUSE=0)")
    ap.add_argument("--sage-mask-reuse-interval", type=int, default=None, help="Mask reuse interval (sets MAGI2_SAGE_MASK_REUSE_INTERVAL)")
    ap.add_argument("--sage-mask-reuse-start", type=int, default=None, help="First step index allowed to reuse masks (sets MAGI2_SAGE_MASK_REUSE_START)")
    ap.add_argument("--parallel-single-decode", action="store_true", help="Force 4-GPU spatial-strip Stage 4 video decode for single clip")
    ap.add_argument("--no-parallel-single-decode", action="store_true", help="Disable auto 4-GPU spatial-strip single-clip decode")
    ap.add_argument("--serve-queue", default="", help="Persistent daemon queue directory (pending/*.json, done/, failed/, status/, cancel/, STOP sentinel)")
    ap.add_argument("--output", default="")
    # v0.7 Track G3/G4/G5 flags
    ap.add_argument("--preset", default=None, choices=list(PRESETS), help="Named quality/speed preset (explicit CLI flags always win)")
    ap.add_argument("--sage-layer-schedule", action="store_true", help="Enable layer-adaptive Sage sparsity (sets MAGI2_SAGE_LAYER_SCHEDULE=1)")
    ap.add_argument("--no-sage-layer-schedule", action="store_true", help="Disable layer-adaptive Sage sparsity (sets MAGI2_SAGE_LAYER_SCHEDULE=0)")
    ap.add_argument("--cond-cache-dir", default=os.environ.get("MAGI2_COND_CACHE_DIR", ""), help="Condition cache directory (default: env MAGI2_COND_CACHE_DIR or auto)")
    ap.add_argument("--cond-cache-max-gb", type=float, default=16.0, help="Max disk budget in GiB for condition cache (0 = RAM-only; default: 16.0)")
    ap.add_argument("--no-cond-cache", action="store_true", help="Disable CPU/disk condition tensor cache")
    ap.add_argument("--save-meta", action="store_true", help="Write <output>.meta.json sidecar (auto-enabled in --serve-queue)")
    ap.add_argument("--idle-unload-sec", type=int, default=0, help="In --serve-queue, release DiT VRAM after N idle seconds")
    ap.add_argument("--idle-exit-sec", type=int, default=0, help="In --serve-queue, exit cleanly to 0 MiB after N idle seconds")
    args = ap.parse_args()
    apply_preset_to_args(args)
    try:
        _resolve_ffmpeg_preset()
    except ValueError as exc:
        ap.error(str(exc))
    if not args.output and not args.serve_queue:
        ap.error("--output is required unless --serve-queue is set")
    if args.serve_queue and not args.output:
        args.output = str(Path(args.serve_queue).expanduser().resolve() / "out")
    if args.no_pipe_a2a:
        os.environ["MAGI2_PIPE_A2A"] = "0"
    if args.no_moe_int8:
        os.environ["MAGI2_MOE_INT8"] = "0"
    # v0.3 env synchronization BEFORE DiT load
    if args.no_sage_sparse:
        os.environ["MAGI2_SAGE_SPARSE"] = "0"
    elif args.sage_sparse:
        os.environ["MAGI2_SAGE_SPARSE"] = "1"
    elif args.preset in PRESETS:
        os.environ["MAGI2_SAGE_SPARSE"] = "0"
    if args.sage_top_p is not None:
        os.environ["MAGI2_SAGE_TOP_P"] = str(args.sage_top_p)
    if args.sage_local_radius is not None:
        os.environ["MAGI2_SAGE_LOCAL_RADIUS"] = str(args.sage_local_radius)
    if args.no_sage_v4:
        os.environ["MAGI2_SAGE_V4"] = "0"
    if args.no_moe_v2:
        os.environ["MAGI2_MOE_V2"] = "0"
    if args.no_attn_4chunk:
        os.environ["MAGI2_ATTN_4CHUNK"] = "0"
    if args.a2a_fp8 and os.environ.get("MAGI2_A2A_FP8", "0").strip().lower() in (
        "0", "", "false", "no", "off"
    ):
        os.environ["MAGI2_A2A_FP8"] = "1"
    if args.no_cache_i8:
        os.environ["MAGI2_CACHE_I8_VRAM"] = "0"
    # v0.4 env synchronization BEFORE DiT load
    if args.no_moe_v3:
        os.environ["MAGI2_MOE_V3"] = "0"
    if args.no_moe_v31:
        os.environ["MAGI2_MOE_V31"] = "0"
    if args.no_moe_v3_gpu_plan:
        os.environ["MAGI2_MOE_V3_GPU_PLAN"] = "0"
    if args.no_split_proj:
        os.environ["MAGI2_SPLIT_PROJ"] = "0"
    # v0.5 env synchronization BEFORE DiT load
    if args.no_a2a_i8:
        os.environ["MAGI2_A2A_I8"] = "0"
    elif args.a2a_i8 is not None:
        os.environ["MAGI2_A2A_I8"] = str(args.a2a_i8)
    if args.no_split_out:
        os.environ["MAGI2_SPLIT_OUT"] = "0"
    if args.no_moe_v32:
        os.environ["MAGI2_MOE_V32"] = "0"
    elif args.moe_v32:
        os.environ["MAGI2_MOE_V32"] = "1"
    if args.no_moe_gu_sim64:
        os.environ["MAGI2_MOE_GU_SIM64"] = "0"
    elif args.moe_gu_sim64:
        os.environ["MAGI2_MOE_GU_SIM64"] = "1"
    if args.no_moe_async_unpack:
        os.environ["MAGI2_MOE_ASYNC_UNPACK"] = "0"
    elif args.moe_async_unpack:
        os.environ["MAGI2_MOE_ASYNC_UNPACK"] = "1"
    if args.sage_step_schedule:
        os.environ["MAGI2_SAGE_STEP_SCHEDULE"] = "1"
    # v0.6 env synchronization BEFORE DiT load
    if args.no_a2a_fp8_mixed:
        os.environ["MAGI2_A2A_FP8_MIXED"] = "0"
    elif args.a2a_fp8_mixed is not None:
        os.environ["MAGI2_A2A_FP8_MIXED"] = str(args.a2a_fp8_mixed)
    if args.no_single_slot_offload:
        os.environ["MAGI2_SINGLE_SLOT_OFFLOAD"] = "0"
    if args.no_moe_w4_fused:
        os.environ["MAGI2_MOE_W4_FUSED"] = "0"
    elif args.moe_w4_fused:
        os.environ["MAGI2_MOE_W4_FUSED"] = "1"
    if args.no_w4a8_cpp:
        os.environ["MAGI2_W4A8_CPP"] = "0"
    elif args.w4a8_cpp:
        os.environ["MAGI2_W4A8_CPP"] = "1"
    if args.no_sage_mask_reuse:
        os.environ["MAGI2_SAGE_MASK_REUSE"] = "0"
    elif args.sage_mask_reuse:
        os.environ["MAGI2_SAGE_MASK_REUSE"] = "1"
    elif args.preset in PRESETS:
        os.environ["MAGI2_SAGE_MASK_REUSE"] = "0"
    # v0.7 layer-adaptive Sage schedule (synchronized to env BEFORE DiT load)
    if args.no_sage_layer_schedule:
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "0"
    elif args.sage_layer_schedule:
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "1"
    elif args.preset in PRESETS:
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "0"
    if args.sage_mask_reuse_interval is not None:
        os.environ["MAGI2_SAGE_MASK_REUSE_INTERVAL"] = str(args.sage_mask_reuse_interval)
    if args.sage_mask_reuse_start is not None:
        os.environ["MAGI2_SAGE_MASK_REUSE_START"] = str(args.sage_mask_reuse_start)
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
    serve_mode = bool(args.serve_queue)
    if serve_mode:
        jobs: list[dict] = []
    else:
        jobs = _resolve_jobs(args)
        if not jobs:
            if parallel.is_main():
                print("[magi2-4gpu] No jobs to run (all skipped).", flush=True)
            if dist.is_initialized():
                dist.destroy_process_group()
            return 0

    def _v03_flag(name: str, default: bool = False) -> bool:
        fn = getattr(sm80_ext, name, None)
        try:
            return bool(fn()) if callable(fn) else default
        except Exception:
            return default

    def _v03_val(name: str, default):
        fn = getattr(sm80_ext, name, None)
        try:
            return fn() if callable(fn) else default
        except Exception:
            return default

    moe_int8_arg = False if args.no_moe_int8 else (True if args.moe_int8 else None)
    moe_int8_eff = (not args.no_moe_int8) and (bool(args.moe_int8) or sm80_ext.sm80_moe_int8_enabled()) and sm80_ext.sm80_cpp_enabled()
    pipe_a2a_eff = sm80_ext.sm80_pipe_a2a_enabled() and sm80_ext.sm80_cpp_enabled()
    sage_v4_eff = _v03_flag("sm80_sage_v4_enabled", False)
    sage_sparse_eff = _v03_flag("sm80_sage_sparse_enabled", False) and sage_v4_eff
    sage_top_p_eff = _v03_val("sm80_sage_top_p", args.sage_top_p)
    sage_local_radius_eff = _v03_val("sm80_sage_local_radius", args.sage_local_radius)
    _on = lambda v: v.strip().lower() not in ("0", "", "false", "no", "off")
    layer_sched_eff = bool(
        sage_sparse_eff
        and sm80_ext.sm80_cpp_enabled()
        and _on(os.environ.get("MAGI2_SAGE_LAYER_SCHEDULE", "0"))
    )
    moe_v2_eff = _v03_flag("sm80_moe_v2_enabled", False) and moe_int8_eff
    moe_v3_eff = _v03_flag("sm80_moe_v3_enabled", False) and moe_int8_eff and not moe_v2_eff
    moe_v32_eff = (
        _v03_flag("sm80_moe_v32_enabled", _on(os.environ.get("MAGI2_MOE_V32", "0")))
        and moe_int8_eff
        and not moe_v2_eff
        and not moe_v3_eff
    )
    moe_v31_eff = (
        _v03_flag("sm80_moe_v31_enabled", True)
        and moe_int8_eff
        and not moe_v2_eff
        and not moe_v3_eff
        and not moe_v32_eff
    )
    moe_v3_gpu_plan_eff = _v03_flag("sm80_moe_v3_gpu_plan_enabled", True) and moe_v3_eff
    moe_v3_down_tile_eff = _v03_val("sm80_moe_v3_down_tile_mode", 0)
    split_proj_eff = _v03_val("sm80_split_proj_mode", "off")
    attn_4chunk_eff = _v03_flag("sm80_attn_4chunk_enabled", False) and pipe_a2a_eff
    a2a_fp8_eff = _v03_flag("sm80_a2a_fp8_enabled", False)
    cache_i8_eff = _v03_flag("sm80_cache_i8_vram_enabled", False)
    w4a16_cpp_eff = _v03_flag("sm80_w4a16_cpp_enabled", False)
    a2a_i8_eff = _v03_val("sm80_a2a_i8_mode", os.environ.get("MAGI2_A2A_I8", "off").strip().lower() or "off")
    split_out_eff = _v03_flag("sm80_split_out_enabled", _on(os.environ.get("MAGI2_SPLIT_OUT", "1")))
    moe_gu_sim64_eff = (
        _v03_flag("sm80_moe_gu_sim64_enabled", _on(os.environ.get("MAGI2_MOE_GU_SIM64", "1")))
        and (moe_v31_eff or moe_v32_eff)
    )
    moe_w4_fused_eff = (
        _v03_flag("sm80_moe_w4_fused_enabled", _on(os.environ.get("MAGI2_MOE_W4_FUSED", "0")))
        and moe_int8_eff
        and not (moe_v2_eff or moe_v3_eff or moe_v32_eff)
    )
    moe_async_unpack_eff = (
        _v03_flag("sm80_moe_async_unpack_enabled", _on(os.environ.get("MAGI2_MOE_ASYNC_UNPACK", "1")))
        and (moe_v31_eff or moe_v32_eff)
        and not moe_w4_fused_eff
    )
    sage_step_sched_eff = (
        _v03_flag(
            "sm80_sage_step_schedule_enabled", _on(os.environ.get("MAGI2_SAGE_STEP_SCHEDULE", "0"))
        )
        and sage_sparse_eff
    )
    single_slot_offload_eff = _v03_flag(
        "sm80_single_slot_offload_enabled", _on(os.environ.get("MAGI2_SINGLE_SLOT_OFFLOAD", "1"))
    )
    a2a_fp8_mixed_eff = _v03_val(
        "sm80_a2a_fp8_mixed_mode", os.environ.get("MAGI2_A2A_FP8_MIXED", "off").strip().lower() or "off"
    )
    w4a8_cpp_eff = (
        _v03_flag("sm80_w4a8_cpp_enabled", _on(os.environ.get("MAGI2_W4A8_CPP", "0")))
        and args.linear_mode == "hybrid"
    )
    sage_mask_reuse_eff = (
        _v03_flag("sm80_sage_mask_reuse_enabled", _on(os.environ.get("MAGI2_SAGE_MASK_REUSE", "0")))
        and sage_sparse_eff
    )
    step_sched_req = args.sage_step_schedule or _v03_flag(
        "sm80_sage_step_schedule_enabled", _on(os.environ.get("MAGI2_SAGE_STEP_SCHEDULE", "0"))
    )
    if step_sched_req and (not sage_step_sched_eff or args.attention_backend != "Sage H8") and parallel.is_main():
        print(
            "[magi2-4gpu] WARNING: --sage-step-schedule requires --attention-backend 'Sage H8', Sage v4, "
            "and --sage-sparse (or MAGI2_SAGE_SPARSE=1); step-adaptive sparsity disabled",
            flush=True,
        )
    if args.experts_per_batch <= 0:
        if moe_int8_eff and moe_v3_eff:
            # L2-resident: w_gu = 32 MiB < 40 MiB L2, w_dn = 16 MiB < 40 MiB L2!
            epb = 16
        elif moe_int8_eff:
            epb = 32
        else:
            epb = 128
    else:
        epb = int(args.experts_per_batch)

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
            f"moe_int8={moe_int8_eff} | pipe_a2a={pipe_a2a_eff} | epb={epb} | "
            f"v0.3: sage_v4={sage_v4_eff} sage_sparse={sage_sparse_eff} top_p={sage_top_p_eff} "
            f"local_radius={sage_local_radius_eff} moe_v2={moe_v2_eff} attn_4chunk={attn_4chunk_eff} "
            f"a2a_fp8={a2a_fp8_eff} cache_i8={cache_i8_eff} w4a16_cpp={w4a16_cpp_eff} | "
            f"v0.4: moe_v3={moe_v3_eff} moe_v31={moe_v31_eff} gpu_plan={moe_v3_gpu_plan_eff} "
            f"down_tile={moe_v3_down_tile_eff} split_proj={split_proj_eff} | "
            f"v0.5: a2a_i8={a2a_i8_eff} split_out={split_out_eff} moe_v32={moe_v32_eff} "
            f"sim64={moe_gu_sim64_eff} async_unpack={moe_async_unpack_eff} step_sched={sage_step_sched_eff} | "
            f"v0.6: a2a_fp8_mixed={a2a_fp8_mixed_eff} single_slot={single_slot_offload_eff} "
            f"moe_w4={moe_w4_fused_eff} w4a8_cpp={w4a8_cpp_eff} mask_reuse={sage_mask_reuse_eff} | "
            f"v0.7: preset={args.preset or 'custom'} "
            f"layer_sched={layer_sched_eff} "
            f"cond_cache={'off' if args.no_cond_cache else (args.cond_cache_dir or 'auto')} | "
            f"serve_queue={args.serve_queue or 'off'} | pe={pe_desc}",
            flush=True,
        )

    models_root = Path(args.models_root).expanduser().resolve()
    os.environ["MAGI2_CKPT_ROOT"] = str(models_root)
    cfg = load_config(str(Path(args.magi2_dir) / "configs" / "magi2.json"))
    ec = cfg.evaluation_config

    t_total = time.time()
    if args.no_cond_cache:
        cond_cache = None
    else:
        cc_dir = Path(args.cond_cache_dir).expanduser().resolve() if args.cond_cache_dir else (
            Path(args.serve_queue).expanduser().resolve() / ".cond_cache" if serve_mode else None
        )
        cond_cache = ConditionCache(cc_dir, max_disk_gb=max(0.0, float(args.cond_cache_max_gb)))

    # Stage 1: Rank 0 encodes ALL jobs before DiT load (serve mode encodes per request)
    conds = None
    if not serve_mode:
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
                cond_cache=cond_cache,
            )
        conds = parallel.broadcast_object(conds)

    # Estimate max token count across batch to pick resident layers once
    max_valid = 0
    job_grids = []
    if serve_mode:
        w_nom, h_nom = _resolve_dims(args.resolution, args.aspect_ratio, args.width, args.height)
        T_nom, A_nom = latent_lengths(args.seconds, args.fps, ec.vae_stride[0])
        grid_nom = (T_nom, h_nom // ec.vae_stride[1], w_nom // ec.vae_stride[2])
        max_valid = grid_nom[0] * grid_nom[1] * grid_nom[2] + A_nom + 1656
    else:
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
        res_layers = _auto_resident_layers(
            max_valid,
            moe_int8=moe_int8_eff,
            moe_v3=moe_v3_eff,
            moe_v31=moe_v31_eff,
            moe_v32=moe_v32_eff,
            cache_mode=args.cache_mode,
            single_slot_offload=_v03_flag(
                "sm80_single_slot_offload_enabled", _on(os.environ.get("MAGI2_SINGLE_SLOT_OFFLOAD", "1"))
            ),
        )
        if serve_mode:
            # Reserve ~10.5 GiB on Rank 0 so Qwen3.5-27B W4A8 + tiled TurboVAED never OOM alongside resident DiT.
            res_layers = min(res_layers, 30)
    else:
        res_layers = max(0, min(36, int(args.resident_moe_layers)))

    # Persistent queue serve mode: set up queue paths + helper BEFORE DiT load so
    # _worker.json reports "loading" while the 256 GiB model is being loaded.
    serve_root = None
    if serve_mode:
        import signal as _signal

        serve_root = Path(args.serve_queue).expanduser().resolve()
        serve_pending = serve_root / "pending"
        serve_done = serve_root / "done"
        serve_failed = serve_root / "failed"
        serve_running = serve_root / "running"
        serve_status = serve_root / "status"
        serve_cancel = serve_root / "cancel"
        if parallel.is_main():
            for d in (serve_pending, serve_done, serve_failed, serve_running, serve_status, serve_cancel):
                d.mkdir(parents=True, exist_ok=True)
            # Sweep leftover running/*.json from an unclean crash.
            for f in sorted(serve_running.glob("*.json")):
                stem = f.stem
                try:
                    f.replace(serve_failed / f.name)
                except OSError:
                    pass
                if _VALID_JOB_ID_RE.fullmatch(stem):
                    try:
                        _merge_job_status(
                            serve_status / f"{stem}.json",
                            {
                                "job_id": stem,
                                "state": "failed",
                                "error": "worker restarted while job was running",
                                "finished_at": time.time(),
                            },
                        )
                    except OSError:
                        pass
        parallel.barrier()

        def _write_worker_status(state: str, active_job: Optional[str], cur_holder) -> None:
            if not parallel.is_main():
                return
            try:
                vram_mib = int(torch.cuda.memory_allocated(device) / (1024 ** 2))
            except Exception:
                vram_mib = 0
            try:
                max_vram_mib = int(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            except Exception:
                max_vram_mib = 0
            resident_layers = int(getattr(cur_holder, "resident_moe_layers", 0)) if cur_holder is not None else 0
            try:
                _atomic_write_json(
                    serve_status / "_worker.json",
                    {
                        "state": state,
                        "active_job": active_job,
                        "updated_at": time.time(),
                        "vram_mib": vram_mib,
                        "max_vram_mib": max_vram_mib,
                        "resident_layers": resident_layers,
                        "cond_cache": cond_cache.stats() if cond_cache is not None else {},
                        "pid": int(os.getpid()),
                    },
                )
            except OSError:
                pass

        _write_worker_status("loading", None, None)

    # Stage 2: Load W4A8 DiT ONCE across all 4 GPUs in parallel
    holder = DistributedW4A8Magi2.load(
        cfg.arch_config,
        sharded_dir=args.sharded_dir,
        comfy_dir=args.comfy_dir,
        device=device,
        resident_moe_layers=res_layers,
        experts_per_batch=epb,
        token_chunk=args.token_chunk,
        linear_mode=args.linear_mode,
        cache_mode=args.cache_mode,
        total_steps=args.steps,
        moe_int8=moe_int8_arg,
    )

    _, attn_mod, _, _ = _import_comfy_backend(args.comfy_dir)

    # Persistent queue serve mode: DiT stays resident across requests; decode tiles at 256
    if serve_mode:
        out_dir = Path(args.output).expanduser().resolve()
        if parallel.is_main():
            out_dir.mkdir(parents=True, exist_ok=True)
        stop_flag = [False]

        def _handle_sig(signum, frame):
            stop_flag[0] = True

        for _sig in (_signal.SIGTERM, _signal.SIGINT):
            try:
                _signal.signal(_sig, _handle_sig)
            except (ValueError, OSError):
                pass

        _write_worker_status("ready", None, holder)
        idle_since = time.time()
        last_hb = time.time()
        if parallel.is_main():
            print(
                f"[magi2-serve] DiT resident; watching {serve_pending} "
                f"(STOP sentinel or SIGTERM/SIGINT to exit; idle_unload={args.idle_unload_sec}s, "
                f"idle_exit={args.idle_exit_sec}s)",
                flush=True,
            )
        while True:
            payload = None
            if parallel.is_main():
                if stop_flag[0] or (serve_root / "STOP").exists():
                    payload = "STOP"
                else:
                    cands = sorted(serve_pending.glob("*.json"))
                    claimed_cand: Optional[Path] = None
                    for p in cands:
                        cand = serve_running / p.name
                        try:
                            p.replace(cand)
                        except OSError:
                            continue  # cancelled while queued by serve_http.py
                        claimed_cand = cand
                        break
                    if claimed_cand is not None:
                        try:
                            item = json.loads(claimed_cand.read_text(encoding="utf-8"))
                            if isinstance(item, list):
                                if not item:
                                    raise ValueError("empty job list")
                                item = item[0]
                            if not isinstance(item, dict):
                                raise ValueError("job JSON must be a JSON object")
                            if not item.get("name"):
                                item = dict(item)
                                item["name"] = claimed_cand.stem
                            payload = {"kind": "job", "path": str(claimed_cand), "item": item}
                        except Exception as exc:
                            try:
                                claimed_cand.replace(serve_failed / claimed_cand.name)
                            except OSError:
                                pass
                            stem = claimed_cand.stem
                            if _VALID_JOB_ID_RE.fullmatch(stem):
                                try:
                                    _merge_job_status(
                                        serve_status / f"{stem}.json",
                                        {
                                            "job_id": stem,
                                            "state": "failed",
                                            "error": f"bad job json: {exc}"[:500],
                                            "finished_at": time.time(),
                                        },
                                    )
                                except OSError:
                                    pass
                            payload = {"kind": "error", "msg": f"bad json {claimed_cand.name}: {exc}"}
                    else:
                        idle_elapsed = time.time() - idle_since
                        if args.idle_exit_sec > 0 and idle_elapsed >= args.idle_exit_sec:
                            payload = "STOP"
                        elif args.idle_unload_sec > 0 and holder is not None and idle_elapsed >= args.idle_unload_sec:
                            payload = "IDLE_UNLOAD"
                        else:
                            payload = "WAIT"
            payload = parallel.broadcast_object(payload)
            if payload == "STOP":
                break
            if payload == "IDLE_UNLOAD":
                if holder is not None:
                    holder.release()
                    del holder
                holder = None
                gc.collect()
                torch.cuda.empty_cache()
                _write_worker_status("sleeping", None, None)
                if parallel.is_main():
                    print("[magi2-serve] Idle unload: DiT released, VRAM freed", flush=True)
                # Do NOT reset idle_since: --idle-exit-sec measures total idle duration.
                last_hb = time.time()
                continue
            if payload == "WAIT":
                if parallel.is_main() and time.time() - last_hb >= 2.0:
                    _write_worker_status("sleeping" if holder is None else "ready", None, holder)
                    last_hb = time.time()
                time.sleep(0.25)
                continue
            if isinstance(payload, dict) and payload.get("kind") == "error":
                if parallel.is_main():
                    print(f"[magi2-serve] ERROR: {payload.get('msg')}", flush=True)
                continue

            claimed = Path(payload["path"])
            item = payload["item"]
            job_ok = False
            err_msg = ""
            safe_job_id: Optional[str] = None
            conds_one = cond = video_cpu = audio_cpu = None
            status: dict = {}
            progress: dict = {"hit_steps": [], "peak_vram_gib": 0.0, "denoise_s": 0.0}
            t_job = time.time()
            t_decode = t_job
            denoise_s = 0.0
            eff: dict[str, Any] = {}
            job: Optional[dict] = None
            out_p: Optional[Path] = None
            try:
                raw_id = str(item.get("job_id") or claimed.stem)
                if not _VALID_JOB_ID_RE.fullmatch(raw_id):
                    raise ValueError(f"invalid job_id: {raw_id!r}")
                job_id = raw_id
                safe_job_id = job_id
                cancel_check = lambda: (serve_cancel / job_id).exists()

                # 1) Cancel check immediately after claiming (before reload/encoding).
                if _check_cancelled_all_ranks(parallel, cancel_check):
                    raise JobCancelledError("Cancelled by user")

                if holder is None:
                    if parallel.is_main():
                        print("[magi2-serve] Reloading DiT after idle unload...", flush=True)
                    _write_worker_status("loading", None, None)
                    holder = DistributedW4A8Magi2.load(
                        cfg.arch_config,
                        sharded_dir=args.sharded_dir,
                        comfy_dir=args.comfy_dir,
                        device=device,
                        resident_moe_layers=res_layers,
                        experts_per_batch=epb,
                        token_chunk=args.token_chunk,
                        linear_mode=args.linear_mode,
                        cache_mode=args.cache_mode,
                        total_steps=args.steps,
                        moe_int8=moe_int8_arg,
                    )
                with _apply_job_runtime_overrides(holder, item, args) as eff:
                    job = _resolve_sample_items([eff["item"]], args, out_dir)[0]
                    job["job_id"] = job_id
                    job["resolution"] = eff["resolution"]
                    if parallel.is_main():
                        status_path = serve_status / f"{job_id}.json"
                        existing = _load_json_dict(status_path)
                        status = _new_job_status(
                            job_id, item, job, args, eff["preset"], eff["cache_mode"], t_job
                        )
                        for k in (
                            "prompt", "prompt_summary", "aspect_ratio", "seconds", "fps",
                            "seed", "enhance", "upload_id", "has_image", "filename",
                        ):
                            if k in existing and existing[k] not in (None, ""):
                                status[k] = existing[k]
                        status["state"] = "encoding"
                        status = _merge_job_status(status_path, status)
                        _write_worker_status("busy", job_id, holder)
                    enc_err = None
                    conds_one = None
                    if parallel.is_main():
                        try:
                            conds_one = _encode_all_conditions_rank0(
                                [job],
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
                                cond_cache=cond_cache,
                            )
                        except Exception as exc:
                            enc_err = f"encode failed: {type(exc).__name__}: {exc}"
                    enc_err = parallel.broadcast_object(enc_err)
                    if enc_err is not None:
                        raise RuntimeError(enc_err)
                    conds_one = parallel.broadcast_object(conds_one)
                    cond = conds_one[0]

                    # 2) Cancel check after Condition encoding (before denoise).
                    if _check_cancelled_all_ranks(parallel, cancel_check):
                        raise JobCancelledError("Cancelled by user")

                    if parallel.is_main():
                        status["cond_cache_hit"] = bool(cond.get("_cond_cache_hit", False))
                        status["updated_at"] = time.time()
                        status = _merge_job_status(serve_status / f"{job_id}.json", status)
                        _write_worker_status("busy", job_id, holder)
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
                    if parallel.is_main():
                        status["state"] = "denoising"
                        status["updated_at"] = time.time()
                        status = _merge_job_status(serve_status / f"{job_id}.json", status)
                        _write_worker_status("busy", job_id, holder)

                    def _on_progress(info: dict) -> None:
                        progress.update(info)
                        if not parallel.is_main() or not status:
                            return
                        hits = int(info.get("hit_count", len(info.get("hit_steps", []))))
                        info2 = dict(info)
                        info2["cache_hits"] = hits
                        info2["hit_count"] = hits
                        info2["hit_steps"] = list(info.get("hit_steps", []))
                        status.update(info2)
                        status["updated_at"] = time.time()
                        _merge_job_status(serve_status / f"{job_id}.json", status)
                        _write_worker_status("busy", job_id, holder)

                    video_cpu, audio_cpu, denoise_s = _denoise_one_job(
                        holder=holder,
                        job=job,
                        cond=cond,
                        T=T,
                        A=A,
                        grid=grid,
                        ec=ec,
                        args=args,
                        device=device,
                        parallel=parallel,
                        attn_mod=attn_mod,
                        Sequence=Sequence,
                        References=References,
                        sample_noise=sample_noise,
                        _shift=_shift,
                        verbose=True,
                        progress_cb=_on_progress,
                        cancel_check=cancel_check,
                        sage_dense_steps_override=eff["sage_dense_steps"],
                    )
                    # 4) Cancel check right before Stage 4 decode.
                    if _check_cancelled_all_ranks(parallel, cancel_check):
                        raise JobCancelledError("Cancelled by user")
                    if parallel.is_main():
                        status["state"] = "decoding"
                        status["denoise_s"] = round(denoise_s, 3)
                        status["updated_at"] = time.time()
                        status = _merge_job_status(serve_status / f"{job_id}.json", status)
                        _write_worker_status("busy", job_id, holder)
                    t_decode = time.time()
                out_p = Path(job["output"]).expanduser().resolve()
                H_lat = int(grid[1])
                if args.no_parallel_single_decode or H_lat < 4 * ws:
                    use_strip = False
                elif args.parallel_single_decode:
                    use_strip = ws > 1
                else:
                    use_strip = ws > 1 and est_valid >= 40000
                # DiT stays resident: tile decode at 256 so TurboVAED fits in ~2 GiB headroom
                tile = args.decode_tile_size if args.decode_tile_size > 0 else 256
                if use_strip:
                    strip_tag = None
                    strip_dir_str = None
                    if parallel.rank() == 0:
                        strip_tag = f"{os.getpid()}_{int(time.time() * 1000)}"
                        strip_dir_str = str(
                            _strip_ipc_dir(
                                out_p,
                                min_free_bytes=_strip_ipc_min_free_for_latent(
                                    video_cpu, ws, int(ec.vae_stride[0]), int(tail_frames(job["fps"]))
                                ),
                            )
                        )
                    strip_tag, strip_dir_str = parallel.broadcast_object((strip_tag, strip_dir_str))
                    is_main_rank = parallel.is_main()
                    strip_dir = Path(strip_dir_str)
                    try:
                        parallel.barrier()
                        turbo_vae = None
                        strip_err = None
                        try:
                            turbo_vae = get_turbo_vaed(str(models_root / "turbo_vae"), device, torch.bfloat16)
                            _decode_rank_strip(
                                turbo_vae, job, video_cpu, device, parallel.rank(), ws,
                                tail_frames(job["fps"]), tile, out_p, strip_tag, strip_dir,
                            )
                        except Exception as exc:
                            strip_err = f"{type(exc).__name__}: {exc}"
                            print(
                                f"[magi2-serve] Rank {parallel.rank()} strip decode failed: {strip_err}",
                                flush=True,
                            )
                        finally:
                            if turbo_vae is not None:
                                del turbo_vae
                            gc.collect()
                            torch.cuda.empty_cache()
                        parallel.barrier()
                        all_errs = [None] * ws
                        if dist.is_available() and dist.is_initialized():
                            dist.all_gather_object(all_errs, strip_err)
                        else:
                            all_errs[parallel.rank()] = strip_err
                        first_err = next(((k, e) for k, e in enumerate(all_errs) if e is not None), None)
                        blend_err = None
                        if first_err is not None:
                            blend_err = f"Rank {first_err[0]} strip decode failed: {first_err[1]}"
                            if is_main_rank:
                                print(f"[magi2-serve] {blend_err}", flush=True)
                        elif is_main_rank:
                            try:
                                _blend_and_save_single_clip(
                                    job, audio_cpu, ws, device, models_root, out_p, denoise_s, strip_tag, strip_dir
                                )
                            except Exception as exc:
                                blend_err = f"{type(exc).__name__}: {exc}"
                        blend_err = parallel.broadcast_object(blend_err)
                        if blend_err is not None:
                            raise RuntimeError(f"blend failed: {blend_err}")
                    finally:
                        if is_main_rank:
                            _cleanup_strip_files(strip_dir, strip_tag)
                else:
                    dec_err = None
                    turbo_vae = None
                    audio_vae = None
                    if parallel.is_main():
                        try:
                            turbo_vae = get_turbo_vaed(str(models_root / "turbo_vae"), device, torch.bfloat16)
                            try:
                                frames_u8 = _decode_video_tiled_or_full(
                                    turbo_vae, video_cpu, tail_frames(job["fps"]), device, tile_size=tile
                                )
                            finally:
                                del turbo_vae
                                gc.collect()
                                torch.cuda.empty_cache()
                            audio_vae = AudioVAE(
                                str(models_root / "ear_vae"),
                                str(models_root / "audio_latent_stats.safetensors"),
                                device,
                            )
                            try:
                                sr = audio_vae.sample_rate
                                wav = audio_vae.decode(audio_cpu.to(device)).T.float().cpu().numpy()
                            finally:
                                del audio_vae
                                gc.collect()
                                torch.cuda.empty_cache()
                            _save_mp4(frames_u8, wav, job["fps"], sr, out_p)
                            print(
                                f"[magi2-serve] DONE [{job['name']}] -> {out_p} | denoise={denoise_s:.1f}s | "
                                f"frames={frames_u8.shape} | audio={wav.shape}@{sr}Hz",
                                flush=True,
                            )
                        except Exception as exc:
                            dec_err = f"{type(exc).__name__}: {exc}"
                    dec_err = parallel.broadcast_object(dec_err)
                    if dec_err is not None:
                        raise RuntimeError(f"decode failed: {dec_err}")
                job_ok = True
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                is_cancel = isinstance(exc, JobCancelledError)
                if parallel.is_main():
                    tag = "CANCELLED" if is_cancel else "JOB FAILED"
                    print(f"[magi2-serve] {tag} [{claimed.name}]: {err_msg}", flush=True)
                    if safe_job_id is not None:
                        try:
                            _merge_job_status(
                                serve_status / f"{safe_job_id}.json",
                                {
                                    "job_id": safe_job_id,
                                    "state": "cancelled" if is_cancel else "failed",
                                    "error": err_msg[:500],
                                    "finished_at": time.time(),
                                },
                            )
                        except OSError:
                            pass
            finally:
                conds_one = cond = video_cpu = audio_cpu = None
                try:
                    if holder is not None:
                        holder.reset_cache()
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()

            if parallel.is_main():
                if safe_job_id is not None:
                    try:
                        (serve_cancel / safe_job_id).unlink(missing_ok=True)
                    except OSError:
                        pass
                    decode_s = time.time() - t_decode if job_ok else 0.0
                    wall_s = time.time() - t_job
                    meta_file = ""
                    if job_ok and out_p is not None and job is not None:
                        try:
                            meta_file = str(
                                _write_job_meta(
                                    out_p,
                                    job=job,
                                    args=args,
                                    preset=eff.get("preset", ""),
                                    cache_mode=eff.get("cache_mode", ""),
                                    denoise_s=denoise_s,
                                    decode_s=decode_s,
                                    wall_s=wall_s,
                                    peak_vram_gib=float(progress.get("peak_vram_gib", 0.0)),
                                    cache_hits=int(progress.get("hit_count", len(progress.get("hit_steps", [])))),
                                    hit_steps=progress.get("hit_steps", []),
                                    cond_cache_hit=bool(status.get("cond_cache_hit", False)),
                                    job_id=safe_job_id,
                                    created_at=t_job,
                                )
                            )
                        except OSError:
                            meta_file = ""
                    final_state = "done" if job_ok else (
                        "cancelled" if err_msg.startswith("JobCancelledError:") else "failed"
                    )
                    hits = int(progress.get("hit_count", len(progress.get("hit_steps", []))))
                    final_updates = {
                        "job_id": safe_job_id,
                        "state": final_state,
                        "cache_hits": hits,
                        "hit_count": hits,
                        "hit_steps": list(progress.get("hit_steps", [])),
                        "peak_vram_gib": float(progress.get("peak_vram_gib", 0.0)),
                        "denoise_s": round(denoise_s, 3),
                        "decode_s": round(decode_s, 3),
                        "wall_s": round(wall_s, 3),
                        "output_file": str(out_p) if (job_ok and out_p is not None) else "",
                        "meta_file": meta_file,
                        "error": "" if job_ok else err_msg[:500],
                        "finished_at": time.time(),
                    }
                    try:
                        _merge_job_status(serve_status / f"{safe_job_id}.json", final_updates)
                    except OSError:
                        pass
                # Archive claimed file independently of status/meta failures.
                try:
                    if claimed.exists():
                        if job_ok:
                            claimed.replace(serve_done / claimed.name)
                        else:
                            try:
                                obj = json.loads(claimed.read_text(encoding="utf-8"))
                                if isinstance(obj, dict):
                                    obj["_error"] = err_msg
                                    (serve_failed / claimed.name).write_text(
                                        json.dumps(obj, indent=2), encoding="utf-8"
                                    )
                                    claimed.unlink(missing_ok=True)
                                else:
                                    claimed.replace(serve_failed / claimed.name)
                            except Exception:
                                claimed.replace(serve_failed / claimed.name)
                except OSError:
                    pass
            idle_since = time.time()
            last_hb = time.time()
            _write_worker_status("sleeping" if holder is None else "ready", None, holder)
            parallel.barrier()

        # Clean shutdown: release resident DiT and tear down PG
        _write_worker_status("stopped", None, None)
        if holder is not None:
            holder.release()
            del holder
        gc.collect()
        torch.cuda.empty_cache()
        parallel.barrier()
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    # Stage 3: Denoise all jobs back-to-back, saving CPU latents for decode
    # Multi-clip batches distribute decode across all ranks (latents are replicated after seq.forward).
    parallel_decode = len(jobs) > 1 and ws > 1
    parallel_single_decode = False
    if len(jobs) == 1 and ws > 1 and job_grids[0][2][1] >= 4 * ws:
        if args.no_parallel_single_decode:
            parallel_single_decode = False
        elif args.parallel_single_decode:
            parallel_single_decode = True
        else:
            parallel_single_decode = max_valid >= 40000
    decoded_inputs: list[tuple[int, dict, torch.Tensor, torch.Tensor, float]] = []
    my_decoded_inputs: list[tuple[int, dict, torch.Tensor, torch.Tensor, float]] = []
    single_clip_payload = None
    progress_map: dict[int, dict] = {}
    for j_idx, (job, cond, (T, A, grid)) in enumerate(zip(jobs, conds, job_grids)):
        pstate: dict = {"hit_steps": [], "hit_count": 0, "peak_vram_gib": 0.0}
        progress_map[j_idx] = pstate
        video_cpu, audio_cpu, denoise_s = _denoise_one_job(
            holder=holder,
            job=job,
            cond=cond,
            T=T,
            A=A,
            grid=grid,
            ec=ec,
            args=args,
            device=device,
            parallel=parallel,
            attn_mod=attn_mod,
            Sequence=Sequence,
            References=References,
            sample_noise=sample_noise,
            _shift=_shift,
            verbose=True,
            progress_cb=pstate.update,
        )
        if parallel_decode:
            if j_idx % ws == parallel.rank():
                my_decoded_inputs.append((j_idx, job, video_cpu, audio_cpu, denoise_s))
        elif parallel_single_decode:
            single_clip_payload = (j_idx, job, video_cpu, audio_cpu, denoise_s)
        elif parallel.is_main():
            decoded_inputs.append((j_idx, job, video_cpu, audio_cpu, denoise_s))

    # Broadcast Rank 0's per-job metrics to all ranks BEFORE NCCL teardown so Ranks 1-3
    # write accurate peak_vram_gib/cache_hits/hit_steps/denoise_s in .meta.json.
    if dist.is_available() and dist.is_initialized():
        progress_map = parallel.broadcast_object(progress_map)

    # Release DiT across all ranks so decoding gets full 79 GiB VRAM per GPU
    holder.release()
    del holder
    gc.collect()
    torch.cuda.empty_cache()
    parallel.barrier()

    # Single-clip 4-GPU spatial-strip parallel Stage 4 video decode
    if parallel_single_decode and single_clip_payload is not None:
        j_idx, job, video_cpu, audio_cpu, denoise_s = single_clip_payload
        out_p = Path(job["output"]).expanduser().resolve()
        strip_tag = None
        strip_dir_str = None
        if parallel.rank() == 0:
            strip_tag = f"{os.getpid()}_{int(time.time() * 1000)}"
            strip_dir_str = str(
                _strip_ipc_dir(
                    out_p,
                    min_free_bytes=_strip_ipc_min_free_for_latent(
                        video_cpu, ws, int(ec.vae_stride[0]), int(tail_frames(job["fps"]))
                    ),
                )
            )
        strip_tag, strip_dir_str = parallel.broadcast_object((strip_tag, strip_dir_str))
        is_main_rank = parallel.is_main()
        strip_dir = Path(strip_dir_str)
        try:
            parallel.barrier()
            t_dec = time.time()
            strip_err = None
            try:
                turbo_vae = get_turbo_vaed(str(models_root / "turbo_vae"), device, torch.bfloat16)
                try:
                    _decode_rank_strip(
                        turbo_vae, job, video_cpu, device, parallel.rank(), ws,
                        tail_frames(job["fps"]), args.decode_tile_size, out_p, strip_tag, strip_dir,
                    )
                finally:
                    del turbo_vae
                    gc.collect()
                    torch.cuda.empty_cache()
            except Exception as exc:
                strip_err = f"{type(exc).__name__}: {exc}"
                print(f"[magi2-4gpu] Rank {parallel.rank()} strip decode failed: {strip_err}", flush=True)
            parallel.barrier()
            # Collect per-rank strip errors BEFORE tearing down NCCL so Rank 0 reports the exact failing rank.
            all_errs = [None] * ws
            if dist.is_available() and dist.is_initialized():
                dist.all_gather_object(all_errs, strip_err)
            else:
                all_errs[parallel.rank()] = strip_err
            first_err = next(((k, e) for k, e in enumerate(all_errs) if e is not None), None)
            if dist.is_initialized():
                dist.destroy_process_group()
            if first_err is not None:
                raise RuntimeError(f"Rank {first_err[0]} strip decode failed: {first_err[1]}")
            if is_main_rank:
                _blend_and_save_single_clip(
                    job, audio_cpu, ws, device, models_root, out_p, denoise_s, strip_tag, strip_dir
                )
                if args.save_meta:
                    ps = progress_map.get(j_idx, {})
                    _write_job_meta(
                        out_p,
                        job=job,
                        args=args,
                        denoise_s=float(ps.get("denoise_s", denoise_s)),
                        decode_s=time.time() - t_dec,
                        wall_s=time.time() - t_total,
                        peak_vram_gib=float(ps.get("peak_vram_gib", 0.0)),
                        cache_hits=int(ps.get("hit_count", len(ps.get("hit_steps", [])))),
                        hit_steps=ps.get("hit_steps", []),
                        cond_cache_hit=bool(conds[j_idx].get("_cond_cache_hit", False)) if conds else False,
                        created_at=t_total,
                    )
                print(
                    f"[magi2-4gpu] Rank 0 finished 1 clip(s) | decode={time.time() - t_dec:.1f}s | "
                    f"wall_total={time.time() - t_total:.1f}s",
                    flush=True,
                )
        finally:
            if is_main_rank:
                _cleanup_strip_files(strip_dir, strip_tag)
        return 0

    # Tear down NCCL BEFORE uneven Stage 4 decode; torchrun cleanly joins all worker exits.
    my_rank = parallel.rank()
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
            for _j_idx, job, video_cpu, _, _ in decode_items:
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
            for (j_idx, job, _, audio_cpu, denoise_s), frames_u8 in zip(decode_items, frames_list):
                wav = audio_vae.decode(audio_cpu.to(device)).T.float().cpu().numpy()
                out_p = Path(job["output"]).expanduser().resolve()
                _save_mp4(frames_u8, wav, job["fps"], sr, out_p)
                if args.save_meta:
                    ps = progress_map.get(j_idx, {})
                    _write_job_meta(
                        out_p,
                        job=job,
                        args=args,
                        denoise_s=float(ps.get("denoise_s", denoise_s)),
                        decode_s=time.time() - t_dec,
                        wall_s=time.time() - t_total,
                        peak_vram_gib=float(ps.get("peak_vram_gib", 0.0)),
                        cache_hits=int(ps.get("hit_count", len(ps.get("hit_steps", [])))),
                        hit_steps=ps.get("hit_steps", []),
                        cond_cache_hit=bool(conds[j_idx].get("_cond_cache_hit", False)) if conds else False,
                        created_at=t_total,
                    )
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
            f"[magi2-4gpu] Rank {my_rank} finished {len(decode_items)} clip(s) | "
            f"decode={time.time() - t_dec:.1f}s | wall_total={time.time() - t_total:.1f}s",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
