#!/usr/bin/env python3
"""Per-Operator CUDA-Event Profiler & ABBA Numerical Parity Gate for MAGI-2 4x CMP 170HX."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch
import torch.distributed as dist

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from magi2_4gpu import sm80_ext
from magi2_4gpu.run_4gpu import _pin_rank_to_local_numa
from magi2_4gpu.w4a8_ep4 import DistributedW4A8Magi2, _import_comfy_backend, setup_import_paths


@torch.no_grad()
def main() -> int:
    root_default = os.environ.get("MAGI2_ROOT", str(_HERE.parent))
    models_default = os.environ.get("MAGI2_MODELS_DIR", "./models/magi2-w4a8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--magi2-dir", default=os.environ.get("MAGI2_DIR", f"{root_default}/MAGI-2"))
    ap.add_argument("--comfy-dir", default=os.environ.get("MAGI2_COMFY_DIR", f"{root_default}/MAGI-2-ComfyUI"))
    ap.add_argument("--models-root", default=models_default)
    ap.add_argument("--epb", type=int, default=32)
    ap.add_argument("--token-chunk", type=int, default=8192)
    ap.add_argument("--save-out", default="")
    ap.add_argument("--compare-out", default="")
    ap.add_argument("--moe-int8", action="store_true", help="Enable Track B1 fused W4A8 INT8 MoE engine (default ON in v0.2)")
    ap.add_argument("--no-moe-int8", action="store_true", help="Disable Track B1 INT8 MoE (use BF16 MoE; sets MAGI2_MOE_INT8=0)")
    ap.add_argument("--sage-attn", action="store_true", help="Enable Track B2 SM80 u8xs8 SageAttention H8 (default ON in v0.2)")
    ap.add_argument("--flash-attn", action="store_true", help="Force Flash H8 BF16 attention (sets MAGI2_SAGE_ATTN=0)")
    ap.add_argument("--no-pipe-a2a", action="store_true", help="Disable Track A pipelined A2A (MAGI2_PIPE_A2A=0)")
    ap.add_argument(
        "--min-cosine", type=float, default=0.0,
        help="Fail with exit code 1 if v_video or v_audio cosine is NaN or below this threshold when --compare-out is set",
    )
    # v0.3 feature flags (synchronized to env BEFORE loading DiT)
    ap.add_argument("--sage-sparse", action="store_true", help="Enable native block-sparse Sage-2 v4 (sets MAGI2_SAGE_SPARSE=1)")
    ap.add_argument("--sage-top-p", type=float, default=None, help="Block-sparse cumulative mass threshold (sets MAGI2_SAGE_TOP_P)")
    ap.add_argument("--sage-local-radius", type=int, default=None, help="Block-sparse local block radius (sets MAGI2_SAGE_LOCAL_RADIUS)")
    ap.add_argument("--no-sage-v4", action="store_true", help="Disable 2-CTA Sage-2 v4 (sets MAGI2_SAGE_V4=0)")
    ap.add_argument("--no-moe-v2", action="store_true", help="Disable single-pass fused MoE INT8 v2 (sets MAGI2_MOE_V2=0)")
    ap.add_argument("--no-attn-4chunk", action="store_true", help="Disable 4-chunk attention pipeline (sets MAGI2_ATTN_4CHUNK=0)")
    ap.add_argument("--a2a-fp8", action="store_true", help="Enable cross-island FP8 A2A (sets MAGI2_A2A_FP8=1)")
    ap.add_argument("--no-w4a16-cpp", action="store_true", help="Disable zero-copy C++ W4A16 dense linear (sets MAGI2_W4A16_CPP=0)")
    # v0.4 feature flags (synchronized to env BEFORE loading DiT)
    ap.add_argument("--no-moe-v3", action="store_true", help="Disable Track D1 fused MoE v3 (sets MAGI2_MOE_V3=0)")
    ap.add_argument("--no-moe-v31", action="store_true", help="Disable v0.4.1 per-token INT8 MoE v3.1 (sets MAGI2_MOE_V31=0)")
    ap.add_argument("--no-moe-v3-gpu-plan", action="store_true", help="Disable zero-host-sync GPU batch plan v2 (sets MAGI2_MOE_V3_GPU_PLAN=0)")
    ap.add_argument("--moe-v3-down-tile", type=int, default=-1, help="Force MoE v3 down tile mode (sets MAGI2_MOE_V3_DOWN_TILE if >=0)")
    ap.add_argument("--no-split-proj", action="store_true", help="Disable Track D3 split projections (sets MAGI2_SPLIT_PROJ=0)")
    ap.add_argument("--sage-sparse-bn64", action="store_true", help="Force BN=64 sparse Sage-2 v4.1 (sets MAGI2_SAGE_SPARSE_BN64=1)")
    # v0.5 feature flags (synchronized to env BEFORE loading DiT)
    ap.add_argument(
        "--a2a-i8", default=None, choices=["0", "off", "h2s", "all"],
        help="Cross-island INT8 grp128 A2A mode (sets MAGI2_A2A_I8)",
    )
    ap.add_argument("--no-a2a-i8", action="store_true", help="Disable INT8 grp128 cross-island A2A (sets MAGI2_A2A_I8=0)")
    ap.add_argument(
        "--no-split-out", action="store_true",
        help="Disable tail-split linear_proj/merge_linear (sets MAGI2_SPLIT_OUT=0)",
    )
    ap.add_argument("--no-moe-v32", action="store_true", help="Disable MoE v3.2 INT8 Tmp_h staging (sets MAGI2_MOE_V32=0)")
    ap.add_argument("--moe-v32", action="store_true", help="Enable opt-in MoE v3.2 INT8 Tmp_h staging (sets MAGI2_MOE_V32=1)")
    ap.add_argument(
        "--step-idx", type=int, default=1,
        help="Step index assigned to holder._step_idx before profiling Step 2 (use e.g. 4 with --sage-step-schedule)",
    )
    ap.add_argument(
        "--moe-gu-sim64", action="store_true",
        help="Force 1-pass simultaneous Gate+Up 64+64: sim64_bf16 on MoE v3.1 (default ON) or sim64_i8 on v3.2 (sets MAGI2_MOE_GU_SIM64=1)",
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
        help="Enable step-adaptive sparse schedule (sets MAGI2_SAGE_STEP_SCHEDULE=1)",
    )
    # v0.6 feature flags (synchronized to env BEFORE loading DiT)
    ap.add_argument(
        "--a2a-fp8-mixed", default=None, choices=["0", "off", "h2s", "all"],
        help="Modality-aware mixed-precision cross-island A2A mode (sets MAGI2_A2A_FP8_MIXED; default: off)",
    )
    ap.add_argument("--no-a2a-fp8-mixed", action="store_true", help="Disable modality-aware mixed-precision A2A (sets MAGI2_A2A_FP8_MIXED=0)")
    ap.add_argument("--no-single-slot-offload", action="store_true", help="Disable v0.6 single-slot offload (sets MAGI2_SINGLE_SLOT_OFFLOAD=0)")
    ap.add_argument("--moe-w4-fused", action="store_true", help="Enable Track F3 fused on-the-fly W4A8 MoE (sets MAGI2_MOE_W4_FUSED=1)")
    ap.add_argument("--no-moe-w4-fused", action="store_true", help="Disable Track F3 fused on-the-fly W4A8 MoE (sets MAGI2_MOE_W4_FUSED=0)")
    ap.add_argument("--w4a8-cpp", action="store_true", help="Enable Track F4 native C++ W4A8 INT8 dense linear (sets MAGI2_W4A8_CPP=1)")
    ap.add_argument("--no-w4a8-cpp", action="store_true", help="Disable Track F4 native C++ W4A8 INT8 dense linear (sets MAGI2_W4A8_CPP=0)")
    ap.add_argument("--sage-mask-reuse", action="store_true", help="Enable Track F5b cross-step sparse block-mask reuse (sets MAGI2_SAGE_MASK_REUSE=1)")
    ap.add_argument("--sage-mask-reuse-interval", type=int, default=None, help="Mask reuse interval (sets MAGI2_SAGE_MASK_REUSE_INTERVAL)")
    ap.add_argument("--sage-mask-reuse-start", type=int, default=None, help="First step index allowed to reuse masks (sets MAGI2_SAGE_MASK_REUSE_START)")
    ap.add_argument(
        "--resident-moe-layers", type=int, default=36,
        help="Resident MoE layers (36 default; use 34 to benchmark single-slot offload at 720p)",
    )
    # v0.7 feature flags (synchronized to env BEFORE loading DiT)
    ap.add_argument(
        "--sage-layer-schedule", action="store_true",
        help="Enable Track G2 layer-adaptive 2D block-sparse schedule (sets MAGI2_SAGE_LAYER_SCHEDULE=1)",
    )
    ap.add_argument(
        "--no-sage-layer-schedule", action="store_true",
        help="Disable Track G2 layer-adaptive 2D block-sparse schedule (sets MAGI2_SAGE_LAYER_SCHEDULE=0)",
    )
    args = ap.parse_args()
    if args.no_pipe_a2a:
        os.environ["MAGI2_PIPE_A2A"] = "0"
    if args.no_moe_int8:
        os.environ["MAGI2_MOE_INT8"] = "0"
    if args.flash_attn:
        os.environ["MAGI2_SAGE_ATTN"] = "0"
    # v0.3 env synchronization BEFORE DiT load
    if args.sage_sparse:
        os.environ["MAGI2_SAGE_SPARSE"] = "1"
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
    if args.no_w4a16_cpp:
        os.environ["MAGI2_W4A16_CPP"] = "0"
    # v0.4 env synchronization BEFORE DiT load
    if args.no_moe_v3:
        os.environ["MAGI2_MOE_V3"] = "0"
    if args.no_moe_v31:
        os.environ["MAGI2_MOE_V31"] = "0"
    if args.no_moe_v3_gpu_plan:
        os.environ["MAGI2_MOE_V3_GPU_PLAN"] = "0"
    if args.moe_v3_down_tile >= 0:
        os.environ["MAGI2_MOE_V3_DOWN_TILE"] = str(args.moe_v3_down_tile)
    if args.no_split_proj:
        os.environ["MAGI2_SPLIT_PROJ"] = "0"
    if args.sage_sparse_bn64:
        os.environ["MAGI2_SAGE_SPARSE_BN64"] = "1"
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
    if args.sage_mask_reuse:
        os.environ["MAGI2_SAGE_MASK_REUSE"] = "1"
    if args.sage_mask_reuse_interval is not None:
        os.environ["MAGI2_SAGE_MASK_REUSE_INTERVAL"] = str(args.sage_mask_reuse_interval)
    if args.sage_mask_reuse_start is not None:
        os.environ["MAGI2_SAGE_MASK_REUSE_START"] = str(args.sage_mask_reuse_start)
    # v0.7 env synchronization BEFORE DiT load
    if args.no_sage_layer_schedule:
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "0"
    elif args.sage_layer_schedule:
        os.environ["MAGI2_SAGE_LAYER_SCHEDULE"] = "1"

    magi2_dir = str(Path(args.magi2_dir).expanduser().resolve())
    comfy_dir = str(Path(args.comfy_dir).expanduser().resolve())
    models_root = Path(args.models_root).expanduser().resolve()
    setup_import_paths(magi2_dir, comfy_dir, enable_fused_mhc=True)

    from inference.common.magi2_config import load_config
    from inference.infra import parallel
    from inference.model import magi2 as magi2_mod
    from inference.pipeline.data_proxy import References, Sequence
    from inference.pipeline.pipeline import _shift, latent_lengths, sample_noise

    device = parallel.init_distributed()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    _pin_rank_to_local_numa(local_rank)
    is_main = parallel.is_main()

    def _v02_flag(name: str, default: bool = False) -> bool:
        fn = getattr(sm80_ext, name, None)
        try:
            return bool(fn()) if callable(fn) else default
        except Exception:
            return default

    def _v03_val(name: str, default=None):
        fn = getattr(sm80_ext, name, None)
        try:
            return fn() if callable(fn) else default
        except Exception:
            return default

    pipe_a2a = _v02_flag("sm80_pipe_a2a_enabled")
    moe_int8 = (
        (not args.no_moe_int8)
        and (bool(args.moe_int8) or _v02_flag("sm80_moe_int8_enabled"))
        and sm80_ext.sm80_cpp_enabled()
    )
    sage_attn = (
        (not args.flash_attn)
        and (bool(args.sage_attn) or _v02_flag("sm80_sage_attn_enabled"))
        and sm80_ext.sm80_cpp_enabled()
    )
    vram_cache = _v02_flag("sm80_vram_cache_enabled")
    sage_v4 = _v02_flag("sm80_sage_v4_enabled")
    sage_sparse = _v02_flag("sm80_sage_sparse_enabled") and sage_v4
    sage_top_p = _v03_val("sm80_sage_top_p", args.sage_top_p)
    sage_local_radius = _v03_val("sm80_sage_local_radius", 16)
    moe_v2 = _v02_flag("sm80_moe_v2_enabled") and moe_int8
    attn_4chunk = _v02_flag("sm80_attn_4chunk_enabled") and pipe_a2a
    a2a_fp8 = _v02_flag("sm80_a2a_fp8_enabled")
    cache_i8 = _v02_flag("sm80_cache_i8_vram_enabled")
    w4a16_cpp = _v02_flag("sm80_w4a16_cpp_enabled")
    moe_v3 = _v02_flag("sm80_moe_v3_enabled") and moe_int8 and not moe_v2
    moe_v32 = _v02_flag("sm80_moe_v32_enabled") and moe_int8 and not moe_v2 and not moe_v3
    moe_v31 = _v02_flag("sm80_moe_v31_enabled") and moe_int8 and not moe_v2 and not moe_v3 and not moe_v32
    moe_v3_gpu_plan = _v02_flag("sm80_moe_v3_gpu_plan_enabled") and moe_v3
    moe_v3_down_tile = _v03_val("sm80_moe_v3_down_tile_mode", 0)
    split_proj = _v03_val("sm80_split_proj_mode", "off")
    sparse_bn64 = os.environ.get("MAGI2_SAGE_SPARSE_BN64", "0").strip() == "1"
    a2a_i8 = _v03_val("sm80_a2a_i8_mode", "off")
    split_out = _v02_flag("sm80_split_out_enabled")
    moe_gu_sim64 = _v02_flag("sm80_moe_gu_sim64_enabled") and (moe_v31 or moe_v32)
    sage_step_sched = _v02_flag("sm80_sage_step_schedule_enabled") and sage_sparse
    single_slot_offload = _v02_flag("sm80_single_slot_offload_enabled", True)
    a2a_fp8_mixed = _v03_val(
        "sm80_a2a_fp8_mixed_mode", os.environ.get("MAGI2_A2A_FP8_MIXED", "off").strip().lower() or "off"
    )
    moe_w4_fused = (
        _v02_flag("sm80_moe_w4_fused_enabled", False)
        and moe_int8
        and not (moe_v2 or moe_v3 or moe_v32)
    )
    moe_async_unpack = (
        _v02_flag("sm80_moe_async_unpack_enabled") and (moe_v31 or moe_v32) and not moe_w4_fused
    )
    w4a8_cpp = _v02_flag("sm80_w4a8_cpp_enabled", False)
    sage_mask_reuse = _v02_flag("sm80_sage_mask_reuse_enabled", False) and sage_sparse
    sage_layer_sched = _v02_flag("sm80_sage_layer_schedule_enabled", False) and sage_sparse

    if is_main:
        print(
            f"\n=== 4-GPU 540P 1-STEP PROFILER | sm80_cpp={sm80_ext.sm80_cpp_enabled()} "
            f"a2a={sm80_ext.sm80_a2a_enabled()} epb={args.epb} tchunk={args.token_chunk} | "
            f"v0.2: pipe_a2a={pipe_a2a} moe_int8={moe_int8} sage_attn={sage_attn} "
            f"vram_cache={vram_cache} | "
            f"v0.3: sage_v4={sage_v4} sage_sparse={sage_sparse} top_p={sage_top_p} "
            f"local_radius={sage_local_radius} moe_v2={moe_v2} attn_4chunk={attn_4chunk} "
            f"a2a_fp8={a2a_fp8} cache_i8={cache_i8} w4a16_cpp={w4a16_cpp} | "
            f"v0.4: moe_v3={moe_v3} moe_v31={moe_v31} gpu_plan={moe_v3_gpu_plan} "
            f"down_tile={moe_v3_down_tile} split_proj={split_proj} sparse_bn64={sparse_bn64} | "
            f"v0.5: a2a_i8={a2a_i8} split_out={split_out} moe_v32={moe_v32} "
            f"sim64={moe_gu_sim64} async_unpack={moe_async_unpack} step_sched={sage_step_sched} | "
            f"v0.6: a2a_fp8_mixed={a2a_fp8_mixed} single_slot={single_slot_offload} "
            f"moe_w4={moe_w4_fused} w4a8_cpp={w4a8_cpp} mask_reuse={sage_mask_reuse} "
            f"res_layers={args.resident_moe_layers} | "
            f"v0.7: layer_sched={sage_layer_sched} ===",
            flush=True,
        )

    os.environ["MAGI2_CKPT_ROOT"] = str(models_root)
    cfg = load_config(f"{magi2_dir}/configs/magi2.json")
    ec = cfg.evaluation_config

    holder = DistributedW4A8Magi2.load(
        cfg.arch_config,
        sharded_dir=models_root / "w4a8_sharded",
        comfy_dir=comfy_dir,
        device=device,
        resident_moe_layers=max(0, min(36, int(args.resident_moe_layers))),
        experts_per_batch=args.epb,
        token_chunk=args.token_chunk,
        linear_mode="hybrid",
        cache_mode="Off",
        total_steps=2,
        moe_int8=(False if args.no_moe_int8 else (True if args.moe_int8 else None)),
    )

    prof_on = [False]
    events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)

    def _rec(name: str, fn):
        if not prof_on[0]:
            return fn()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        events[name].append((e0, e1))
        return out

    # Wrap parallel collectives & fused attention comm/flash
    orig_s2h = parallel.seq_to_head
    orig_h2s = parallel.head_to_seq
    cur_stage = ["other"]

    parallel.seq_to_head = lambda x: _rec(f"{cur_stage[0]}_comm_s2h", lambda: orig_s2h(x))
    parallel.head_to_seq = lambda x: _rec(f"{cur_stage[0]}_comm_h2s", lambda: orig_h2s(x))

    orig_attn_a2a = holder._attn_a2a
    holder._attn_a2a = lambda r, s, is_s2h=True: _rec(
        "attn_comm_s2h" if is_s2h else "attn_comm_h2s", lambda: orig_attn_a2a(r, s, is_s2h)
    )
    orig_flash_hnd = holder._flash_h8_hnd
    holder._flash_h8_hnd = lambda *a, **kw: _rec("attn_flash_h8", lambda: orig_flash_hnd(*a, **kw))

    orig_attn_fn = magi2_mod.attention_with_sinks
    magi2_mod.attention_with_sinks = lambda *a, **kw: _rec("attn_flash_h8", lambda: orig_attn_fn(*a, **kw))

    for layer in holder.model.block.layers:
        orig_mhc_a_pre = layer.mhc_attn.pre
        layer.mhc_attn.pre = lambda s, ctx, f=orig_mhc_a_pre: _rec("mhc_pre", lambda: f(s, ctx))
        orig_mhc_m_pre = layer.mhc_mlp.pre
        layer.mhc_mlp.pre = lambda s, ctx, f=orig_mhc_m_pre: _rec("mhc_pre", lambda: f(s, ctx))

        orig_attn_fwd = layer.attention.forward
        def _mk_attn(f):
            def _f(x, rope, ctx):
                cur_stage[0] = "attn"
                return _rec("attn_total", lambda: f(x, rope, ctx))
            return _f
        layer.attention.forward = _mk_attn(orig_attn_fwd)

        orig_qkv_fwd = layer.attention.linear_qkv.forward
        # _fwd_split calls local closures via forward; 4-chunk Sage calls _fwd_split_pair directly.
        # Wrap forward unconditionally, plus both tuple elements when split W_qkv is active.
        layer.attention.linear_qkv.forward = lambda *a, _f=orig_qkv_fwd, **kw: _rec(
            "attn_qkv_proj", lambda: _f(*a, **kw)
        )
        orig_qkv_pair = getattr(layer.attention.linear_qkv, "_fwd_split_pair", None)
        if isinstance(orig_qkv_pair, tuple) and len(orig_qkv_pair) == 2 and all(
            callable(p) for p in orig_qkv_pair
        ):
            # Track D3 split W_qkv is a 2-tuple (part0, part1); wrap BOTH elements.
            layer.attention.linear_qkv._fwd_split_pair = tuple(
                (lambda *a, _f=p, **kw: _rec("attn_qkv_proj", lambda: _f(*a, **kw)))
                for p in orig_qkv_pair
            )

        orig_out_proj_fwd = layer.attention.linear_proj.forward
        layer.attention.linear_proj.forward = lambda *a, _f=orig_out_proj_fwd, **kw: _rec(
            "attn_out_proj", lambda: _f(*a, **kw)
        )
        orig_out_pair = getattr(layer.attention.linear_proj, "_fwd_split_k_pair", None)
        if isinstance(orig_out_pair, tuple) and len(orig_out_pair) == 2 and all(
            callable(p) for p in orig_out_pair
        ):
            # v0.5 Track E1 tail-split W_proj is a 2-tuple (part012, part3); wrap BOTH elements.
            layer.attention.linear_proj._fwd_split_k_pair = tuple(
                (lambda *a, _f=p, **kw: _rec("attn_out_proj", lambda: _f(*a, **kw)))
                for p in orig_out_pair
            )

        orig_mlp_fwd = layer.mlp.forward
        is_moe = hasattr(layer.mlp, "moe_mlp")
        def _mk_mlp(f, moe_flag):
            def _f(x, ctx):
                cur_stage[0] = "moe" if moe_flag else "dense"
                return _rec("moe_mlp_total" if moe_flag else "dense_mlp_total", lambda: f(x, ctx))
            return _f
        layer.mlp.forward = _mk_mlp(orig_mlp_fwd, is_moe)

        if is_moe:
            moe = layer.mlp.moe_mlp
            orig_route = moe._route
            moe._route = lambda x, f=orig_route: _rec("moe_route", lambda: f(x))
            orig_exp = moe._experts
            moe._experts = lambda x, p, i, f=orig_exp: _rec("moe_experts_total", lambda: f(x, p, i))
            orig_split = layer.mlp.split_linear.forward
            orig_split_pair = getattr(layer.mlp.split_linear, "_fwd_split_pair", None)

            def _mk_split(f):
                def _f(x, s=None, *a, **kw):
                    return _rec("moe_split_merge", lambda: f(x, s, *a, **kw))
                return _f

            layer.mlp.split_linear.forward = _mk_split(orig_split)
            if isinstance(orig_split_pair, tuple) and len(orig_split_pair) == 2 and all(
                callable(p) for p in orig_split_pair
            ):
                # Track D3 _fwd_split_pair is a 2-tuple (part0, part1), not a single callable.
                # Wrap BOTH elements so moe_split_merge reports 36*2 + 36 = 108 calls with SPLIT_PROJ=all.
                layer.mlp.split_linear._fwd_split_pair = tuple(
                    (lambda *a, _f=p, **kw: _rec("moe_split_merge", lambda: _f(*a, **kw)))
                    for p in orig_split_pair
                )
            elif callable(orig_split_pair):
                # Preserve (and time) the Track D3 split-pair attribute; never drop it when wrapping forward.
                layer.mlp.split_linear._fwd_split_pair = lambda *a, _f=orig_split_pair, **kw: _rec(
                    "moe_split_merge", lambda: _f(*a, **kw)
                )
            orig_merge = layer.mlp.merge_linear.forward
            layer.mlp.merge_linear.forward = lambda x, s=None, f=orig_merge: _rec("moe_split_merge", lambda: f(x, s))
            orig_merge_pair = getattr(layer.mlp.merge_linear, "_fwd_split_k_pair", None)
            if isinstance(orig_merge_pair, tuple) and len(orig_merge_pair) == 2 and all(
                callable(p) for p in orig_merge_pair
            ):
                # v0.5 Track E1 tail-split W_merge is a 2-tuple (part012, part3); wrap BOTH elements.
                layer.mlp.merge_linear._fwd_split_k_pair = tuple(
                    (lambda *a, _f=p, **kw: _rec("moe_split_merge", lambda: _f(*a, **kw)))
                    for p in orig_merge_pair
                )

    # Instrument C++ and Triton MoE kernels
    import magi2_4gpu.w4a8_ep4 as ep4_mod
    for mod, kname, tag in [
        (ep4_mod, "unpack_w4a8_indexed_triton", "moe_unpack"),
        (ep4_mod, "grouped_mm_sm80", "moe_grouped_mm"),
        (ep4_mod, "fused_swiglu7_hadamard_triton", "moe_swiglu_had"),
        (ep4_mod, "weighted_scatter_add_triton", "moe_scatter"),
        (sm80_ext, "unpack_w4a8_indexed_cpp", "moe_unpack"),
        (sm80_ext, "moe_gemm_4stream_cpp", "moe_grouped_mm"),
        (sm80_ext, "swiglu7_fwht256_cpp", "moe_swiglu_had"),
        (sm80_ext, "weighted_scatter_add_cpp", "moe_scatter"),
        (sm80_ext, "gather_rows_cpp", "moe_gather"),
        (sm80_ext, "fwht256_cpp", "moe_fwht_in"),
    ]:
        orig_k = getattr(mod, kname)
        setattr(mod, kname, lambda *a, _f=orig_k, _t=tag, **kw: _rec(_t, lambda: _f(*a, **kw)))

    # Instrument v0.2 sm80_ext wrappers (guarded so older .so/wrappers stay resilient)
    for kname, tag in [
        ("qkv_norm_rope_pack_s2h_chunk_cpp", "attn_qkv_pack"),
        ("sage_attn_d128_cpp", "attn_sage_h8"),
        ("unpack_w4a8_to_i8_cpp", "moe_unpack_i8"),
        ("moe_gate_up_swiglu_fwht_i8_cpp", "moe_gu_swiglu_i8"),
        ("moe_down_i8_blk256_cpp", "moe_dn_i8"),
        ("moe_count_and_perm_e256_cpp", "moe_count_perm"),
        ("weighted_scatter_add_i32_cpp", "moe_scatter"),
        ("gather_rows_i32_cpp", "moe_gather"),
        ("gather_rows_i8_blk256_cpp", "moe_gather"),
        ("fwht256_to_i8_blk256_cpp", "moe_fwht_in"),
        ("moe_route_exact_1head_cpp", "moe_route"),
        ("dual_island_all_to_all_async", "a2a_async_enq"),
        ("dual_island_all_to_all_wait", "a2a_wait"),
        ("h2s_perm_sigmoid_gate_chunk_cpp", "attn_h2s_gate"),
        ("moe_extract_head_s2h_cpp", "moe_head_pack"),
        ("moe_insert_head_h2s_cpp", "moe_head_pack"),
        ("linear_2part_bf16_cpp", "attn_linear_g"),
        # v0.3 wrappers (guarded via hasattr)
        ("moe_gate_up_swiglu_fwht_i8_v2_cpp", "moe_gu_v2"),
        ("moe_down_i8_grp256_cpp", "moe_dn_grp256"),
        ("moe_build_batch_plan_gpu_cpp", "moe_gpu_plan"),
        ("sage_attn_from_packed_qkv_d128_cpp", "sage_v4_packed"),
        ("sage_attn_v4_d128_cpp", "sage_v4_hnd"),
        ("dual_island_all_to_all_fp8", "a2a_fp8_sync"),
        ("dual_island_all_to_all_async_fp8", "a2a_fp8_enq"),
        ("w4a16_linear_bf16_cpp", "w4a16_cpp"),
        # v0.4 Track D1 wrappers (guarded via hasattr)
        ("moe_build_batch_plan_gpu_v2_cpp", "moe_plan_v2"),
        ("moe_gate_up_swiglu_fwht_i8_v3_cpp", "moe_gu_v3"),
        ("moe_down_scatter_i8_v3_cpp", "moe_dn_scatter_v3"),
        # v0.4.1 MoE v3.1 wrappers (guarded via hasattr)
        ("moe_gate_up_swiglu_fwht_i8_v31_cpp", "moe_gu_v31"),
        ("moe_down_scatter_i8_64x256_pertok_cpp", "moe_dn_scatter_v31"),
        # v0.5 Track E1/E2 wrappers (guarded via hasattr)
        ("h2s_perm_sigmoid_gate_chunk_strided_cpp", "attn_h2s_gate"),
        ("dual_island_all_to_all_i8", "a2a_i8_sync"),
        ("dual_island_all_to_all_async_i8", "a2a_i8_enq"),
        # v0.6 Track F1/F3/F4/F5b wrappers (guarded via hasattr)
        ("moe_gate_up_swiglu_fwht_w4_sim64_cpp", "moe_gu_w4_sim64"),
        ("moe_down_scatter_w4_64x256_pertok_cpp", "moe_down_w4_scatter"),
        ("w4a8_linear_i8_bf16_cpp", "w4a8_linear_cpp"),
        ("sage_attn_from_packed_qkv_d128_v2_cpp", "sage_v4_packed_v2"),
        ("dual_island_all_to_all_fp8_mixed", "a2a_fp8_mixed"),
        ("dual_island_all_to_all_async_fp8_mixed", "a2a_fp8_mixed"),
    ]:
        if hasattr(sm80_ext, kname):
            orig_k = getattr(sm80_ext, kname)
            setattr(sm80_ext, kname, lambda *a, _f=orig_k, _t=tag, **kw: _rec(_t, lambda: _f(*a, **kw)))
    if hasattr(sm80_ext, "moe_gate_up_swiglu_fwht_i8_v32_cpp"):
        orig_v32_gu = sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp

        def _wrap_v32_gu(*a, _f=orig_v32_gu, **kw):
            tag = "moe_gu_sim64_bf16" if kw.get("mode", 0) == 2 else "moe_gu_v32"
            return _rec(tag, lambda: _f(*a, **kw))

        sm80_ext.moe_gate_up_swiglu_fwht_i8_v32_cpp = _wrap_v32_gu

    # Deterministic 540p 12.5fps 5s sequence (exact 32,344 valid tokens!)
    T, A = latent_lengths(5.0, 12.5, ec.vae_stride[0])
    grid = (T, 512 // ec.vae_stride[1], 896 // ec.vae_stride[2])
    g_cpu = torch.Generator().manual_seed(12345)
    text_dummy = torch.randn((1656, 5120), generator=g_cpu, dtype=torch.bfloat16).to(device)
    seq = Sequence(ec.data_proxy_config, grid=grid, fps=12.5, stride=ec.vae_stride[0], audio_len=A, text=text_dummy, refs=References(), device=device)
    video = sample_noise((1, ec.z_dim, *grid), seed=42, stream="base_video", device=device)[0]
    audio = sample_noise((1, A, 64), seed=42, stream="base_audio", device=device)[0]
    schedule = torch.linspace(1.0, 0.0, 17, dtype=torch.float32)
    video_ts = _shift(schedule, ec.shift)
    audio_ts = _shift(schedule, ec.audio_shift)
    _, attn_mod, _, _ = _import_comfy_backend(comfy_dir)

    tok = attn_mod.backend.set("Sage H8" if sage_attn else "Flash H8")
    try:
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        # Step 1 runs at _step_idx = 0 (saves Sage sparse block masks when --sage-mask-reuse-start 0).
        # Do NOT clear _sage_mask_cache between Step 1 and Step 2 so Step 2 (_step_idx = args.step_idx)
        # can reuse the saved masks bit-exactly.
        holder._step_idx = 0
        vv1, va1 = seq.forward(holder.model, video, video_ts[0].repeat(T), audio, audio_t=float(audio_ts[0]))
        torch.cuda.synchronize(device)
        if is_main:
            pk = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(f"  Warmup Step 1: {time.time() - t0:.2f}s | peak_vram={pk:.2f} GiB", flush=True)

        prof_on[0] = True
        holder._step_idx = int(args.step_idx)
        parallel.barrier()
        torch.cuda.synchronize(device)
        t1 = time.time()
        vv2, va2 = seq.forward(holder.model, video, video_ts[1].repeat(T), audio, audio_t=float(audio_ts[1]))
        torch.cuda.synchronize(device)
        step_ms = (time.time() - t1) * 1000.0
        prof_on[0] = False
    finally:
        attn_mod.backend.reset(tok)

    parity_ok = True
    try:
        if is_main:
            pk = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(f"\n  Profiled Step 2 Wall Time: {step_ms:.1f} ms (valid={seq.valid} tokens, peak_vram={pk:.2f} GiB)", flush=True)
            print(f"  {'Category':<24} {'Calls':>6} {'Total ms':>10} {'Avg ms':>9} {'% Step':>8}", flush=True)
            print("  " + "-" * 62, flush=True)
            rows = []
            for k, ev_list in events.items():
                tot = sum(e0.elapsed_time(e1) for e0, e1 in ev_list)
                rows.append((tot, k, len(ev_list)))
            for tot, k, cnt in sorted(rows, reverse=True):
                print(f"  {k:<24} {cnt:>6d} {tot:>10.1f} {tot/cnt:>9.3f} {100.0*tot/step_ms:>7.1f}%", flush=True)

            if args.save_out:
                Path(args.save_out).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"vv": vv2.float().cpu(), "va": va2.float().cpu(), "step_ms": step_ms}, args.save_out)
                print(f"\n  Saved parity snapshot -> {args.save_out}", flush=True)
            if args.compare_out:
                try:
                    ref = torch.load(args.compare_out, map_location="cpu", weights_only=True)
                except Exception as exc:
                    parity_ok = False
                    print(
                        f"  PARITY GATE FAILED: cannot load {args.compare_out}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    ref = None
                if ref is not None:
                    for tag, cur, exp in [("v_video", vv2.float().cpu(), ref["vv"]), ("v_audio", va2.float().cpu(), ref["va"])]:
                        diff = (cur - exp).abs()
                        cos = torch.nn.functional.cosine_similarity(cur.flatten(), exp.flatten(), dim=0).item()
                        rel_l2 = (diff.pow(2).sum().sqrt() / exp.pow(2).sum().sqrt().clamp(min=1e-12)).item()
                        print(
                            f"  PARITY [{tag}]: cosine={cos:.6f} | rel_L2={rel_l2:.6f} | "
                            f"mean_abs={diff.mean().item():.6f} | max_abs={diff.max().item():.5f}",
                            flush=True,
                        )
                        if not math.isfinite(cos) or cos < args.min_cosine:
                            parity_ok = False
                            print(
                                f"  PARITY GATE FAILED [{tag}]: cosine={cos:.6f} < min_cosine={args.min_cosine:.6f}",
                                flush=True,
                            )
                    print(
                        f"  SPEEDUP vs baseline ({ref['step_ms']:.1f} ms): {ref['step_ms'] / step_ms:.3f}x "
                        f"(saved {ref['step_ms'] - step_ms:.1f} ms/step!)",
                        flush=True,
                    )

        gate = torch.tensor([1 if parity_ok else 0], dtype=torch.int32, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(gate, src=0)
        failed = int(gate.item()) == 0
    finally:
        try:
            holder.release()
            if dist.is_available() and dist.is_initialized():
                parallel.barrier()
        finally:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
