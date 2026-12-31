#!/usr/bin/env python3
"""Content-addressed CPU condition cache for MAGI-2 4-GPU runner (v0.7 Track G3).

Caches encoded text / first-frame / reference-media tensors on CPU RAM (LRU) and
atomically on disk so repeated prompts, images, and reference clips skip loading
Qwen3.5-27B W4A8, Wan2.2_VAE, and AudioVAE entirely.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Union

import torch

_CHUNK = 1024 * 1024  # 1 MiB chunked file hashing
_SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def _safe_segment(s: str) -> str:
    """Keep cache path components strictly alphanumeric / underscore / dash."""
    out = "".join(c if c in _SAFE_CHARS else "_" for c in str(s))
    return out or "none"


def _model_fingerprint(path: Union[str, Path, None]) -> str:
    """Hash a model file or directory tree deterministically (relative path, size, mtime_ns)."""
    h = hashlib.sha256()
    if path is None or str(path) == "":
        h.update(b"missing")
        return h.hexdigest()
    p = Path(path)
    try:
        if p.is_file():
            st = p.stat()
            h.update(f"file:{p.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
            return h.hexdigest()
        if not p.is_dir():
            h.update(b"missing")
            return h.hexdigest()
        h.update(f"dir:{p.name}".encode("utf-8"))
        skip_dirs = {"__pycache__", ".git"}
        entries: list[tuple[str, int, int]] = []
        for root, dirs, files in os.walk(p):
            dirs[:] = sorted(
                d for d in dirs if d not in skip_dirs and not d.startswith(".")
            )
            root_p = Path(root)
            for fn in sorted(files):
                if fn.startswith(".") or fn.endswith(".tmp"):
                    continue
                fp = root_p / fn
                try:
                    st = fp.stat()
                except OSError:
                    continue
                rel = fp.relative_to(p).as_posix()
                entries.append((rel, int(st.st_size), int(st.st_mtime_ns)))
        for rel, size, mtime_ns in sorted(entries):
            h.update(f"|{rel}:{size}:{mtime_ns}".encode("utf-8"))
    except OSError:
        h.update(b"missing")
    return h.hexdigest()


def _file_sha256(path: Union[str, Path, None]) -> str:
    """Exact SHA-256 of input media file bytes, read in 1 MiB chunks."""
    h = hashlib.sha256()
    if path is None or str(path) == "":
        h.update(b"missing")
        return h.hexdigest()
    p = Path(path)
    try:
        with p.open("rb") as f:
            while True:
                chunk = f.read(_CHUNK)
                if not chunk:
                    break
                h.update(chunk)
    except OSError as e:
        # Distinct error tag per unreadable path/error type so two different
        # unreadable files can never collide with each other or with "missing".
        h.update(f"err:{type(e).__name__}:{os.path.abspath(str(p))}".encode("utf-8"))
    return h.hexdigest()


def _canonicalize_json(obj: Any) -> Any:
    """Convert arbitrary Python objects to a deterministic JSON-safe structure (no pointers)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_json(v) for v in obj]
    if isinstance(obj, dict):
        return {
            str(k): _canonicalize_json(obj[k])
            for k in sorted(obj.keys(), key=lambda x: str(x))
        }
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        return {
            "__type__": type(obj).__qualname__,
            **{
                str(k): _canonicalize_json(d[k])
                for k in sorted(d.keys(), key=lambda x: str(x))
            },
        }
    r = repr(obj)
    if "0x" in r:
        return {"__type__": type(obj).__qualname__}
    return {"__type__": type(obj).__qualname__, "__repr__": r}


def _canonical(obj: Any) -> str:
    try:
        return json.dumps(
            _canonicalize_json(obj), sort_keys=True, separators=(",", ":")
        )
    except Exception:
        return type(obj).__qualname__


def _clone_to_cpu(obj: Any) -> Any:
    """Recursively detach + clone tensors onto CPU so cached payloads are immutable."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


class ConditionCache:
    """Two-level (RAM LRU + atomic disk) content-addressed condition tensor cache."""

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        max_mem: int = 16,
        max_disk_gb: float = 16.0,
    ) -> None:
        if cache_dir is None:
            env_dir = os.environ.get("MAGI2_COND_CACHE_DIR", "").strip()
            cache_dir = env_dir if env_dir else Path.home() / ".cache" / "magi2" / "cond_cache"
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.max_mem = max(0, int(max_mem))
        self.max_disk_bytes = max(0.0, float(max_disk_gb)) * (1024 ** 3)
        self._mem: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self.hits = 0
        self.misses = 0
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------ keys
    def text_key(
        self,
        model_path: Union[str, Path, None],
        prompt_norm: str,
        groups: Any,
        tokenizer_dir: Optional[Union[str, Path]] = None,
    ) -> str:
        h = hashlib.sha256()
        h.update(b"text|")
        h.update(_model_fingerprint(model_path).encode("ascii"))
        h.update(b"|")
        h.update(str(prompt_norm).encode("utf-8"))
        h.update(b"|")
        h.update(_canonical(groups).encode("utf-8"))
        if tokenizer_dir is not None and str(tokenizer_dir) != "":
            h.update(b"|tok|")
            h.update(_model_fingerprint(tokenizer_dir).encode("ascii"))
        return h.hexdigest()

    def image_key(
        self,
        vae_path: Union[str, Path, None],
        image_path: Union[str, Path, None],
        height: int,
        width: int,
    ) -> str:
        h = hashlib.sha256()
        h.update(b"image|")
        h.update(_model_fingerprint(vae_path).encode("ascii"))
        h.update(b"|")
        h.update(_file_sha256(image_path).encode("ascii"))
        h.update(f"|{int(height)}x{int(width)}".encode("ascii"))
        return h.hexdigest()

    def ref_media_key(
        self,
        model_path: Union[str, Path, None],
        media_path: Union[str, Path, None],
        kind: str,
        extra: str = "",
    ) -> str:
        h = hashlib.sha256()
        h.update(b"ref|")
        h.update(_safe_segment(kind).encode("ascii"))
        h.update(b"|")
        h.update(_model_fingerprint(model_path).encode("ascii"))
        h.update(b"|")
        h.update(_file_sha256(media_path).encode("ascii"))
        h.update(b"|")
        h.update(str(extra).encode("utf-8"))
        return h.hexdigest()

    def audio_key(
        self,
        model_path: Union[str, Path, None],
        media_path: Union[str, Path, None],
        kind: str = "ref_audio",
        extra: str = "",
        audio_stats_path: Optional[Union[str, Path]] = None,
    ) -> str:
        h = hashlib.sha256()
        h.update(b"audio|")
        h.update(_safe_segment(kind).encode("ascii"))
        h.update(b"|")
        h.update(_model_fingerprint(model_path).encode("ascii"))
        h.update(b"|")
        h.update(_file_sha256(media_path).encode("ascii"))
        h.update(b"|")
        h.update(str(extra).encode("utf-8"))
        if audio_stats_path is not None and str(audio_stats_path) != "":
            h.update(b"|stats|")
            h.update(_model_fingerprint(audio_stats_path).encode("ascii"))
        return h.hexdigest()

    # --------------------------------------------------------------- storage
    def _path(self, kind: str, key: str) -> Path:
        return self.cache_dir / _safe_segment(kind) / f"{_safe_segment(key)}.pt"

    def get(self, kind: str, key: str) -> Optional[Any]:
        ck = (_safe_segment(kind), _safe_segment(key))
        if ck in self._mem:
            self._mem.move_to_end(ck)
            self.hits += 1
            return _clone_to_cpu(self._mem[ck])
        p = self._path(kind, key)
        if p.is_file():
            try:
                value = torch.load(p, map_location="cpu", weights_only=True)
            except Exception:
                # Corrupt / incompatible / truncated file: unlink and treat as miss.
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
                self.misses += 1
                return None
            try:
                os.utime(p, None)
            except OSError:
                pass
            self._mem_put(ck, value)
            self.hits += 1
            return _clone_to_cpu(value)
        self.misses += 1
        return None

    def _mem_put(self, ck: tuple[str, str], value: Any) -> None:
        if self.max_mem <= 0:
            return
        self._mem[ck] = value
        self._mem.move_to_end(ck)
        while len(self._mem) > self.max_mem:
            self._mem.popitem(last=False)

    def put(self, kind: str, key: str, value: Any) -> None:
        ck = (_safe_segment(kind), _safe_segment(key))
        payload = _clone_to_cpu(value)
        self._mem_put(ck, payload)
        if self.max_disk_bytes <= 0:
            # RAM-only mode: never allow unbounded disk growth.
            return
        p = self._path(kind, key)
        tmp = p.with_name(
            f".{p.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return
        self._evict_disk(protect_path=p)

    def _evict_disk(self, protect_path: Optional[Path] = None) -> None:
        now = time.time()
        try:
            for tmp in self.cache_dir.rglob("*.tmp"):
                try:
                    if now - tmp.stat().st_mtime > 3600:
                        tmp.unlink(missing_ok=True)
                except OSError:
                    continue
        except OSError:
            pass
        if self.max_disk_bytes <= 0:
            return
        entries: list[tuple[int, Path, int]] = []
        try:
            for p in self.cache_dir.rglob("*.pt"):
                try:
                    if not p.is_file():
                        continue
                    st = p.stat()
                except OSError:
                    continue
                entries.append((int(st.st_mtime_ns), p, int(st.st_size)))
        except OSError:
            pass
        total = sum(sz for _, _, sz in entries)
        if total <= self.max_disk_bytes:
            return
        entries.sort(key=lambda e: (e[0], str(e[1])))
        protect_resolved: Optional[Path] = None
        if protect_path is not None:
            try:
                protect_resolved = Path(protect_path).resolve()
            except OSError:
                protect_resolved = Path(protect_path)
        for _, p, sz in entries:
            if total <= self.max_disk_bytes:
                break
            if protect_resolved is not None:
                try:
                    if p.resolve() == protect_resolved:
                        continue
                except OSError:
                    if p == Path(protect_path):
                        continue
            try:
                p.unlink()
                total -= sz
            except OSError:
                continue

    def stats(self) -> dict:
        disk_entries = 0
        disk_bytes = 0
        try:
            for p in self.cache_dir.rglob("*.pt"):
                try:
                    if p.is_file():
                        disk_entries += 1
                        disk_bytes += p.stat().st_size
                except OSError:
                    continue
        except OSError:
            pass
        return {
            "hits": int(self.hits),
            "misses": int(self.misses),
            "mem_entries": len(self._mem),
            "disk_entries": int(disk_entries),
            "disk_mb": round(disk_bytes / (1024 ** 2), 2),
            "cache_dir": str(self.cache_dir),
        }
