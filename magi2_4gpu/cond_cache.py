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
    """Hash (size, int(mtime)) of a model file/dir when it exists."""
    h = hashlib.sha256()
    if path is None or str(path) == "":
        h.update(b"missing")
        return h.hexdigest()
    p = Path(path)
    try:
        st = p.stat()
        h.update(f"model:{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file():
                    cs = child.stat()
                    h.update(f"|{child.name}:{cs.st_size}:{int(cs.st_mtime)}".encode("utf-8"))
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
    except OSError:
        h.update(b"missing")
    return h.hexdigest()


def _canonical(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:
        return repr(obj)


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
    def text_key(self, model_path: Union[str, Path, None], prompt_norm: str, groups: Any) -> str:
        h = hashlib.sha256()
        h.update(b"text|")
        h.update(_model_fingerprint(model_path).encode("ascii"))
        h.update(b"|")
        h.update(str(prompt_norm).encode("utf-8"))
        h.update(b"|")
        h.update(_canonical(groups).encode("utf-8"))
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
        h.update(_safe_segment(kind).encode("ascii"))
        h.update(b"|")
        h.update(_model_fingerprint(model_path).encode("ascii"))
        h.update(b"|")
        h.update(_file_sha256(media_path).encode("ascii"))
        h.update(b"|")
        h.update(str(extra).encode("utf-8"))
        return h.hexdigest()

    # --------------------------------------------------------------- storage
    def _path(self, kind: str, key: str) -> Path:
        return self.cache_dir / _safe_segment(kind) / f"{_safe_segment(key)}.pt"

    def get(self, kind: str, key: str) -> Optional[Any]:
        ck = (_safe_segment(kind), _safe_segment(key))
        if ck in self._mem:
            self._mem.move_to_end(ck)
            self.hits += 1
            return self._mem[ck]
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
            self._mem_put(ck, value)
            self.hits += 1
            return value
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
        self._mem_put(ck, value)
        p = self._path(kind, key)
        tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as f:
                torch.save(value, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return
        self._evict_disk()

    def _evict_disk(self) -> None:
        if self.max_disk_bytes <= 0:
            return
        try:
            files = [p for p in self.cache_dir.rglob("*.pt") if p.is_file()]
            total = sum(p.stat().st_size for p in files)
            if total <= self.max_disk_bytes:
                return
            target = self.max_disk_bytes * 0.85
            files.sort(key=lambda p: p.stat().st_mtime)
            for p in files:
                if total <= target:
                    break
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    total -= sz
                except OSError:
                    pass
        except OSError:
            pass

    def stats(self) -> dict:
        disk_entries = 0
        disk_bytes = 0
        try:
            for p in self.cache_dir.rglob("*.pt"):
                if p.is_file():
                    disk_entries += 1
                    disk_bytes += p.stat().st_size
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
